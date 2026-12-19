#pragma once

#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>

// Private to one reader. Mapped expert addresses are stable and immutable for its lifetime.
// Copy through the existing staging slots so asynchronous uploads never reference an evicted entry.
class moe_host_cache {
    static constexpr size_t mib = 1024*1024;
    struct entry {
        std::mutex mutex;
        const uint8_t * tag = nullptr;
        size_t size = 0;
        unsigned skip = 0;
    };
    std::unique_ptr<entry[]> entries;
    std::unique_ptr<uint8_t[]> data;
    size_t count = 0;

public:
    bool init(size_t slots) {
        if (!slots || slots > SIZE_MAX/mib) {
            return false;
        }
        entries.reset(new (std::nothrow) entry[slots]);
        data.reset(new (std::nothrow) uint8_t[slots*mib]);
        count = entries && data ? slots : 0;
        return count != 0;
    }

    // The file read runs without the bucket lock. Concurrent misses can safely replace each other.
    template<class Read>
    bool load(const uint8_t * src, uint8_t * dst, size_t n, bool & hit, Read read) {
        hit = false;
        if (!count || n > mib) {
            return read();
        }
        // Mix the high bits because tensor strides are often large powers of two.
        const size_t index = ((uint64_t(uintptr_t(src))*0x9e3779b97f4a7c15ULL) >> 32) % count;
        entry & e = entries[index];
        uint8_t * buf = data.get() + index*mib;
        {
            std::lock_guard<std::mutex> lock(e.mutex);
            if (e.tag == src && e.size == n) {
                std::memcpy(dst, buf, n);
                hit = true;
                return true;
            }
        }
        if (!read()) {
            return false;
        }
        std::lock_guard<std::mutex> lock(e.mutex);
        // Amortize large RAM writes over eight competing misses in the same bucket.
        if (e.skip) {
            --e.skip;
            return true;
        }
        e.skip = 7;
        std::memcpy(buf, dst, n);
        e.tag = src;
        e.size = n;
        return true;
    }
};
