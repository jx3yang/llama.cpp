#pragma once

#include <cstdint>
#include <cstring>
#include <memory>
#include <new>

// One producer, the same scheduler thread that owns the MoE cache lookup scratch space.
class moe_route_buffer {
    std::unique_ptr<uint8_t[]> storage;
    size_t capacity = 0;
    size_t used = 0;
    bool stopped = false;

public:
    bool init(size_t bytes) {
        storage.reset(new (std::nothrow) uint8_t[bytes]());
        capacity = storage ? bytes : 0;
        used = 0;
        stopped = false;
        return storage != nullptr;
    }

    bool append(const void * ptr, size_t bytes) {
        if (stopped || bytes > capacity - used) {
            stopped = true;
            return false;
        }
        std::memcpy(storage.get() + used, ptr, bytes);
        used += bytes;
        return true;
    }

    void record(int32_t layer, int32_t width, const int32_t * ids, size_t count) {
        constexpr size_t header = 3*sizeof(int32_t);
        if (stopped || capacity - used < header || count > (capacity - used - header)/sizeof(int32_t)) {
            stopped = true;
            return;
        }
        const int32_t fields[] = {layer, width, int32_t(count)};
        append(fields, sizeof(fields));
        append(ids, count*sizeof(int32_t));
    }

    const uint8_t * data() const { return storage.get(); }
    size_t size() const { return used; }
    bool full() const { return stopped; }
};
