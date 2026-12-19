#include "../src/llama-moe-host-cache.h"

#include <cstdlib>
#include <thread>

static void check(bool value) {
    if (!value) {
        std::abort();
    }
}

int main() {
    moe_host_cache cache;
    const uint8_t a[] = { 1, 2, 3 };
    const uint8_t b[] = { 4, 5, 6 };
    uint8_t out[3] = {};
    bool hit;
    auto fail = [] { return false; };
    check(!cache.load(a, out, 3, hit, fail) && !hit);
    check(cache.init(1));
    check(cache.load(a, out, 3, hit, [&] { std::memcpy(out, a, 3); return true; }) && !hit);
    out[0] = 0;
    check(!cache.load(b, out, 3, hit, fail) && !hit);
    check(!cache.load(a, out, 2, hit, fail) && !hit);
    check(cache.load(a, out, 3, hit, fail) && hit && !std::memcmp(out, a, 3));
    check(!cache.load(a, out, 1024*1024 + 1, hit, fail) && !hit);

    for (int i = 0; i < 8; ++i) {
        check(cache.load(b, out, 3, hit, [&] { std::memcpy(out, b, 3); return true; }) && !hit);
        check(!std::memcmp(out, b, 3));
    }
    check(cache.load(b, out, 3, hit, fail) && hit);
    check(!cache.load(a, out, 3, hit, fail) && !hit);

    // Force collisions between the reader threads, including replacements during a read.
    auto worker = [&](const uint8_t * src) {
        for (int i = 0; i < 10000; ++i) {
            uint8_t dst[3] = {};
            bool cached;
            check(cache.load(src, dst, 3, cached, [&] { std::memcpy(dst, src, 3); return true; }));
            check(!std::memcmp(src, dst, 3));
        }
    };
    std::thread first(worker, a);
    std::thread second(worker, b);
    first.join();
    second.join();
}
