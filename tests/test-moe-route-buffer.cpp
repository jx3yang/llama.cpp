#include "../src/llama-moe-route-buffer.h"

#include <cstdlib>

static void check(bool value) {
    if (!value) {
        std::abort();
    }
}

int main() {
    moe_route_buffer buffer;
    const int32_t ids[] = { 7, 3 };
    const int32_t record[] = { 1, 2, 2, 7, 3 };
    check(buffer.data() == nullptr);
    check(buffer.init(4 + sizeof(record)));
    check(buffer.append("MCT1", 4));
    buffer.record(1, 2, ids, 2);
    check(buffer.size() == 4 + sizeof(record));
    check(!std::memcmp(buffer.data(), "MCT1", 4));
    check(!std::memcmp(buffer.data() + 4, record, sizeof(record)));
    buffer.record(2, 2, ids, 2);
    check(buffer.full() && buffer.size() == 4 + sizeof(record));

    // Never write a partial record or resume with later smaller records.
    check(buffer.init(sizeof(record) - 1));
    buffer.record(1, 2, ids, 2);
    buffer.record(1, 1, ids, 1);
    check(buffer.full() && buffer.size() == 0);
}
