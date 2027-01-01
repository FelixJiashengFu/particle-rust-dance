// Optional Kokkos Tools probe for one untimed verification run. Decode space
// and device as in lib/kokkos/core/src/impl/Kokkos_Profiling_Interface.hpp.
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <mutex>

static std::mutex writer;
static std::atomic<uint64_t> serial{0};
static FILE *target = nullptr;
struct DeviceInfo {
    size_t deviceID;
};
extern "C" void kokkosp_init_library(const int, const uint64_t, const uint32_t, DeviceInfo *) {
    const char *path = std::getenv("PARTICLE_DANCE_KK_TRACE");
    if (path)
        target = std::fopen(path, "wx");
    if (target)
        std::fprintf(target, "index\toperation\tspace\tdevice\tname\n");
}
static void begin(const char *op, const char *name, const uint32_t id, uint64_t *handle) {
    std::lock_guard<std::mutex> lock(writer);
    *handle = ++serial;
    if (!target)
        return;
    std::fprintf(target, "%llu\t%s\t%u\t%u\t%s\n", static_cast<unsigned long long>(*handle), op, id >> 24,
                 (id >> 17) & 127u, name ? name : "");
    std::fflush(target);
}
extern "C" void kokkosp_begin_parallel_for(const char *name, const uint32_t device, uint64_t *id) {
    begin("for", name, device, id);
}
extern "C" void kokkosp_begin_parallel_reduce(const char *name, const uint32_t device, uint64_t *id) {
    begin("reduce", name, device, id);
}
extern "C" void kokkosp_begin_parallel_scan(const char *name, const uint32_t device, uint64_t *id) {
    begin("scan", name, device, id);
}
extern "C" void kokkosp_end_parallel_for(const uint64_t) {
}
extern "C" void kokkosp_end_parallel_reduce(const uint64_t) {
}
extern "C" void kokkosp_end_parallel_scan(const uint64_t) {
}
extern "C" void kokkosp_finalize_library() {
    std::lock_guard<std::mutex> lock(writer);
    if (target)
        std::fclose(target);
    target = nullptr;
}
