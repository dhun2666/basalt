// tests/platform/thread_affinity_test.cpp - helper threads spawned from a host-core-pinned thread must land on the
// SMT siblings (CPUs 8..15 on an 8c/16t Zen 5), not inherit the core-0 mask.
//
// Build (host): g++-14 -O3 -std=c++20 -march=znver5 -pthread tests/platform/thread_affinity_test.cpp src/platform/cpu.cpp -Iinclude
#if !defined(_WIN32)
#include "basalt/platform/cpu.hpp"

#include <sched.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

std::vector<int> current_affinity() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return {};
    std::vector<int> cpus;
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &set)) cpus.push_back(c);
    return cpus;
}

std::string mask_text(const std::vector<int>& cpus) {
    std::string s;
    for (int c : cpus) s += (s.empty() ? "" : ",") + std::to_string(c);
    return s.empty() ? "(empty)" : s;
}

}  // namespace

int main() {
    namespace pl = basalt::platform;
    pl::capture_initial_affinity();
    const std::vector<int> initial = current_affinity();
    const std::vector<int> helpers = pl::helper_thread_cpus();
    std::printf("initial affinity: %s\nhelper mask: %s\n", mask_text(initial).c_str(), mask_text(helpers).c_str());
    if (helpers.empty()) {
        std::fprintf(stderr, "helper mask is empty\n");
        return 1;
    }
    // Every helper must be in the initial allowed set and must not be core 0.
    for (int c : helpers) {
        bool in_initial = false;
        for (int i : initial) in_initial = in_initial || i == c;
        if (!in_initial || c == 0) {
            std::fprintf(stderr, "helper CPU %d is outside the initial mask or is core 0\n", c);
            return 1;
        }
    }
    // Simulate SessionRuntime::init_after_input: pin the serving thread exclusively to core 0.
    if (!pl::pin_current_thread_to_cpus({0})) {
        std::fprintf(stderr, "cannot pin main thread to core 0\n");
        return 1;
    }
    const std::vector<int> pinned = current_affinity();
    if (pinned != std::vector<int>{0}) {
        std::fprintf(stderr, "main thread did not land on core 0: %s\n", mask_text(pinned).c_str());
        return 1;
    }
    std::atomic<bool> ok{false};
    std::vector<int> landed;
    int sampled = -1;
    std::thread helper([&] {
        // Before the helper pins itself it inherits the main thread's core-0 mask.
        const std::vector<int> inherited = current_affinity();
        if (inherited != std::vector<int>{0}) {
            std::fprintf(stderr, "helper did not inherit core 0: %s\n", mask_text(inherited).c_str());
            return;
        }
        if (!pl::pin_current_thread_to_helper_cpus()) {
            std::fprintf(stderr, "pin_current_thread_to_helper_cpus failed\n");
            return;
        }
        landed = current_affinity();
        // Give the scheduler a few chances to run us, then report the CPU we actually ran on.
        for (int i = 0; i < 64; ++i) {
            sampled = pl::current_cpu();
            if (sampled >= 0 && sampled != 0) break;
            std::this_thread::yield();
        }
        bool all_in_helpers = landed == helpers;
        bool cpu_in_helpers = false;
        for (int c : helpers) cpu_in_helpers = cpu_in_helpers || sampled == c;
        ok.store(all_in_helpers && cpu_in_helpers, std::memory_order_release);
    });
    helper.join();
    std::printf("helper landing mask: %s, running on CPU %d -> %s\n", mask_text(landed).c_str(), sampled,
                ok.load() ? "OK" : "FAILED");
    return ok.load() ? 0 : 1;
}
#else
int main() { return 0; }
#endif
