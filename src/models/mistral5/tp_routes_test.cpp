// Mistral 5 TP route accounting: exercise interleaving and compare the compact scan with a dense reference.
#include "models/mistral5/tp_routes.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::models::mistral5;

int main() {
    int bad = 0, checked = 0;
    std::array<TpRouteRows, 4> slots{};
    for (int i = 0; i < 4; ++i) slots[i].begin(i + 1, 10 + i);
    for (int i : {2, 0, 3, 1}) {
        bad += !slots[i].settle(0, i + 1);
        bad += slots[i].seq != (uint64_t) (10 + i) || slots[i].kept != i + 1;
    }
    bad += slots[2].settle(0, 1);   // already committed
    slots[2].begin(1, 20);
    bad += slots[2].kept != 0 || slots[3].kept != 4;
    bad += slots[2].settle(0, 2) || slots[2].settle(-1, 1) || slots[2].settle(0, 0);
    bad += slots[2].kept != 0;
    std::mt19937 rng(7351);
    constexpr int ne = 512;
    for (int k : {1, 6, 10, 16}) {
        for (int n = 1; n <= 32; ++n) {
            const int stride = tp_route_stride(n, k);
            bad += stride % 4 != 0 || stride < n * k || stride > 32 * k;
            for (int first : {0, n / 2}) for (int keep : {1, n - first}) {
                TpRouteRows window;
                window.begin(n, 1);
                if (!window.settle(first, keep)) return 1;
                std::vector<int32_t> ids(stride, 511);
                std::vector<uint8_t> on(ne);
                std::vector<uint64_t> stamps(ne), ref(ne);
                for (int i = 0; i < n * k; ++i) ids[i] = (int) (rng() % (i % 2 ? 22 : ne + 3)) - 1;
                for (int e = 0; e < ne; ++e) on[e] = rng() & 1;
                uint64_t tick = 982;
                TpRouteCounts totals;
                for (int rep = 0; rep < 2; ++rep) {
                    std::vector<int> seen, expected;
                    int hits = 0, lookups = 0;
                    const uint64_t start = tick;
                    for (int r = 0; r < keep; ++r) {
                        for (int j = 0; j < k; ++j) {
                            const int e = ids[(first + r) * k + j];
                            if (e < 0 || e >= ne) continue;
                            ++lookups;
                            hits += on[e];
                            ref[e] = start + r + 1;
                            if (std::find(expected.begin(), expected.end(), e) == expected.end()) expected.push_back(e);
                        }
                    }
                    const auto before = totals;
                    tp_visit_routes(window, ids.data(), on.data(), ne, k, stamps.data(), tick, totals,
                                    [&](int e) { seen.push_back(e); });
                    bad += totals.hits - before.hits != hits || totals.lookups - before.lookups != lookups;
                    bad += seen != expected || stamps != ref || tick != start + keep;
                    ++checked;
                }
            }
        }
    }
    std::printf("mistral5_tp_routes_test: %d comparisons, %d failures\n", checked, bad);
    return bad != 0;
}
