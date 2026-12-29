// The per-session route log: a TP window is not committed until that same session settles its kept rows.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

// The device writes this many ids a layer, rounded for vector-aligned destinations. Rows is a graph shape.
constexpr int tp_route_stride(int rows, int k) { return (rows * k + 3) & ~3; }

struct TpRouteRows {
    uint64_t seq = 0;
    int rows = 0, first = 0, kept = 0;

    void begin(int n, uint64_t order) { seq = order; rows = n; first = kept = 0; }
    bool settle(int row0, int n) {
        if (row0 < 0 || n <= 0 || row0 > rows || n > rows - row0 || kept != 0) return false;
        first = row0;
        kept = n;
        return true;
    }
};

struct TpRouteCounts {
    int64_t lookups = 0, hits = 0;
};

// The recency stamp doubles as the seen set. Count every lookup, but admit each expert once per layer in
// first-seen order. The caller publishes counters after all layers, before handing off to the next window.
template<class Visit>
inline void tp_visit_routes(const TpRouteRows& window, const int32_t* ids, const uint8_t* on, int ne, int k,
                            uint64_t* stamps, uint64_t& tick, TpRouteCounts& counts, Visit visit) {
    const uint64_t before = tick;
    for (int r = window.first; r < window.first + window.kept; ++r) {
        ++tick;
        for (int j = 0; j < k; ++j) {
            const int e = ids[r * k + j];
            if (e < 0 || e >= ne) continue;
            ++counts.lookups;
            counts.hits += on[e] != 0;
            const bool first = stamps[e] <= before;
            stamps[e] = tick;
            if (first) visit(e);
        }
    }
}

}  // namespace basalt::models::mistral5
