#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include "basalt/model/flag_defaults.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/program/gpu_select.hpp"

namespace basalt::models::mistral5 {

// A layer count alone cannot distinguish reordered mixer and expert pairs.
inline constexpr std::string_view flash_layout = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
static_assert(flash_layout.size() == 92);

// These dimensions identify the Flash pack family, including its shared-base variants.
template <class G>
constexpr bool flash_pack(const G& g, std::size_t layers) {
    return layers == flash_layout.size() && g.pattern == flash_layout && g.n_ff == 22528 &&
           g.context_length == 1048576 && g.n_embd == 5632 && g.n_vocab == 262144 && g.n_head == 32 && g.idx_heads == 8 &&
           g.top_k == 2048 && g.n_expert == 512 && g.n_used == 10 && g.n_latent == 1536 && g.n_ff_exp == 7168 &&
           g.n_moe == 36 && g.mtp_layers == 1 && g.mtp_depth == 3;
}

// Prefer this overload when passing parsed Geometry: parse_pattern() folds 36 'E'
// attachments into preceding mixers (92 pattern entries -> 56 blocks), so Flash
// detection must check g.pattern.size(), never g.blocks.size().
template <class G>
constexpr bool flash_pack(const G& g) {
    return flash_pack(g, g.pattern.size());
}

// The two-card X870E AIO reference held 8,496 peer experts on the 36 target layers.
// A smaller eagerly loaded module must not silently convert its savings to a new
// stripe of experts: that changes the reduction split and leaves less prefill room.
// This is an upper bound, never a request to fit more than the peer can hold.
constexpr int flash_peer_cap(bool peer, std::size_t cards, int layers, int slots, int64_t context,
                             bool fp8, int spec, bool automatic) {
    return peer && cards == 2 && layers == 37 && slots == 4 && context == 1048576 && fp8 && spec == 4 && automatic
               ? 8496 / 36 : 0;
}

template <class Request>
bool flash_auto_placement(const Request& r) {
    return !r.peer_reserve_given && r.peer_reserves_mib.empty() &&
           r.peer_reserve_mib == model::flag_default::peer_reserve_mib && !r.resident_budget && r.expert_cache <= 0 &&
           r.diag_tier_ram < 0 && r.diag_tier_vram < 0 && !r.diag_tier_frozen;
}

// Keep the primary's launch headroom stable as well as its boot-time copy count.
// This SM120 Flash-only build leaves ~108 MiB more device memory than the AIO
// reference at tier open. A small difference crosses a 128 MiB lend segment
// during long prompts. Reserve that delta only for this validated automatic peer
// profile (peer_ceiling > 0); explicit --vram-reserve-mib always wins in
// resolve_vram_reserve().
constexpr int flash_main_default_mib(int base_mib, int peer_ceiling) {
    constexpr int module_margin_mib = 108;
    return base_mib + (peer_ceiling > 0 ? module_margin_mib : 0);
}

struct FlashPeerPolicy {
    bool is_flash = false;
    bool automatic = false;
    int peer_ceiling = 0;
    int main_default_mib = 0;
    program::VramReserve reserve{};
};

// Single shared decision path for both runtime (model.cpp) and dry-run planner
// (memory_plan.cpp). Takes parsed Geometry directly so callers cannot pass a
// folded block count.
template <class G, class Request>
FlashPeerPolicy resolve_flash_peer_policy(const G& g, const Request& req, int expert_layers, int slots,
                                          int64_t context, bool fp8, int base_mib) {
    FlashPeerPolicy p;
    p.is_flash = flash_pack(g);
    p.automatic = flash_auto_placement(req);
    const bool is_peer = req.gpus.mode == program::GpuMode::Peer;
    p.peer_ceiling = p.is_flash
                         ? flash_peer_cap(is_peer, req.gpus.cards.size(), expert_layers, slots, context, fp8,
                                          req.spec, p.automatic)
                         : 0;
    p.main_default_mib = flash_main_default_mib(base_mib, p.peer_ceiling);
    p.reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, p.main_default_mib, 0);
    return p;
}

// A direct peer is already running when the hand-off forks. Host-bounced peers still finish after the join.
constexpr bool overlap_finish(bool window, bool sparse_moe, bool peer, bool direct) {
    return window && sparse_moe && (!peer || direct);
}

}  // namespace basalt::models::mistral5
