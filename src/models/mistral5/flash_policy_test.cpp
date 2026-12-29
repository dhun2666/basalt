#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

#include "basalt/core/tier_policy.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "models/mistral5/flash_policy.hpp"
#include "models/mistral5/pack.hpp"

using namespace basalt::models::mistral5;

namespace {

Geometry make_flash_geometry() {
    Geometry g;
    g.pattern = std::string(flash_layout);
    g.n_ff = 22528;
    g.context_length = 1048576;
    g.n_embd = 5632;
    g.n_vocab = 262144;
    g.n_head = 32;
    g.idx_heads = 8;
    g.top_k = 2048;
    g.n_expert = 512;
    g.n_used = 10;
    g.n_latent = 1536;
    g.n_ff_exp = 7168;
    g.mtp_layers = 1;
    g.mtp_depth = 3;
    return g;
}

basalt::model::LoadRequest make_validated_prod_request() {
    basalt::model::LoadRequest req;
    req.gpus.mode = basalt::program::GpuMode::Peer;
    basalt::model::GpuCards::Card primary, peer;
    primary.device = 0;
    primary.index = 1;  // GPU peer order 1,0
    peer.device = 1;
    peer.index = 0;
    req.gpus.cards = {primary, peer};
    req.sessions = 4;
    req.max_context = 1048576;
    req.kv = "fp8";
    req.spec = 4;
    return req;
}

int fail(int code, const char* msg) {
    std::fprintf(stderr, "FAIL [%d]: %s\n", code, msg);
    return code;
}

}  // namespace

static_assert(overlap_finish(true, true, false, false));
static_assert(overlap_finish(true, true, true, true));
static_assert(!overlap_finish(false, true, true, true));
static_assert(!overlap_finish(true, false, true, true));
static_assert(!overlap_finish(true, true, true, false));

int main() {
    // 1. Real pattern parser: 92 pattern entries fold 36 MoE attachments into 56 blocks.
    Geometry g = make_flash_geometry();
    std::string err;
    if (!parse_pattern(g.pattern, g.blocks, g.n_moe, err)) return fail(10, err.c_str());
    if (g.pattern.size() != 92 || g.blocks.size() != 56 || g.n_moe != 36)
        return fail(11, "parsed Flash geometry mismatch (expected 92 pattern, 56 blocks, 36 MoE)");

    // Passing folded blocks.size() (56) must NOT match Flash, while parsed Geometry (pattern.size() == 92) MUST.
    if (flash_pack(g, g.blocks.size()))
        return fail(12, "folded blocks.size() (56) must not match flash_pack");
    if (!flash_pack(g))
        return fail(13, "flash_pack(Geometry) failed on real parsed Flash geometry");

    // 2. Validated production profile via shared runtime + memory planner decision path.
    const auto base_req = make_validated_prod_request();
    const int mtp_layers = g.n_moe + g.mtp_layers;  // 37 expert layers (36 MoE + main-only MTP)
    const int slots = std::max(1, base_req.sessions);
    const bool fp8 = base_req.kv == "fp8";
    const int base_mib = basalt::models::kMistral5Reserve.mib;
    if (base_mib != 512) return fail(14, "unexpected base kMistral5Reserve.mib");

    const FlashPeerPolicy runtime_policy =
        resolve_flash_peer_policy(g, base_req, mtp_layers, slots, base_req.max_context, fp8, base_mib);
    const FlashPeerPolicy planner_policy =
        resolve_flash_peer_policy(g, base_req, mtp_layers, slots, base_req.max_context, fp8, base_mib);

    if (!runtime_policy.is_flash || !runtime_policy.automatic)
        return fail(15, "validated prod request must be detected as Flash + automatic");
    if (runtime_policy.peer_ceiling != 236 || runtime_policy.main_default_mib != 620 ||
        runtime_policy.reserve.mib != 620 ||
        runtime_policy.reserve.how != basalt::program::VramReserve::How::Default)
        return fail(16, "validated prod request must yield ceiling=236 and reserve=620 MiB (Default)");
    if (planner_policy.peer_ceiling != runtime_policy.peer_ceiling ||
        planner_policy.main_default_mib != runtime_policy.main_default_mib ||
        planner_policy.reserve.mib != runtime_policy.reserve.mib ||
        planner_policy.reserve.how != runtime_policy.reserve.how)
        return fail(17, "planner and runtime policies diverged");

    // 3. Explicit --vram-reserve-mib overrides must always win, while preserving peer ceiling.
    for (int asked : {512, 768, 0}) {
        auto r = base_req;
        r.vram_reserve_given = true;
        r.vram_reserve_mib = asked;
        const FlashPeerPolicy p =
            resolve_flash_peer_policy(g, r, mtp_layers, slots, r.max_context, fp8, base_mib);
        if (p.peer_ceiling != 236 || p.main_default_mib != 620 || p.reserve.mib != asked ||
            p.reserve.how != basalt::program::VramReserve::How::Given)
            return fail(20, "explicit --vram-reserve-mib override was not honoured");
    }

    // 4. Negative cases: untested configurations must NOT receive the 620 MiB reserve or 236 ceiling.
    auto expect_inactive = [&](const Geometry& geo, const basalt::model::LoadRequest& r, int layers, int64_t ctx,
                               bool is_fp8, int code, const char* label) -> bool {
        const FlashPeerPolicy p =
            resolve_flash_peer_policy(geo, r, layers, std::max(1, r.sessions), ctx, is_fp8, base_mib);
        if (p.peer_ceiling != 0 || p.main_default_mib != 512 || p.reserve.mib != 512 ||
            p.reserve.how != basalt::program::VramReserve::How::Default) {
            fail(code, label);
            return false;
        }
        return true;
    };

    // Non-peer mode, wrong card count, wrong expert layers, wrong slots, wrong context, non-FP8 KV, wrong spec.
    {
        auto r = base_req; r.gpus.mode = basalt::program::GpuMode::One;
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 30, "GpuMode::One must stay 512 MiB")) return 30;
    }
    {
        auto r = base_req; r.gpus.cards.resize(1);
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 31, "1 card must stay 512 MiB")) return 31;
    }
    {
        auto r = base_req; r.gpus.cards.push_back(basalt::model::GpuCards::Card{});
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 32, "3 cards must stay 512 MiB")) return 32;
    }
    if (!expect_inactive(g, base_req, 36, base_req.max_context, true, 33, "36 layers (no MTP) must stay 512 MiB"))
        return 33;
    {
        auto r = base_req; r.sessions = 1;
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 34, "1 slot must stay 512 MiB")) return 34;
    }
    {
        auto r = base_req; r.sessions = 2;
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 35, "2 slots must stay 512 MiB")) return 35;
    }
    if (!expect_inactive(g, base_req, mtp_layers, 65536, true, 36, "65536 context must stay 512 MiB")) return 36;
    if (!expect_inactive(g, base_req, mtp_layers, base_req.max_context, false, 37, "INT8 KV must stay 512 MiB"))
        return 37;
    {
        auto r = base_req; r.spec = 0;
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 38, "spec=0 must stay 512 MiB")) return 38;
    }
    {
        auto r = base_req; r.spec = 2;
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 39, "spec=2 must stay 512 MiB")) return 39;
    }

    // Manual placement overrides must disable automatic Flash peer policy.
    {
        auto r = base_req; r.peer_reserve_given = true;
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 40, "peer_reserve_given must stay 512 MiB"))
            return 40;
    }
    {
        auto r = base_req; r.peer_reserves_mib = {600};
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 41, "peer_reserves_mib must stay 512 MiB"))
            return 41;
    }
    {
        auto r = base_req; r.peer_reserve_mib = 1024;
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 42, "custom peer_reserve_mib must stay 512 MiB"))
            return 42;
    }
    {
        auto r = base_req; r.resident_budget = 1ull << 30;
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 43, "resident_budget must stay 512 MiB")) return 43;
    }
    {
        auto r = base_req; r.expert_cache = 4096;
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 44, "expert_cache must stay 512 MiB")) return 44;
    }
    {
        auto r = base_req; r.diag_tier_ram = 100;
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 45, "diag_tier_ram must stay 512 MiB")) return 45;
    }
    {
        auto r = base_req; r.diag_tier_vram = 100;
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 46, "diag_tier_vram must stay 512 MiB")) return 46;
    }
    {
        auto r = base_req; r.diag_tier_frozen = true;
        if (!expect_inactive(g, r, mtp_layers, r.max_context, true, 47, "diag_tier_frozen must stay 512 MiB"))
            return 47;
    }

    // 5. Reordered pattern or mutated geometry dimensions must not match Flash.
    {
        Geometry reordered = g;
        reordered.pattern[0] = '*';
        reordered.pattern[5] = 'M';
        if (!parse_pattern(reordered.pattern, reordered.blocks, reordered.n_moe, err))
            return fail(50, "reordered pattern should still parse");
        if (!expect_inactive(reordered, base_req, mtp_layers, base_req.max_context, true, 51,
                             "reordered pattern must not match Flash"))
            return 51;
    }
    for (auto field : {&Geometry::n_ff, &Geometry::n_embd, &Geometry::n_vocab, &Geometry::n_head, &Geometry::idx_heads,
                       &Geometry::top_k, &Geometry::n_expert, &Geometry::n_used, &Geometry::n_latent,
                       &Geometry::n_ff_exp, &Geometry::n_moe, &Geometry::mtp_layers, &Geometry::mtp_depth}) {
        Geometry mutated = g;
        mutated.*field -= 1;
        if (!expect_inactive(mutated, base_req, mtp_layers, base_req.max_context, true, 52,
                             "mutated int Geometry field must not match Flash"))
            return 52;
    }
    {
        Geometry mutated = g;
        mutated.context_length -= 1;
        if (!expect_inactive(mutated, base_req, mtp_layers, base_req.max_context, true, 53,
                             "mutated context_length must not match Flash"))
            return 53;
    }

    // 6. Drive the real block planner through the 236-expert ceiling boundary.
    const int ceiling = runtime_policy.peer_ceiling;
    for (int capacity : {0, 1, 200, 235, 236, 237, 512}) {
        int homes = -1;
        const uint64_t reserve = 601ull << 20, stripe = 36ull * 256;
        auto b = basalt::core::policy::split_by_bytes(
            std::vector<uint64_t>(36, 256), {reserve + (uint64_t) capacity * stripe + stripe - 1}, reserve, ceiling,
            homes);
        if (homes != std::min(capacity, ceiling) || b.lo.size() != 1 || b.lo[0] != 0 || b.hi[0] != 36)
            return fail(60, "split_by_bytes ceiling boundary mismatch");
    }

    std::printf("mistral5_flash_policy_test: PASS (pattern=%zu, blocks=%zu, n_moe=%d, ceiling=%d, reserve=%d MiB)\n",
                g.pattern.size(), g.blocks.size(), g.n_moe, runtime_policy.peer_ceiling, runtime_policy.reserve.mib);
    return 0;
}
