// Host-side TP invariants that are also valid when CUDA is unavailable.
#include "models/mistral5/pack.hpp"

#include <cstdio>
#include <limits>

using namespace basalt::models::mistral5;
using basalt::kernels::RouterGate;

int main() {
    int failures = 0;
    const auto check = [&](bool condition, const char* why) {
        if (!condition) { std::printf("FAIL: %s\n", why); ++failures; }
    };
    Geometry g;
    g.n_embd = 5632;
    g.n_latent = 1536;
    g.n_ff_exp = 7168;
    g.n_expert = 512;
    g.n_used = 10;
    g.routed_scale = 3.16f;
    g.router_bias_logit = true;
    const auto args = g.router_args();
    check(args.gate == RouterGate::SigmoidLogitBias, "Flash logit-space bias");
    check(args.n_expert == 512 && args.k == 10 && args.n_embd == 5632 && args.weight_scale == g.routed_scale,
          "router geometry and scale");
    check(args.prior == 0 && args.held.n == 0, "no implicit prior");
    g.router_bias_logit = false;
    check(g.router_args().gate == RouterGate::Sigmoid, "score-space bias");
    constexpr uint64_t blob = 11698176, section = 221610246144;
    ExpertLayer l{39, 39, section - 512 * blob, blob};
    check(l.fits(section, 512), "last complete mapped layer");
    check(!l.fits(section - 1, 512), "one byte short");
    check(!l.fits(section, 0), "empty expert count");
    l.offset = std::numeric_limits<uint64_t>::max();
    check(!l.fits(section, 512), "offset wrap");
    l.offset = 0;
    l.blob_bytes = (uint64_t{1} << 55);
    check(!l.fits(section, 512), "stride multiplication wrap");
    l.blob_bytes = 0;
    check(!l.fits(section, 512), "zero stride");
    std::printf("mistral5_tp_flash_test: %d failures\n", failures);
    return failures != 0;
}
