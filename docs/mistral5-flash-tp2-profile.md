# Mistral-5-Flash 422B TP=2 validation profile

CTest label `mistral5_flash_tp2` is the focused validation profile for the
Mistral-5-Flash 422B TP=2 path: nine tests (three `cpu`, six `gpu`). The real
memory plans use FP8 KV, so this profile excludes the generic INT8 KV fixtures
while keeping the BF16 control, Q8_1 internal operations, FP8 checks, MXFP4
expert checks, and the generic regression suite unchanged.

Excluding INT8 KV is valid only for the Mistral-5-Flash 422B MXFP4 deployment
when the prerequisites under "Offline plan check" hold. It is not a waiver of
the unresolved generic INT8 failure below.

## Profile commands (rebuilt lab, local example)

```sh
set -eu
python3 tools/check_mistral5_flash_tp2_plan.py /path/to/plan-v6.log /path/to/plan-v7.log
ctest --test-dir build --no-tests=error -L '^mistral5_flash_tp2$' -N
ctest --test-dir build --no-tests=error -L '^mistral5_flash_tp2$' --output-on-failure
```

These are commands for a rebuilt lab; they were not run on a GPU here, and no
service is to be activated or swapped by this procedure. The `-N` call must
list exactly nine tests. Profile criteria: all nine report `Passed`. Any
`Skipped`, `Not Run`, missing test, or failure invalidates the profile; a skip
with return code 77 is not a pass. No tolerance thresholds may be changed.

Profile entries:

| Test name | Command | Labels |
| --- | --- | --- |
| `mistral5_sdsa_parity_flash_fp8` | `mistral5_sdsa_parity --flash-fp8` | `gpu;mistral5_flash_tp2` |
| `mistral5_prefill_tp2_ops_test_flash_fp8` | `mistral5_prefill_tp2_ops_test --flash-fp8` | `gpu;mistral5_flash_tp2` |
| `native_expert_parity_flash_mxfp4` | `native_expert_parity --flash-mxfp4` | `gpu;mistral5_flash_tp2` |
| `moe_mxfp8_test_flash_mxfp4` | `moe_mxfp8_test --flash-mxfp4` | `gpu;mistral5_flash_tp2` |
| `mistral5_tp_flash_mxfp4_test` | `mistral5_tp_flash_mxfp4_test` | `cpu;mistral5_flash_tp2` |
| `router_geometry_test` | `router_geometry_test` | `gpu;mistral5_flash_tp2` |
| `mistral5_tp_ops_test` | `mistral5_tp_ops_test` | `gpu;mistral5_flash_tp2` |
| `mistral5_tp_routes_test` | `mistral5_tp_routes_test` | `cpu;mistral5_flash_tp2` |
| `mistral5_tp_flash_test` | `mistral5_tp_flash_test` | `cpu;mistral5_flash_tp2` |

Focused single-test commands (same `--no-tests=error` and anchored regex):

```sh
ctest --test-dir build --no-tests=error -R '^mistral5_sdsa_parity_flash_fp8$' --output-on-failure
ctest --test-dir build --no-tests=error -R '^mistral5_prefill_tp2_ops_test_flash_fp8$' --output-on-failure
ctest --test-dir build --no-tests=error -R '^native_expert_parity_flash_mxfp4$' --output-on-failure
ctest --test-dir build --no-tests=error -R '^moe_mxfp8_test_flash_mxfp4$' --output-on-failure
ctest --test-dir build --no-tests=error -R '^mistral5_tp_flash_mxfp4_test$' --output-on-failure
ctest --test-dir build --no-tests=error -R '^(router_geometry_test|mistral5_tp_ops_test|mistral5_tp_routes_test|mistral5_tp_flash_test)$' --output-on-failure
```

The generic tests are kept under their original names, arguments, and
`cpu`/`gpu` labels. In particular, the generic `mistral5_sdsa_parity` and
`mistral5_prefill_tp2_ops_test` entries still run their full suites (including
INT8 KV fixtures); running `ctest -L gpu` or `ctest -L cpu` still selects the
full regression set.

Do not reuse the old direct-binary `window_tp_retry.py` harness from the v6/v7
audit images for this profile: it invokes the generic test suites (including
INT8 KV), not the label-limited profile. Do not modify that harness or activate
a service.

## Offline plan check

`tools/check_mistral5_flash_tp2_plan.py` is a stdlib-only, fail-closed check of
a dry-run `--gpu-plan` log. It requires the actual selected plan, not the
advertised supported list:

- `memory.kv == "fp8"` and `"fp8"` in `kv.supported` with no contradiction;
- `mode == "tensor"`, `devices == "1,0"` (the expected `--gpu 1,0` order,
  also checked against the chosen cards when present), empty top-level
  `error`, usable `memory.verdict` (`fits` or `ram`, never `no` or unknown),
  empty `memory.why`;
- `memory.context == 16384` (and `max_context == 16384`) with two cards in
  `main`/`tensor` roles and device order `0,1` (visible order `1,0` when
  present);
- expert arithmetic with no hardcoded total or per-card split: positive
  counts and byte fields, `experts.total == sum(card experts) + host
  experts`, `experts.bytes == total * 11698176` and each card's `bytes ==
  count * 11698176`, host `expert_bytes` either `0` (file-backed mapping) or
  `host.experts * 11698176`, `total == n_layers * n_expert` when those fields
  are present, and balanced card counts (`max - min <= 1`). The real 37-layer
  Flash pack (`18944` total = `7780 + 7780` cards + `3384` host) and the older
  internally consistent 36-layer `18432 = 6912 + 6912 + 4608` geometry both
  pass.

Limits and prerequisites: a passing plan check proves only that the plan
selects FP8 KV with the expected tensor-mode Flash geometry. It does **not**
prove the model weights are MXFP4, and model weight format must never be
inferred from KV fields or a memory plan. Before interpreting this check for
Mistral-5-Flash 422B MXFP4, separately require:

1. proof that the weights are MXFP4 from the full pack via the verified loader
   (synthetic tests and plan logs are not proof);
2. explicit live `/metrics` evidence `engine.kv=fp8` from the running engine.

## What `--flash-fp8` covers

- FP8 KV parity and stress tests, plus the BF16 KV control cases.
- The `tiny` attention test (`sdsa_parity_tiny.inc`: weights whose code scale would overflow) runs
  its FP8 case; the default (non-flagged) run covers both FP8 and INT8.
- Q8_1 internal operations (`sdsa_attend_q8_1`, quantization parity, prefill
  fused MXFP8/Q8_1 paths) remain exercised.
- INT8 KV fixtures are skipped in the two `--flash-fp8` tests; no tolerance
  thresholds were changed.
- `--flash-fp8` is accepted only as the sole argument of those two programs;
  combining it with other flags exits with status 2 rather than running a
  partial/default including INT8 KV.

The default `mistral5_sdsa_parity` suite runs every KV format (FP8, INT8, BF16),
the `tiny` attention test, and the `sampled_exactly_topk_r512` top-k case. The
upstream SDSA fixes are included:

- `ed7cc6e34`: the INT8/FP8 FP64 reference copies its four KV scales with
  `std::memcpy` instead of casting a `uint8_t*` to `float*` (the strict-aliasing
  UB behind the old `mc_rows_max_abs=4.779` INT8 mismatch).
- `e4f1b2f5e`: both 16-head and 8-head tensor-core attention kernels floor
  `amax` with `kTcMinAmax = 0x1p-119f` before computing the FP8/INT8 code
  scale, keeping tiny weights finite.
- `475940356`: the sampled top-k inserts a `__syncthreads()` before clearing
  `sm.n_gt` so a warp that read the candidate count cannot race the clear.

## Expected limitations

- The GPU profile requires two CUDA GPUs (Blackwell sm_120/sm_121 for the full
  kernel set) with peer access for the TP=2 exchanges. Missing devices must
  not be mistaken for a pass: tests either skip with return code 77 (CTest
  reports `Skipped` where `SKIP_RETURN_CODE 77` is set) or fail; a plain
  `Passed` requires GPU execution.
- `mistral5_prefill_tp2_ops_test --flash-fp8` returns 77 when only one GPU is
  present, matching its existing 2-GPU requirement.
- `native_expert_parity --flash-mxfp4`, `moe_mxfp8_test --flash-mxfp4`, and
  `mistral5_tp_flash_mxfp4_test` are now registered with their implementations
  in the tree (`tests/kernels/native_expert_parity.cpp`,
  `tests/kernels/moe_mxfp8_test.cpp`,
  `src/models/mistral5/tp_flash_mxfp4_test.cpp`). The last is a synthetic
  host-only regression test; it does not read model weights or prove full-pack
  parity. `native_expert_parity --flash-mxfp4` (and every other GPU mode) checks
  `cudaGetDeviceCount` at startup and returns 77 when no CUDA device exists,
  matching `moe_mxfp8_test --flash-mxfp4`; its CPU-only modes (`--q8k-quant`,
  `--cpu-synthetic`, `--mxfp4`) still run without a device.
- The generic `mistral5_sdsa_parity` INT8 KV failure from the v6/v7 window is
  resolved at the source: the FP64 reference's strict-aliasing UB is fixed
  (`ed7cc6e34`), the tensor-core code-scale floor is applied to both the
  16-head and 8-head kernels (`e4f1b2f5e`), and the sampled top-k candidate
  count race is fenced (`475940356`). No tolerance threshold was relaxed.
  Excluding INT8 KV from the `--flash-fp8` profile entries remains a profile
  choice for FP8-KV Flash deployments, not a waiver.
- `meta.base_pack` / `base_sections` delta-pack inheritance is supported in
  `ModelFile::open`, the `GgufFile` view, `tools/model_file.py`, expert RAM
  loading, and Mistral5's expert loaders. `ModelFile::open` validates the base
  section header's `bytes` and `sha256` against `meta.base_sections[name]`
  (header-only, no payload reread), matching `tools/model_file.py`. For a delta
  pack whose `experts` section is inherited, `pack_.experts_range` carries the
  base pack part's path/offset and Mistral5 opens `experts_fd_` on
  `pack_.experts_range.path` (closed safely when distinct from `fd_`); dense
  tensors keep `fd_` / `req.paths.front()`. Both the single-GPU/peer
  `ExpertTierSpec` (`model.cpp`) and the TP2 `TpExpertStore::Config`
  (`model_tp2.cpp` + `tp_experts.cpp`) receive that `experts_fd_` and
  `pack_.experts_range.path` (`expert_source.hpp`), with the file-backed and
  RAM-backed TP2 branches falling back to `cfg.path` / `reads.file(cfg.path)`
  when `cfg.fd < 0`; `expert_tier_ram.cpp` does the same with `s.path`.
  `model_file_base_pack_test` (C++) and `model_file_base_pack_test.py` exercise
  it on synthetic `.basalt` packs, including the TP2 expert source resolution
  and the base-section sha256 refusal.
- The profile commands above were verified only as local/static examples on a
  host without an NVIDIA GPU; no GPU execution or serving results are claimed
  here. The offline plan helper was tested against the saved 37-layer X870E
  Flash plan logs, a synthetic consistent 36-layer plan, and mutated plans
  only.
