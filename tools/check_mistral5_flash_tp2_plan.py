#!/usr/bin/env python3
"""Fail-closed offline check for a Mistral-5-Flash TP=2 --gpu-plan log.

Checks the selected memory plan (not the advertised kv.supported list):
  * selected memory.kv == "fp8", consistent with kv.supported
  * mode == "tensor", devices == "1,0" (the expected --gpu 1,0 order),
    no error, usable verdict ("fits" or "ram"), empty why
  * context 16384, two tensor cards with roles main/tensor and device order
    0,1 (visible 1,0 when present)
  * expert arithmetic, without hardcoded total or per-card expert counts:
      experts.total == sum(card experts) + host experts
      experts.bytes == experts.total * EXPERT_BLOB_BYTES
      cards[i].experts.bytes == cards[i].experts.count * EXPERT_BLOB_BYTES
      total == n_layers * n_expert when those fields are present
      host.expert_bytes is 0 (file-backed mapping) or host.experts *
      EXPERT_BLOB_BYTES
      counts and byte fields are positive, and the two card counts balance
      within one slot (max - min <= 1)

This is a plan-shape check only. It does NOT prove the model weights are MXFP4,
and no KV field or memory plan can prove that. Before interpreting a pass for
Mistral-5-Flash-422B MXFP4, separately require:
  1. MXFP4 proof from the full pack via the verified loader.
  2. Explicit live /metrics evidence engine.kv=fp8 from the running engine.

Exit 0 only when every given log passes; exit 1 otherwise (including IO and
JSON parse failures). No GPU, network or model access is used.
"""

import json
import sys

EXPERT_BLOB_BYTES = 11698176  # Flash MXFP4 up/down 1536 x 7168, 17 B / 32 values
EXPECTED_DEVICES = "1,0"
EXPECTED_CONTEXT = 16384
MAX_CARD_SKEW = 1


def load_plan(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError as e:
        raise ValueError("cannot read log: %s" % e)
    objs = []
    for n, line in enumerate(lines, 1):
        if line.lstrip().startswith("{"):
            try:
                obj = json.loads(line)
            except ValueError as e:
                raise ValueError("invalid JSON on line %d: %s" % (n, e))
            if not isinstance(obj, dict):
                raise ValueError("JSON object expected on line %d" % n)
            objs.append(obj)
    if not objs:
        raise ValueError("no plan JSON object found")
    return objs[-1]


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _positive_int(value):
    return _is_int(value) and value > 0


def _nonneg_int(value):
    return _is_int(value) and value >= 0


def _first_field(sources, keys):
    """Return (value, name) for the first key present in sources, else (None, None)."""
    for obj, name in sources:
        if not isinstance(obj, dict):
            continue
        for key in keys:
            if key in obj:
                return obj[key], "%s.%s" % (name, key)
    return None, None


def check(plan):
    errs = []
    if not isinstance(plan, dict):
        return ["plan JSON is not an object"]
    if plan.get("error") not in (None, ""):
        errs.append("top-level error is non-empty: %r" % (plan.get("error"),))
    if plan.get("ok") is False:
        errs.append("top-level ok is false")
    if plan.get("arch") != "mistral5":
        errs.append("arch != 'mistral5': %r" % (plan.get("arch"),))
    if plan.get("mode") != "tensor":
        errs.append("mode != 'tensor': %r" % (plan.get("mode"),))
    if plan.get("devices") != EXPECTED_DEVICES:
        errs.append("devices != %r: %r" % (EXPECTED_DEVICES, plan.get("devices")))
    if plan.get("max_context") != EXPECTED_CONTEXT:
        errs.append("max_context != %d: %r" % (EXPECTED_CONTEXT, plan.get("max_context")))
    visible = plan.get("visible_count")
    if visible is not None and visible != 2:
        errs.append("visible_count != 2: %r" % (visible,))

    top_cards = plan.get("cards")
    if top_cards is not None:
        if not isinstance(top_cards, list) or len(top_cards) != 2:
            errs.append("top-level cards must hold exactly two chosen GPUs")
        else:
            vis = [c.get("visible") if isinstance(c, dict) else None for c in top_cards]
            if vis != [1, 0]:
                errs.append("top-level cards visible order != [1, 0]: %r" % (vis,))
            tokens = [c.get("token") if isinstance(c, dict) else None for c in top_cards]
            if any(t is not None for t in tokens) and tokens != ["1", "0"]:
                errs.append("top-level cards token order != ['1', '0']: %r" % (tokens,))

    kvtop = plan.get("kv")
    if not isinstance(kvtop, dict):
        errs.append("kv is missing or not an object")
        supported = None
    else:
        supported = kvtop.get("supported")
        if not isinstance(supported, list) or not all(isinstance(x, str) for x in supported):
            errs.append("kv.supported is not a list of strings")
            supported = None
        elif "fp8" not in supported:
            errs.append("kv.supported does not advertise fp8: %r" % (supported,))
        if "default" in kvtop and kvtop.get("default") != "fp8":
            errs.append("kv.default != 'fp8': %r" % (kvtop.get("default"),))

    mem = plan.get("memory")
    if not isinstance(mem, dict):
        errs.append("memory is missing or not an object; no selected plan")
        return errs
    if mem.get("kv") != "fp8":
        errs.append("selected memory.kv != 'fp8': %r" % (mem.get("kv"),))
    if supported is not None and mem.get("kv") not in supported:
        errs.append("contradiction: selected memory.kv %r not in kv.supported %r"
                    % (mem.get("kv"), supported))
    if mem.get("verdict") not in ("fits", "ram"):
        errs.append("selected memory.verdict is not usable: %r" % (mem.get("verdict"),))
    if mem.get("why") != "":
        errs.append("selected memory.why is not empty: %r" % (mem.get("why"),))
    if mem.get("context") != EXPECTED_CONTEXT:
        errs.append("memory.context != %d: %r" % (EXPECTED_CONTEXT, mem.get("context")))

    experts = mem.get("experts")
    total = None
    if not isinstance(experts, dict):
        errs.append("memory.experts is missing or not an object")
    else:
        total = experts.get("total")
        if not _positive_int(total):
            errs.append("experts.total is not a positive integer: %r" % (total,))
        total_bytes = experts.get("bytes")
        if not _positive_int(total_bytes):
            errs.append("experts.bytes is not a positive integer: %r" % (total_bytes,))
        elif _positive_int(total) and total_bytes != total * EXPERT_BLOB_BYTES:
            errs.append("experts.bytes %d != total %d * %d"
                        % (total_bytes, total, EXPERT_BLOB_BYTES))

    cards = mem.get("cards")
    counts = []
    if not isinstance(cards, list) or len(cards) != 2:
        errs.append("memory.cards must hold exactly two cards")
    else:
        roles = [c.get("role") if isinstance(c, dict) else None for c in cards]
        if roles != ["main", "tensor"]:
            errs.append("card roles != ['main', 'tensor']: %r" % (roles,))
        devices = [c.get("device") if isinstance(c, dict) else None for c in cards]
        if devices != [0, 1]:
            errs.append("card device order != [0, 1]: %r" % (devices,))
        visibles = [c.get("visible") if isinstance(c, dict) else None for c in cards]
        if any(v is not None for v in visibles) and visibles != [1, 0]:
            errs.append("card visible order != [1, 0]: %r" % (visibles,))
        for i, c in enumerate(cards):
            e = c.get("experts") if isinstance(c, dict) else None
            if not isinstance(e, dict):
                errs.append("cards[%d].experts missing" % i)
                counts.append(None)
                continue
            count = e.get("count")
            if not _positive_int(count):
                errs.append("cards[%d].experts.count is not a positive integer: %r"
                            % (i, count))
                counts.append(None)
            else:
                counts.append(count)
            b = e.get("bytes")
            if not _positive_int(b):
                errs.append("cards[%d].experts.bytes is not a positive integer: %r"
                            % (i, b))
            elif _positive_int(count) and b != count * EXPERT_BLOB_BYTES:
                errs.append("cards[%d].experts.bytes %d != count %d * %d"
                            % (i, b, count, EXPERT_BLOB_BYTES))
        if len(counts) == 2 and all(_is_int(c) for c in counts):
            if abs(counts[0] - counts[1]) > MAX_CARD_SKEW:
                errs.append("card expert counts are not balanced: %r (max skew %d)"
                            % (counts, MAX_CARD_SKEW))

    host = mem.get("host")
    host_n = None
    if not isinstance(host, dict):
        errs.append("memory.host is missing or not an object")
    else:
        host_n = host.get("experts")
        if not _nonneg_int(host_n):
            errs.append("host.experts is not a non-negative integer: %r" % (host_n,))
            host_n = None
        host_bytes = host.get("expert_bytes")
        if host_bytes is not None:
            if not _nonneg_int(host_bytes):
                errs.append("host.expert_bytes is not a non-negative integer: %r"
                            % (host_bytes,))
            elif host_n is not None and host_bytes not in (0, host_n * EXPERT_BLOB_BYTES):
                errs.append("host.expert_bytes %d is neither 0 nor host experts %d * %d"
                            % (host_bytes, host_n, EXPERT_BLOB_BYTES))

    if (_positive_int(total) and isinstance(host, dict) and host_n is not None
            and len(counts) == 2 and all(_is_int(c) for c in counts)):
        if total != sum(counts) + host_n:
            errs.append("experts.total %d != cards %r + host %d"
                        % (total, counts, host_n))

    n_layers, lsrc = _first_field(
        ((experts, "experts"), (mem, "memory"), (plan, "plan")),
        ("n_layers", "layers", "layer_count"))
    n_expert, esrc = _first_field(
        ((experts, "experts"), (mem, "memory"), (plan, "plan")),
        ("n_expert", "experts_per_layer"))
    if n_layers is not None or n_expert is not None:
        if not _positive_int(n_layers):
            errs.append("%s is not a positive integer: %r" % (lsrc or "n_layers", n_layers))
        if not _positive_int(n_expert):
            errs.append("%s is not a positive integer: %r" % (esrc or "n_expert", n_expert))
        if (_positive_int(total) and _positive_int(n_layers) and _positive_int(n_expert)
                and total != n_layers * n_expert):
            errs.append("experts.total %d != n_layers %d * n_expert %d (%s, %s)"
                        % (total, n_layers, n_expert, lsrc, esrc))

    return errs


def describe(plan):
    mem = plan["memory"]
    cards = mem["cards"]
    return ("memory.kv=%s mode=%s devices=%s verdict=%s context=%d experts=%d cards=%s host=%d"
            % (mem.get("kv"), plan.get("mode"), plan.get("devices"), mem.get("verdict"),
               mem.get("context"), mem.get("experts", {}).get("total"),
               [c.get("experts", {}).get("count") for c in cards],
               mem.get("host", {}).get("experts")))


def main(argv):
    if len(argv) < 2:
        print("usage: %s PLAN_LOG [PLAN_LOG ...]" % argv[0], file=sys.stderr)
        return 1
    failed = False
    for path in argv[1:]:
        try:
            plan = load_plan(path)
            errs = check(plan)
        except ValueError as e:
            print("PLAN_FAIL %s: %s" % (path, e))
            failed = True
            continue
        if errs:
            failed = True
            for e in errs:
                print("PLAN_FAIL %s: %s" % (path, e))
        else:
            print("PLAN_OK %s: %s" % (path, describe(plan)))
    print("NOTE: plan shape only; not proof of MXFP4 weights or live /metrics engine.kv=fp8.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
