#!/usr/bin/env python3
"""Synthetic meta.base_pack / base_sections inheritance test for tools/model_file.py.

Writes one-file .basalt base and delta packs (no model weights) and checks that a delta ModelFile inherits sections
it lacks, validates declared bytes/sha256, lets its own sections win, and resolves inherited sections to the base part.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
from model_file import ModelFile, ModelWriter  # noqa: E402

FAILURES = 0


def check(ok: bool, what: str) -> None:
    global FAILURES
    print("  %-78s %s" % (what, "ok" if ok else "FAIL"))
    if not ok:
        FAILURES += 1


def write_pack(path: str, sections: list[tuple[str, bytes]]) -> None:
    w = ModelWriter(path)
    for name, data in sections:
        w.add_bytes(name, data)
    w.close()


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="basalt-base-pack-py-") as tmp:
        base = os.path.join(tmp, "base.basalt")
        gguf = bytes(range(256)) * 16
        experts = b"q" * (3 * 4096 + 7)
        aux = bytes((i * 13 + 5) % 256 for i in range(1024))
        base_meta = json.dumps({"format": "basalt", "base_only": "yes"}).encode()
        write_pack(base, [("meta", base_meta), ("gguf", gguf), ("experts", experts), ("aux", aux)])
        base_sections = {
            "gguf": {"bytes": len(gguf)},
            "experts": {"bytes": len(experts), "sha256": hashlib.sha256(experts).hexdigest()},
            "aux": {"bytes": len(aux)},
        }
        delta_meta = json.dumps({
            "format": "basalt",
            "base_pack": "base.basalt",
            "base_sections": base_sections,
        }).encode()
        delta = os.path.join(tmp, "delta.basalt")
        write_pack(delta, [("meta", delta_meta)])

        print("1. a delta inherits missing sections from a relative base_pack")
        m = ModelFile(delta)
        check(m.parts[0] == delta and m.parts[1] == base, "parts list the delta then the base pack")
        check(m.at("meta")[0] == delta and m.at("meta")[1] == ModelFile(delta).section("meta")[0],
              "the delta's own meta stays in the delta")
        for name, data in (("gguf", gguf), ("experts", experts), ("aux", aux)):
            check(name in m.sections and m.at(name)[0] == base and m.read(name) == data,
                  "%s is read from the base pack" % name)
            check(m.part_of[name] == 1, "%s maps to the base part index" % name)
        check(set(m.names()) == {"meta", "gguf", "experts", "aux"}, "names include own and inherited sections")

        print("2. delta sections win and base_sections mismatches are refused")
        own_meta = json.dumps({
            "format": "basalt",
            "base_pack": "base.basalt",
            "base_sections": {"experts": {"bytes": len(experts)}},
        }).encode()
        override = os.path.join(tmp, "override.basalt")
        write_pack(override, [("meta", own_meta), ("experts", b"mine")])
        om = ModelFile(override)
        check(om.at("experts")[0] == override and om.read("experts") == b"mine", "the delta's experts hides the base's")
        check(om.read("gguf") == gguf, "other sections still inherit")

        bad_size = os.path.join(tmp, "bad-size.basalt")
        write_pack(bad_size, [("meta", json.dumps({
            "format": "basalt", "base_pack": "base.basalt", "base_sections": {"experts": {"bytes": 123}}
        }).encode())])
        try:
            ModelFile(bad_size)
            check(False, "size mismatch must raise")
        except ValueError as e:
            check("base_pack section experts size mismatch" in str(e), "size mismatch refused: %s" % e)

        bad_sha = os.path.join(tmp, "bad-sha.basalt")
        write_pack(bad_sha, [("meta", json.dumps({
            "format": "basalt", "base_pack": "base.basalt",
            "base_sections": {"experts": {"sha256": "00" * 32}},
        }).encode())])
        try:
            ModelFile(bad_sha)
            check(False, "sha256 mismatch must raise")
        except ValueError as e:
            check("base_pack section experts sha256 mismatch" in str(e), "sha256 mismatch refused: %s" % e)

        missing = os.path.join(tmp, "missing.basalt")
        write_pack(missing, [("meta", json.dumps({"format": "basalt", "base_pack": "nope.basalt"}).encode())])
        try:
            ModelFile(missing)
            check(False, "missing base must raise")
        except Exception as e:
            check("nope.basalt" in str(e), "missing base named: %s" % e)

    print("all passed" if not FAILURES else "FAILED")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
