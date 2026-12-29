"""Tests for check_mistral5_flash_tp2_plan: plan consistency without fixed geometry."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import check_mistral5_flash_tp2_plan as plan_check  # noqa: E402

TOOL = TOOLS / "check_mistral5_flash_tp2_plan.py"
PER_EXPERT = plan_check.EXPERT_BLOB_BYTES

# A real saved 37-layer Mistral-5-Flash TP=2 plan (--gpu 1,0, fp8 KV, 16k).
REAL_LOG = (
    '{"arch":"mistral5","model":"","community_kv":"","quality_flags":"","quality_window":"1","lossy":"",'
    '"kv":{"supported":["fp8","int8"],"default":"fp8","experimental":[]},"spec":4,"max_context":16384,'
    '"devices":"1,0","cards":[{"visible":1,"token":"1","smi":1,"name":"RTX PRO 6000 Blackwell Workstation Edition"},'
    '{"visible":0,"token":"0","smi":0,"name":"RTX PRO 6000 Blackwell Workstation Edition"}],"mode":"tensor",'
    '"shares":[],"notes":[],"warning":"","error":"","visible_count":2,"memory":{"kv":"fp8","context":16384,'
    '"verdict":"ram","why":"","experts":{"total":18944,"bytes":221610246144},"cards":[{"device":0,"visible":1,'
    '"role":"main","free":101270880256,"total":102036537344,"reclaimed":0,"reserve":536870912,"weights":9146894848,'
    '"kv":{"bytes":359973376,"per_token":9232,"full":359973376},"workspace":128251392,"runtime":8625408,"vision":0,'
    '"experts":{"count":7780,"full":7780,"bytes":91011809280,"share":0.4107},"used":100655554304},{"device":1,'
    '"visible":0,"role":"tensor","free":101270880256,"total":102036537344,"reclaimed":0,"reserve":536870912,'
    '"weights":9146896896,"kv":{"bytes":359973376,"per_token":9232,"full":359973376},"workspace":90502656,'
    '"runtime":8625408,"vision":0,"experts":{"count":7780,"full":7780,"bytes":91011809280,"share":0.4107},'
    '"used":100617807616}],"host":{"experts":3384,"expert_bytes":0,"ple_mode":"","ple":0,"pinned":2952984832,'
    '"pageable":0,"total":2952984832,"available":253835051008},"largest_context":{"fp8":{"starts":1048576,'
    '"fits":0},"int8":{"starts":1048576,"fits":0}}}}'
)


def old_geometry(plan):
    """Rewrite a plan to the older 36-layer 18432 = 6912 + 6912 + 4608 geometry, arithmetically exact."""
    plan = copy.deepcopy(plan)
    mem = plan["memory"]
    mem["experts"]["total"] = 18432
    mem["experts"]["bytes"] = 18432 * PER_EXPERT
    for card in mem["cards"]:
        card["experts"]["count"] = 6912
        card["experts"]["full"] = 6912
        card["experts"]["bytes"] = 6912 * PER_EXPERT
    mem["host"]["experts"] = 4608
    return plan


class Check(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(REAL_LOG)

    def fails(self, plan, fragment=None):
        errs = plan_check.check(plan)
        self.assertTrue(errs, "plan unexpectedly passed")
        if fragment is not None:
            self.assertTrue(any(fragment in e for e in errs), errs)
        return errs

    def test_real_37_layer_plan_passes(self):
        self.assertEqual(plan_check.check(self.plan), [])
        mem = self.plan["memory"]
        self.assertEqual(mem["experts"]["total"], 18944)
        self.assertEqual([c["experts"]["count"] for c in mem["cards"]], [7780, 7780])
        self.assertEqual(mem["host"]["experts"], 3384)
        self.assertEqual(mem["experts"]["bytes"], 18944 * PER_EXPERT)
        self.assertEqual(2 * 7780 + 3384, 18944)

    def test_old_geometry_passes_when_consistent(self):
        old = old_geometry(self.plan)
        self.assertEqual(plan_check.check(old), [])
        self.assertEqual(old["memory"]["experts"]["total"], 18432)
        self.assertEqual([c["experts"]["count"] for c in old["memory"]["cards"]], [6912, 6912])
        self.assertEqual(old["memory"]["host"]["experts"], 4608)

    def test_layer_and_expert_fields_must_match_total(self):
        ok = copy.deepcopy(self.plan)
        ok["memory"]["experts"]["n_layers"] = 37
        ok["memory"]["experts"]["n_expert"] = 512
        self.assertEqual(plan_check.check(ok), [])
        ok = copy.deepcopy(self.plan)
        ok["memory"]["n_layers"] = 37
        ok["memory"]["n_expert"] = 512
        self.assertEqual(plan_check.check(ok), [])
        bad = copy.deepcopy(self.plan)
        bad["memory"]["experts"]["n_layers"] = 36
        bad["memory"]["experts"]["n_expert"] = 512
        self.fails(bad, "n_layers")
        bad = copy.deepcopy(self.plan)
        bad["memory"]["n_layers"] = 37
        bad["memory"]["n_expert"] = 511
        self.fails(bad, "n_expert")
        bad = copy.deepcopy(self.plan)
        bad["memory"]["n_layers"] = "37"
        bad["memory"]["n_expert"] = 512
        self.fails(bad, "n_layers")

    def test_wrong_kv_fails(self):
        bad = copy.deepcopy(self.plan)
        bad["memory"]["kv"] = "int8"
        self.fails(bad, "memory.kv")
        bad = copy.deepcopy(self.plan)
        bad["kv"]["supported"] = ["int8"]
        self.fails(bad, "kv.supported")
        bad = copy.deepcopy(self.plan)
        bad["kv"]["default"] = "int8"
        self.fails(bad, "kv.default")

    def test_wrong_device_order_fails(self):
        bad = copy.deepcopy(self.plan)
        bad["devices"] = "0,1"
        self.fails(bad, "devices")
        bad = copy.deepcopy(self.plan)
        bad["cards"][0]["visible"], bad["cards"][1]["visible"] = 0, 1
        self.fails(bad, "visible order")
        bad = copy.deepcopy(self.plan)
        bad["cards"][0]["token"], bad["cards"][1]["token"] = "0", "1"
        self.fails(bad, "token order")
        bad = copy.deepcopy(self.plan)
        bad["memory"]["cards"][0]["role"], bad["memory"]["cards"][1]["role"] = "tensor", "main"
        self.fails(bad, "roles")
        bad = copy.deepcopy(self.plan)
        bad["memory"]["cards"][0]["device"], bad["memory"]["cards"][1]["device"] = 1, 0
        self.fails(bad, "device order")
        bad = copy.deepcopy(self.plan)
        bad["memory"]["cards"][0]["visible"], bad["memory"]["cards"][1]["visible"] = 0, 1
        self.fails(bad, "visible order")

    def test_verdict_why_and_context_fail(self):
        for verdict in ("no", "unknown", None):
            bad = copy.deepcopy(self.plan)
            bad["memory"]["verdict"] = verdict
            self.fails(bad, "verdict")
        bad = copy.deepcopy(self.plan)
        bad["memory"]["why"] = "not enough memory"
        self.fails(bad, "why")
        bad = copy.deepcopy(self.plan)
        bad["memory"]["context"] = 8192
        self.fails(bad, "memory.context")
        bad = copy.deepcopy(self.plan)
        bad["max_context"] = 8192
        self.fails(bad, "max_context")

    def test_total_must_equal_cards_plus_host(self):
        bad = copy.deepcopy(self.plan)
        bad["memory"]["host"]["experts"] = 3385
        self.fails(bad, "experts.total")

    def test_byte_arithmetic_must_match(self):
        bad = copy.deepcopy(self.plan)
        bad["memory"]["experts"]["bytes"] += 1
        self.fails(bad, "experts.bytes")
        bad = copy.deepcopy(self.plan)
        bad["memory"]["cards"][0]["experts"]["bytes"] += 1
        self.fails(bad, "cards[0].experts.bytes")
        bad = copy.deepcopy(self.plan)
        bad["memory"]["host"]["expert_bytes"] = 1
        self.fails(bad, "host.expert_bytes")
        ok = copy.deepcopy(self.plan)
        ok["memory"]["host"]["expert_bytes"] = 3384 * PER_EXPERT
        self.assertEqual(plan_check.check(ok), [])
        ok = copy.deepcopy(self.plan)
        del ok["memory"]["host"]["expert_bytes"]
        self.assertEqual(plan_check.check(ok), [])

    def test_unbalanced_cards_fail_even_when_sum_and_bytes_match(self):
        bad = copy.deepcopy(self.plan)
        cards = bad["memory"]["cards"]
        cards[0]["experts"]["count"] = 8000
        cards[0]["experts"]["bytes"] = 8000 * PER_EXPERT
        cards[1]["experts"]["count"] = 7560
        cards[1]["experts"]["bytes"] = 7560 * PER_EXPERT
        self.assertEqual(8000 + 7560 + 3384, 18944)
        self.fails(bad, "not balanced")

    def test_non_positive_and_bool_counts_fail(self):
        bad = copy.deepcopy(self.plan)
        bad["memory"]["cards"][0]["experts"]["count"] = 0
        bad["memory"]["cards"][0]["experts"]["bytes"] = 0
        self.fails(bad, "not a positive integer")
        bad = copy.deepcopy(self.plan)
        bad["memory"]["experts"]["total"] = 0
        bad["memory"]["experts"]["bytes"] = 0
        self.fails(bad, "not a positive integer")
        bad = copy.deepcopy(self.plan)
        bad["memory"]["host"]["experts"] = -1
        self.fails(bad, "host.experts")
        bad = copy.deepcopy(self.plan)
        bad["memory"]["cards"][0]["experts"]["count"] = True
        self.fails(bad, "not a positive integer")

    def test_missing_required_fields_fail(self):
        paths = [
            ("arch",), ("mode",), ("devices",), ("max_context",), ("kv",), ("kv", "supported"),
            ("memory",), ("memory", "kv"), ("memory", "context"), ("memory", "verdict"),
            ("memory", "why"), ("memory", "experts"), ("memory", "experts", "total"),
            ("memory", "experts", "bytes"), ("memory", "cards"),
            ("memory", "cards", 0, "experts"), ("memory", "cards", 0, "experts", "count"),
            ("memory", "cards", 0, "experts", "bytes"), ("memory", "host"),
            ("memory", "host", "experts"),
        ]
        for path in paths:
            with self.subTest(path=path):
                bad = copy.deepcopy(self.plan)
                obj = bad
                for key in path[:-1]:
                    obj = obj[key]
                del obj[path[-1]]
                self.fails(bad)


class CommandLine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.real = self.write("real.log", REAL_LOG)
        self.old = self.write("old.log", json.dumps(old_geometry(json.loads(REAL_LOG))))
        bad = json.loads(REAL_LOG)
        bad["memory"]["kv"] = "int8"
        self.bad = self.write("bad.log", json.dumps(bad))

    def write(self, name, text, prefix="noise line\n"):
        p = self.root / name
        p.write_text(prefix + text + "\n", encoding="utf-8")
        return p

    def run_tool(self, *paths):
        return subprocess.run([sys.executable, str(TOOL)] + [str(p) for p in paths],
                              capture_output=True, text=True)

    def test_consistent_logs_exit_zero_with_plan_ok(self):
        res = self.run_tool(self.real, self.old)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertEqual(res.stdout.count("PLAN_OK"), 2)
        self.assertNotIn("PLAN_FAIL", res.stdout)
        self.assertIn("experts=18944 cards=[7780, 7780] host=3384", res.stdout)
        self.assertIn("experts=18432 cards=[6912, 6912] host=4608", res.stdout)

    def test_mutated_log_exits_nonzero_with_plan_fail(self):
        res = self.run_tool(self.bad)
        self.assertEqual(res.returncode, 1)
        self.assertIn("PLAN_FAIL", res.stdout)
        self.assertIn("memory.kv", res.stdout)
        self.assertEqual(self.run_tool(self.real, self.bad).returncode, 1)

    def test_missing_and_malformed_logs_fail_closed(self):
        missing = self.root / "missing.log"
        self.assertEqual(self.run_tool(missing).returncode, 1)
        malformed = self.write("malformed.log", '{"not closed": ', prefix="")
        self.assertEqual(self.run_tool(malformed).returncode, 1)
        empty = self.root / "empty.log"
        empty.write_text("no json here\n", encoding="utf-8")
        self.assertEqual(self.run_tool(empty).returncode, 1)
        res = self.run_tool()
        self.assertEqual(res.returncode, 1)
        self.assertIn("usage:", res.stderr)


if __name__ == "__main__":
    unittest.main()
