"""llmp usage-summary consumption tests (v3 part 1, r24)."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))

from moe_pick.usage import (CTX_PERCENTILES, UsageError, derive_ctx, derive_np,
                            derive_objective, load_usage_summary, select_model)


def _summary(models):
    return {"v": 1, "window": {"start_ms": 1, "end_ms": 2, "days": 0.1},
            "models": models}


def _entry(**kw):
    base = {"model": "m", "requests": 7,
            "ctx_need_tokens": {"p50": 747, "p90": 781, "p99": 900,
                                "max": 1000, "source": "server"},
            "prefill_share": 0.1,
            "peak_parallel_conversations": 1, "peak_concurrent_requests": 1}
    base.update(kw)
    return base


def _write(data):
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(data, f)
    f.close()
    return f.name


class TestLoadUsageSummary(unittest.TestCase):
    def test_valid(self):
        path = _write(_summary([_entry()]))
        self.addCleanup(os.unlink, path)
        data = load_usage_summary(path)
        self.assertEqual(data["v"], 1)
        self.assertEqual(len(data["models"]), 1)

    def test_missing_file(self):
        with self.assertRaises(UsageError):
            load_usage_summary("/nonexistent/summary.json")

    def test_bad_json(self):
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        f.write("{not json")
        f.close()
        self.addCleanup(os.unlink, f.name)
        with self.assertRaises(UsageError):
            load_usage_summary(f.name)

    def test_non_object_root(self):
        path = _write([1, 2, 3])
        self.addCleanup(os.unlink, path)
        with self.assertRaises(UsageError):
            load_usage_summary(path)

    def test_wrong_version(self):
        path = _write({"v": 99, "models": [_entry()]})
        self.addCleanup(os.unlink, path)
        with self.assertRaises(UsageError) as ctx:
            load_usage_summary(path)
        self.assertIn("version", str(ctx.exception))

    def test_empty_models(self):
        path = _write({"v": 1, "models": []})
        self.addCleanup(os.unlink, path)
        with self.assertRaises(UsageError):
            load_usage_summary(path)


class TestSelectModel(unittest.TestCase):
    def test_single_model_auto(self):
        entry = select_model(_summary([_entry(model="only")]), None)
        self.assertEqual(entry["model"], "only")

    def test_multiple_requires_name(self):
        s = _summary([_entry(model="a"), _entry(model="b")])
        with self.assertRaises(UsageError) as ctx:
            select_model(s, None)
        self.assertIn("a", str(ctx.exception))
        self.assertIn("b", str(ctx.exception))

    def test_named_selection(self):
        s = _summary([_entry(model="a"), _entry(model="b", requests=99)])
        self.assertEqual(select_model(s, "b")["requests"], 99)

    def test_unknown_name(self):
        s = _summary([_entry(model="a")])
        with self.assertRaises(UsageError) as ctx:
            select_model(s, "zzz")
        self.assertIn("zzz", str(ctx.exception))


class TestDeriveCtx(unittest.TestCase):
    def test_rounds_up_to_1024(self):
        # 2000 -> next 1024 multiple is 2048 (above the n_predict+1024
        # floor of 1152, so the floor does not bind)
        entry = _entry(ctx_need_tokens={"p50": 2000, "p90": 2000, "p99": 2000,
                                        "max": 2000, "source": "server"})
        ctx, info = derive_ctx(entry, "p90", n_predict=128)
        self.assertEqual(ctx, 2048)
        self.assertEqual(info["raw_tokens"], 2000)
        self.assertEqual(info["source"], "server")
        self.assertEqual(info["percentile"], "p90")

    def test_percentile_choice(self):
        ctx, _ = derive_ctx(_entry(), "max", n_predict=128)
        # 1000 rounds to 1024 but the bench floor (128 + 1024) binds
        self.assertEqual(ctx, 1152)
        ctx, _ = derive_ctx(_entry(ctx_need_tokens={
            "p50": 5000, "p90": 5000, "p99": 5000, "max": 5000}), "p50", 128)
        self.assertEqual(ctx, 5120)  # 5000 -> 5120

    def test_floor_covers_bench_completion(self):
        # tiny ctx need, large n_predict: floored at n_predict + 1024
        ctx, info = derive_ctx(_entry(ctx_need_tokens={
            "p50": 10, "p90": 10, "p99": 10, "max": 10}), "p90", 4096)
        self.assertEqual(ctx, 4096 + 1024)
        self.assertEqual(info["floored_at"], 4096 + 1024)

    def test_not_measured(self):
        with self.assertRaises(UsageError):
            derive_ctx(_entry(ctx_need_tokens=None), "p90", 128)

    def test_missing_percentile(self):
        with self.assertRaises(UsageError):
            derive_ctx(_entry(ctx_need_tokens={"p50": 100}), "p99", 128)

    def test_bad_value(self):
        with self.assertRaises(UsageError):
            derive_ctx(_entry(ctx_need_tokens={
                "p50": -5, "p90": -5, "p99": -5, "max": -5}), "p90", 128)

    def test_bad_percentile_name(self):
        with self.assertRaises(UsageError):
            derive_ctx(_entry(), "p999", 128)


class TestDeriveCtxWithNp(unittest.TestCase):
    """r25: with np slots the -c total must be per_slot * np (each slot
    gets ctx/np tokens — engine-verified slot_ctx semantics)."""

    def test_scales_total_by_np(self):
        entry = _entry(ctx_need_tokens={"p50": 4000, "p90": 4000, "p99": 4000,
                                        "max": 4000, "source": "server"})
        total, info = derive_ctx(entry, "p90", n_predict=128, np=2)
        self.assertEqual(info["per_slot"], 4096)
        self.assertEqual(total, 4096 * 2)
        self.assertEqual(info["np"], 2)
        self.assertEqual(info["ctx"], total)

    def test_np_one_unchanged(self):
        entry = _entry(ctx_need_tokens={"p50": 4000, "p90": 4000, "p99": 4000,
                                        "max": 4000, "source": "server"})
        total, info = derive_ctx(entry, "p90", n_predict=128, np=1)
        self.assertEqual(total, 4096)

    def test_floor_is_per_slot(self):
        # tiny need, np 4: floor binds per slot, then scales
        entry = _entry(ctx_need_tokens={"p50": 10, "p90": 10, "p99": 10,
                                        "max": 10})
        total, info = derive_ctx(entry, "p90", n_predict=128, np=4)
        self.assertEqual(info["per_slot"], 128 + 1024)
        self.assertEqual(total, (128 + 1024) * 4)


class TestDeriveNp(unittest.TestCase):
    def test_valid_peak(self):
        np, info = derive_np(_entry(peak_concurrent_requests=3))
        self.assertEqual(np, 3)
        self.assertEqual(info["derived"], 3)

    def test_not_measured(self):
        np, info = derive_np(_entry(peak_concurrent_requests=None))
        self.assertIsNone(np)
        self.assertIn("not measured", info["reason"])

    def test_invalid(self):
        for bad in (0, -1, 2.5, "2", True):
            with self.assertRaises(UsageError):
                derive_np(_entry(peak_concurrent_requests=bad))

    def test_conversations_source(self):
        # r26: --np-from conversations picks peak_parallel_conversations
        np, info = derive_np(_entry(peak_concurrent_requests=2,
                                    peak_parallel_conversations=5),
                             source="conversations")
        self.assertEqual(np, 5)
        self.assertEqual(info["field"], "peak_parallel_conversations")
        self.assertIn("estimate", info["caveat"])

    def test_requests_source_default(self):
        np, info = derive_np(_entry(peak_concurrent_requests=2,
                                    peak_parallel_conversations=5))
        self.assertEqual(np, 2)
        self.assertEqual(info["field"], "peak_concurrent_requests")
        self.assertNotIn("caveat", info)

    def test_conversations_not_measured(self):
        np, info = derive_np(_entry(peak_parallel_conversations=None),
                             source="conversations")
        self.assertIsNone(np)
        self.assertIn("peak_parallel_conversations", info["reason"])

    def test_unknown_source(self):
        with self.assertRaises(UsageError):
            derive_np(_entry(), source="sessions")


class TestDeriveObjective(unittest.TestCase):
    def test_bands(self):
        obj, info = derive_objective(_entry(prefill_share=0.6))
        self.assertEqual(obj, "prefill")
        obj, _ = derive_objective(_entry(prefill_share=0.5))
        self.assertEqual(obj, "prefill")
        obj, _ = derive_objective(_entry(prefill_share=0.3))
        self.assertEqual(obj, "balanced")
        obj, _ = derive_objective(_entry(prefill_share=0.25))
        self.assertEqual(obj, "decode")
        obj, _ = derive_objective(_entry(prefill_share=0.05))
        self.assertEqual(obj, "decode")
        self.assertIn("bands", info)

    def test_not_measured(self):
        obj, info = derive_objective(_entry(prefill_share=None))
        self.assertIsNone(obj)
        self.assertIn("not measured", info["reason"])

    def test_invalid_share(self):
        with self.assertRaises(UsageError):
            derive_objective(_entry(prefill_share=1.5))
        with self.assertRaises(UsageError):
            derive_objective(_entry(prefill_share="high"))


if __name__ == "__main__":
    unittest.main()
