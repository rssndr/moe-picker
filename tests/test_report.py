"""Tests for moe_pick.report (Task D). Run from repo root:

    python3 -m unittest tests.test_report -v

stdlib only (unittest, tempfile, json). Synthetic results.jsonl fixtures.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from moe_pick.report import ReportError, fmt_command, load_results, pareto_front, write_report


# ---------------------------------------------------------------- fixtures

def run_header(**overrides):
    header = {
        "kind": "run",
        "ts": "2026-01-01T00:00:00Z",
        "model": {
            "path": "/models/test-model.gguf",
            "architecture": "qwen3moe",
            "shards": ["/models/test-model-00001-of-00002.gguf",
                       "/models/test-model-00002-of-00002.gguf"],
            "identity": {"algo": "sha256", "shard_sha256": ["aaa111", "bbb222"],
                         "combined_sha256": "ccc333"},
        },
        "engine": {"bin": "/opt/llama.cpp/build/bin/llama-server", "commit": "abc1234"},
        "machine": {"hwprobe": {"gpu": "RTX 3070 Ti Laptop", "vram_mb": 8192}},
        "objective": "decode",
        "ctx": 32764,
        "vram_cap_mb": 7750,
        "cache_ram_mb": 0,
        "runs": 3,
        "cooldown_s": 20,
        "ub_grid": [1024, 2048],
        "kv_grid": ["q8_0", "q4_0"],
    }
    header.update(overrides)
    return header


def candidate(cid, *, fits=True, kv="q8_0", flags=None):
    return {
        "kind": "candidate",
        "id": cid,
        "ncmoe": 24,
        "ngl": 99,
        "ub": 2048,
        "kv": kv,
        "ctx": 32764,
        "fits": fits,
        "resident_bytes": 7000000000,
        "kv_bytes": 300000000,
        "total_bytes": 7300000000,
        "vram_cap_bytes": 8120000000,
        "flags": flags if flags is not None else
                 ["-ngl", "99", "-ncmoe", "24", "-ub", "2048",
                  "--cache-type-k", kv, "--cache-type-v", kv],
        "notes": "",
    }


def measure(cid, phase="run", run=1, order=1, error=None, **metrics):
    rec = {"kind": "measure", "candidate_id": cid, "order": order, "phase": phase, "run": run,
           "ttft_ms": None, "decode_tps": None, "prefill_tps": None, "load_s": None,
           "vram_peak_mb": None, "clock_avg_mhz": None, "throttle": False, "error": error}
    rec.update(metrics)
    return rec


def front_fixture():
    """Five candidates with hand-computed metric vectors.

    (decode_tps, ttft_ms, prefill_tps, vram_peak_mb, load_s)
      C1 (30, 800, 400, 7000, 40)
      C2 (28, 700, 450, 5900, 35)
      C3 (20, 900, 300, 5000, 50)
      C4 (25, 650, 380, 6000, 30)
      C5 (25, 750, 400, 6600, 40)  # dominated by C2 on every objective

    Hand-computed fronts:
      decode   (max decode, min vram):      [1, 2, 3]   (C4 dominated by C2, C5 by C2/C4)
      balanced (max decode, min ttft, min vram): [1, 2, 3, 4]  (C5 dominated by C2)
      prefill  (max prefill, min ttft, min vram): [2, 3, 4]    (C1 dominated by C2, C5 by C2)
      load     (min load, min vram, max decode): [1, 2, 3, 4]  (C5 dominated by C2/C4)
    """
    vectors = {
        1: (30, 800, 400, 7000, 40),
        2: (28, 700, 450, 5900, 35),
        3: (20, 900, 300, 5000, 50),
        4: (25, 650, 380, 6000, 30),
        5: (25, 750, 400, 6600, 40),
    }
    candidates = {cid: candidate(cid) for cid in vectors}
    measures = []
    for cid, (dec, ttft, pre, vram, load) in vectors.items():
        measures.append(measure(cid, phase="load", load_s=load))
        measures.append(measure(cid, phase="run", run=1, decode_tps=dec, ttft_ms=ttft,
                                prefill_tps=pre, vram_peak_mb=vram))
    return candidates, measures


def report_fixture_records():
    """results.jsonl records for write_report tests.

    Under objective "decode" (max decode_tps, min vram_peak_mb), medians:
      C1 (q8_0): decode 29,  ttft 820, prefill 405, vram 7405, load 41.2  -> front
      C2 (q4_0): decode 25,  ttft 705, prefill 445, vram 6050, load 35    -> front (trade-off vs C1)
      C3: only warmup + errored run                                        -> no successful runs
      C4: fits=false                                                       -> pruned infeasible
      C5: successful runs but decode_tps always null                       -> missing metrics
      C6: decode 21, vram 7495                                             -> dominated by id 1, 2
    Front = [1, 2]; recommended = candidate 1 (highest decode t/s).
    """
    return [
        run_header(),
        candidate(1, kv="q8_0"),
        candidate(2, kv="q4_0"),
        candidate(3, kv="q8_0"),
        candidate(4, fits=False, flags=[], kv="q8_0"),
        candidate(5, kv="q8_0"),
        candidate(6, kv="q8_0"),
        # candidate 1: solid q8_0 candidate, 3 successful runs
        measure(1, phase="load", load_s=41.2),
        measure(1, phase="run", run=1, order=1, decode_tps=28.9, ttft_ms=840.0,
                prefill_tps=410.0, vram_peak_mb=7412, throttle=False),
        measure(1, phase="run", run=2, order=3, decode_tps=30.1, ttft_ms=800.0,
                prefill_tps=400.0, vram_peak_mb=7400, throttle=False),
        measure(1, phase="run", run=3, order=5, decode_tps=29.0, ttft_ms=820.0,
                prefill_tps=405.0, vram_peak_mb=7405, throttle=False),
        # candidate 2: q4_0 KV, trade-off vs 1, one throttled run
        measure(2, phase="load", load_s=35.0),
        measure(2, phase="run", run=1, order=2, decode_tps=25.0, ttft_ms=700.0,
                prefill_tps=450.0, vram_peak_mb=6000, throttle=False),
        measure(2, phase="run", run=2, order=4, decode_tps=26.0, ttft_ms=710.0,
                prefill_tps=440.0, vram_peak_mb=6100, throttle=True),
        measure(2, phase="run", run=3, order=6, decode_tps=24.0, ttft_ms=705.0,
                prefill_tps=445.0, vram_peak_mb=6050, throttle=False),
        # candidate 3: no successful runs (warmup + errored run only)
        measure(3, phase="load", load_s=50.0),
        measure(3, phase="warmup", decode_tps=99.0, vram_peak_mb=1),
        measure(3, phase="run", run=1, error="server timeout", decode_tps=99.0, vram_peak_mb=1),
        # candidate 4: pruned infeasible (failed load)
        measure(4, phase="load", error="OOM"),
        # candidate 5: successful runs but decode_tps never sampled (null)
        measure(5, phase="load", load_s=38.0),
        measure(5, phase="run", run=1, decode_tps=None, ttft_ms=900.0, vram_peak_mb=6800),
        measure(5, phase="run", run=2, decode_tps=None, ttft_ms=910.0, vram_peak_mb=6810),
        # candidate 6: dominated by candidates 1 and 2 under decode
        measure(6, phase="load", load_s=45.0),
        measure(6, phase="run", run=1, decode_tps=20.0, ttft_ms=900.0,
                prefill_tps=350.0, vram_peak_mb=7500),
        measure(6, phase="run", run=2, decode_tps=22.0, ttft_ms=880.0,
                prefill_tps=360.0, vram_peak_mb=7490),
    ]


class ReportTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def write_jsonl(self, name, records):
        path = self.dir / name
        path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        return str(path)


# ---------------------------------------------------------------- load_results

class TestLoadResults(ReportTestCase):
    def test_parses_run_candidates_measures(self):
        records = [
            run_header(),
            candidate(1),
            candidate(2, kv="q4_0"),
            measure(1, phase="load", load_s=41.2),
            measure(1, phase="run", run=1, decode_tps=28.9, ttft_ms=840.0, vram_peak_mb=7412),
            measure(2, phase="run", run=1, decode_tps=25.0),
        ]
        data = load_results(self.write_jsonl("results.jsonl", records))
        self.assertEqual(data["run"]["kind"], "run")
        self.assertEqual(data["run"]["model"]["path"], "/models/test-model.gguf")
        self.assertEqual(data["run"]["engine"]["commit"], "abc1234")
        self.assertEqual(set(data["candidates"]), {1, 2})
        self.assertEqual(data["candidates"][1]["flags"][0], "-ngl")
        self.assertEqual(data["candidates"][2]["kv"], "q4_0")
        self.assertEqual(len(data["measures"]), 3)
        load_rec, run_rec = data["measures"][0], data["measures"][1]
        self.assertEqual(load_rec["phase"], "load")
        self.assertEqual(load_rec["load_s"], 41.2)
        self.assertEqual(run_rec["candidate_id"], 1)
        self.assertEqual(run_rec["phase"], "run")
        self.assertEqual(run_rec["decode_tps"], 28.9)
        self.assertIsNone(run_rec["error"])

    def test_blank_lines_skipped(self):
        path = self.dir / "blank.jsonl"
        path.write_text(json.dumps(run_header()) + "\n\n" + json.dumps(candidate(1)) + "\n\n",
                        encoding="utf-8")
        data = load_results(str(path))
        self.assertEqual(set(data["candidates"]), {1})
        self.assertEqual(data["measures"], [])

    def test_malformed_json_line_raises(self):
        path = self.dir / "bad.jsonl"
        path.write_text(json.dumps(run_header()) + "\n{not json\n", encoding="utf-8")
        with self.assertRaises(ReportError):
            load_results(str(path))

    def test_non_object_record_raises(self):
        path = self.write_jsonl("list.jsonl", [run_header(), [1, 2, 3]])
        with self.assertRaises(ReportError):
            load_results(path)

    def test_missing_run_header_raises(self):
        path = self.write_jsonl("norun.jsonl", [candidate(1)])
        with self.assertRaises(ReportError):
            load_results(path)

    def test_duplicate_run_header_raises(self):
        path = self.write_jsonl("duprun.jsonl", [run_header(), run_header()])
        with self.assertRaises(ReportError):
            load_results(path)

    def test_unknown_kind_raises(self):
        path = self.write_jsonl("unknown.jsonl", [run_header(), {"kind": "mystery"}])
        with self.assertRaises(ReportError):
            load_results(path)

    def test_candidate_without_id_raises(self):
        rec = candidate(1)
        del rec["id"]
        path = self.write_jsonl("noid.jsonl", [run_header(), rec])
        with self.assertRaises(ReportError):
            load_results(path)

    def test_duplicate_candidate_id_raises(self):
        path = self.write_jsonl("dup.jsonl", [run_header(), candidate(1), candidate(1)])
        with self.assertRaises(ReportError):
            load_results(path)

    def test_measure_missing_candidate_id_raises(self):
        rec = measure(1)
        del rec["candidate_id"]
        path = self.write_jsonl("nomcid.jsonl", [run_header(), rec])
        with self.assertRaises(ReportError):
            load_results(path)

    def test_nonexistent_file_raises(self):
        with self.assertRaises(ReportError):
            load_results(str(self.dir / "nope.jsonl"))


# ---------------------------------------------------------------- pareto_front

class TestParetoFront(unittest.TestCase):
    def test_objective_decode(self):
        candidates, measures = front_fixture()
        self.assertEqual(pareto_front(candidates, measures, "decode"), [1, 2, 3])

    def test_objective_balanced(self):
        candidates, measures = front_fixture()
        self.assertEqual(pareto_front(candidates, measures, "balanced"), [1, 2, 3, 4])

    def test_objective_prefill(self):
        candidates, measures = front_fixture()
        self.assertEqual(pareto_front(candidates, measures, "prefill"), [2, 3, 4])

    def test_objective_load(self):
        candidates, measures = front_fixture()
        self.assertEqual(pareto_front(candidates, measures, "load"), [1, 2, 3, 4])

    def test_unknown_objective_raises(self):
        with self.assertRaises(ReportError):
            pareto_front({}, [], "bogus")

    def test_ties_both_on_front(self):
        # Candidates 1 and 2 have identical metric vectors: neither dominates
        # the other (no strictly-better metric), so both stay on the front.
        # Candidate 3 is strictly worse on every metric -> dominated.
        candidates = {1: candidate(1), 2: candidate(2), 3: candidate(3)}
        measures = []
        for cid in (1, 2):
            measures.append(measure(cid, phase="load", load_s=40))
            measures.append(measure(cid, phase="run", decode_tps=30, ttft_ms=800,
                                    prefill_tps=400, vram_peak_mb=7000))
        measures.append(measure(3, phase="load", load_s=50))
        measures.append(measure(3, phase="run", decode_tps=20, ttft_ms=900,
                                prefill_tps=300, vram_peak_mb=7500))
        self.assertEqual(pareto_front(candidates, measures, "decode"), [1, 2])
        self.assertEqual(pareto_front(candidates, measures, "balanced"), [1, 2])
        self.assertEqual(pareto_front(candidates, measures, "prefill"), [1, 2])
        self.assertEqual(pareto_front(candidates, measures, "load"), [1, 2])

    def test_no_successful_runs_excluded(self):
        # Candidate 2 has only a load record, a warmup record, and an errored
        # run: warmup is discarded and errored runs do not count, so it has
        # no successful runs and cannot be on the front (its great-looking
        # numbers must not leak in).
        candidates = {1: candidate(1), 2: candidate(2)}
        measures = [
            measure(1, phase="load", load_s=40),
            measure(1, phase="run", decode_tps=30, vram_peak_mb=7000),
            measure(2, phase="load", load_s=30),
            measure(2, phase="warmup", decode_tps=99, vram_peak_mb=1),
            measure(2, phase="run", error="timeout", decode_tps=99, vram_peak_mb=1),
        ]
        self.assertEqual(pareto_front(candidates, measures, "decode"), [1])

    def test_infeasible_excluded_despite_great_numbers(self):
        candidates = {1: candidate(1), 2: candidate(2, fits=False, flags=[])}
        measures = [
            measure(1, phase="run", decode_tps=30, vram_peak_mb=7000),
            measure(2, phase="run", decode_tps=99, vram_peak_mb=1),
        ]
        self.assertEqual(pareto_front(candidates, measures, "decode"), [1])

    def test_null_samples_skipped_in_median(self):
        # C1 decode samples [10, null, 30] -> median over non-null = 20.
        # C1 (20 t/s, 5000 MB) then dominates C2 (15 t/s, 6000 MB).
        # If nulls were counted as 0, the median would be 10 and C2 would
        # survive on the front as a trade-off.
        candidates = {1: candidate(1), 2: candidate(2)}
        measures = [
            measure(1, phase="run", run=1, decode_tps=10, vram_peak_mb=5000),
            measure(1, phase="run", run=2, decode_tps=None, vram_peak_mb=5000),
            measure(1, phase="run", run=3, decode_tps=30, vram_peak_mb=5000),
            measure(2, phase="run", run=1, decode_tps=15, vram_peak_mb=6000),
        ]
        self.assertEqual(pareto_front(candidates, measures, "decode"), [1])

    def test_all_null_metric_excluded(self):
        # C2 has successful runs but decode_tps is null in all of them: the
        # objective metric cannot be evaluated, so C2 is ineligible (reason
        # "missing metrics" in the report), not on the front.
        candidates = {1: candidate(1), 2: candidate(2)}
        measures = [
            measure(1, phase="run", run=1, decode_tps=30, vram_peak_mb=7000),
            measure(2, phase="run", run=1, decode_tps=None, vram_peak_mb=6000),
            measure(2, phase="run", run=2, decode_tps=None, vram_peak_mb=6000),
        ]
        self.assertEqual(pareto_front(candidates, measures, "decode"), [1])

    def test_medians_over_multiple_runs(self):
        # C1 decode samples [10, 20, 30] -> median 20; C2 single run 25.
        # Under decode, C2 (25, 6000) vs C1 (20, 5000): trade-off -> both front.
        # If the max (30) were used instead of the median, C1 would dominate C2
        # only if vram allowed; here vram 5000 < 6000 and decode 30 > 25 would
        # make C1 dominate C2 -> front [1]. Median keeps both.
        candidates = {1: candidate(1), 2: candidate(2)}
        measures = [
            measure(1, phase="run", run=1, decode_tps=10, vram_peak_mb=5000),
            measure(1, phase="run", run=2, decode_tps=20, vram_peak_mb=5000),
            measure(1, phase="run", run=3, decode_tps=30, vram_peak_mb=5000),
            measure(2, phase="run", run=1, decode_tps=25, vram_peak_mb=6000),
        ]
        self.assertEqual(pareto_front(candidates, measures, "decode"), [1, 2])


# ---------------------------------------------------------------- fmt_command

class TestFmtCommand(unittest.TestCase):
    def test_base_and_candidate_flags(self):
        cand = candidate(1, flags=["-ngl", "99", "-ncmoe", "24",
                                   "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])
        cmd = fmt_command(cand, model_path="/models/m.gguf", engine_bin="/opt/llama-server",
                          port=8181, ctx=32764)
        self.assertTrue(cmd.startswith(
            "/opt/llama-server -m /models/m.gguf --port 8181 -c 32764"))
        self.assertIn("-ngl 99 -ncmoe 24", cmd)
        self.assertIn("--cache-type-k q8_0 --cache-type-v q8_0", cmd)
        self.assertNotIn("--cache-ram", cmd)

    def test_cache_ram_added_when_positive(self):
        cand = candidate(1, flags=["-ngl", "99"])
        cmd = fmt_command(cand, model_path="/m.gguf", engine_bin="llama-server",
                          port=8181, ctx=1024, cache_ram_mb=2048)
        self.assertIn("--cache-ram 2048", cmd)
        self.assertGreater(cmd.index("--cache-ram"), cmd.index("-ngl"))

    def test_cache_ram_zero_or_none_omitted(self):
        for cache_ram_mb in (0, None):
            cmd = fmt_command(candidate(1, flags=[]), model_path="/m.gguf",
                              engine_bin="llama-server", port=8181, ctx=1024,
                              cache_ram_mb=cache_ram_mb)
            self.assertNotIn("--cache-ram", cmd)

    def test_shell_quoting(self):
        cand = candidate(1, flags=["-ot", "blk.*.ffn_gate_exps.weight=CPU"])
        cmd = fmt_command(cand, model_path="/models/my model.gguf", engine_bin="llama-server",
                          port=8181, ctx=1024)
        self.assertIn("'/models/my model.gguf'", cmd)
        self.assertIn("'blk.*.ffn_gate_exps.weight=CPU'", cmd)


# ---------------------------------------------------------------- write_report

class TestWriteReport(ReportTestCase):
    def setUp(self):
        super().setUp()
        self.results_path = self.write_jsonl("results.jsonl", report_fixture_records())
        self.out_md = str(self.dir / "report.md")

    def read_report(self):
        return Path(self.out_md).read_text(encoding="utf-8")

    def test_decode_report_sections_and_content(self):
        front = write_report(self.results_path, self.out_md, "decode")
        self.assertEqual(front, [1, 2])
        text = self.read_report()

        # run metadata header: model identity incl. shards, engine, machine,
        # objective (labelled as a guess), ctx, vram cap, cache_ram
        self.assertIn("## Run metadata", text)
        self.assertIn("/models/test-model.gguf", text)
        self.assertIn("qwen3moe", text)
        self.assertIn("00001-of-00002", text)
        self.assertIn("ccc333", text)
        self.assertIn("/opt/llama.cpp/build/bin/llama-server", text)
        self.assertIn("abc1234", text)
        self.assertIn("RTX 3070 Ti Laptop", text)
        self.assertIn("32764", text)
        self.assertIn("7750", text)
        objective_line = next(l for l in text.splitlines() if l.startswith("- Objective:"))
        self.assertIn("decode", objective_line)
        self.assertIn("guess", objective_line)

        # Pareto front table with medians
        self.assertIn("## Pareto front", text)
        self.assertIn("| 1 |", text)
        self.assertIn("| 2 |", text)
        self.assertIn("| 29 | 820 | 405 | 7405 | 41.2 | no |", text)
        self.assertIn("| 25 | 705 | 445 | 6050 | 35 | yes |", text)

        # dominated / excluded candidates with reasons
        self.assertIn("## Dominated / excluded", text)
        self.assertIn("no successful runs", text)
        self.assertIn("pruned infeasible", text)
        self.assertIn("dominated by id 1, 2", text)
        self.assertIn("missing metrics (null): decode_tps", text)

        # KV=q4_0 quality-caveat label
        self.assertIn("q4_0", text)
        self.assertIn("quality caveat", text)

        # recommended pasteable command (candidate 1: highest decode t/s)
        self.assertIn("## Recommended command", text)
        self.assertIn("```bash", text)
        self.assertIn("/opt/llama.cpp/build/bin/llama-server -m /models/test-model.gguf "
                      "--port 8181 -c 32764 -ngl 99 -ncmoe 24 -ub 2048 "
                      "--cache-type-k q8_0 --cache-type-v q8_0", text)

    def test_balanced_objective_not_labelled_guess(self):
        front = write_report(self.results_path, self.out_md, "balanced")
        self.assertEqual(front, [1, 2])
        text = self.read_report()
        self.assertNotIn("guess", text)
        objective_line = next(l for l in text.splitlines() if l.startswith("- Objective:"))
        self.assertIn("balanced", objective_line)

    def test_unknown_objective_raises(self):
        with self.assertRaises(ReportError):
            write_report(self.results_path, self.out_md, "bogus")

    def test_empty_front(self):
        path = self.write_jsonl("empty.jsonl", [run_header(), candidate(1, fits=False, flags=[])])
        front = write_report(path, self.out_md, "decode")
        self.assertEqual(front, [])
        text = self.read_report()
        self.assertIn("No Pareto front", text)
        self.assertIn("pruned infeasible", text)


if __name__ == "__main__":
    unittest.main()
