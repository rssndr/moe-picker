"""Tests for moe_pick.report (Task D, SPEC.md r3). Run from repo root:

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
        "nkvo": False,
        "port": 8282,  # distinctive: proves write_report reads port from the header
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

    (decode_tps, ttft_ms, prefill_tps, vram_peak_mb, load_s); each candidate
    also gets a phase="prefill" probe record carrying the same prefill_tps
    (r3: the prefill objective sources prefill_tps from the probe).
      C1 (30, 800, 400, 7000, 40)
      C2 (28, 700, 450, 5900, 35)
      C3 (20, 900, 300, 5000, 50)
      C4 (25, 650, 380, 6000, 30)
      C5 (25, 750, 400, 6600, 40)  # dominated by C2 on every objective

    Hand-computed fronts:
      decode   (max decode, min vram):      [1, 2, 3]   (C4 dominated by C2, C5 by C2/C4)
      balanced (max decode, min ttft, min vram): [1, 2, 3, 4]  (C5 dominated by C2)
      prefill  (max prefill from probe, min ttft, min vram): [2, 3, 4]
                                                   (C1 dominated by C2, C5 by C2)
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
        measures.append(measure(cid, phase="prefill", run=None, prefill_tps=pre))
    return candidates, measures


def report_fixture_records(**header_overrides):
    """results.jsonl records for write_report tests (r3 run header with
    nkvo/port; phase="prefill" probe records).

    Run-record medians:
      C1 (q8_0): decode 29,  ttft 820, prefill(run) 405, vram 7405, load 41.2
      C2 (q4_0): decode 25,  ttft 705, prefill(run) 445, vram 6050, load 35
      C6:        decode 21,  ttft 890, prefill(run) 355, vram 7495, load 45
    Probe records (phase="prefill"): C1 -> median 380 (decoy vs run median
    405), C6 -> 340; C2/C3/C4/C5 have NO probe records.

    Under objective "decode": front = [1, 2] (C6 dominated by id 1, 2);
    recommended = candidate 1. Under objective "prefill": C2 and C5 are
    ineligible ("no prefill probe"), C6 is dominated by id 1 -> front = [1].
    """
    return [
        run_header(**header_overrides),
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
        # candidate 1: long-prompt prefill probes (median 380, not the run median 405)
        measure(1, phase="prefill", run=None, prefill_tps=370.0),
        measure(1, phase="prefill", run=None, prefill_tps=390.0),
        # candidate 2: q4_0 KV, trade-off vs 1, one throttled run, NO probe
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
        # candidate 5: successful runs but decode_tps never sampled (null), no probe
        measure(5, phase="load", load_s=38.0),
        measure(5, phase="run", run=1, decode_tps=None, ttft_ms=900.0, vram_peak_mb=6800),
        measure(5, phase="run", run=2, decode_tps=None, ttft_ms=910.0, vram_peak_mb=6810),
        # candidate 6: dominated by candidates 1 and 2 under decode; has a probe
        measure(6, phase="load", load_s=45.0),
        measure(6, phase="run", run=1, decode_tps=20.0, ttft_ms=900.0,
                prefill_tps=350.0, vram_peak_mb=7500),
        measure(6, phase="run", run=2, decode_tps=22.0, ttft_ms=880.0,
                prefill_tps=360.0, vram_peak_mb=7490),
        measure(6, phase="prefill", run=None, prefill_tps=340.0),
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
            measure(1, phase="prefill", run=None, prefill_tps=380.0),
            measure(2, phase="run", run=1, decode_tps=25.0),
        ]
        data = load_results(self.write_jsonl("results.jsonl", records))
        self.assertEqual(data["run"]["kind"], "run")
        self.assertEqual(data["run"]["model"]["path"], "/models/test-model.gguf")
        self.assertEqual(data["run"]["engine"]["commit"], "abc1234")
        self.assertEqual(data["run"]["port"], 8282)
        self.assertIs(data["run"]["nkvo"], False)
        self.assertEqual(set(data["candidates"]), {1, 2})
        self.assertEqual(data["candidates"][1]["flags"][0], "-ngl")
        self.assertEqual(data["candidates"][2]["kv"], "q4_0")
        self.assertEqual(len(data["measures"]), 4)
        load_rec, run_rec, probe_rec = data["measures"][0], data["measures"][1], data["measures"][2]
        self.assertEqual(load_rec["phase"], "load")
        self.assertEqual(load_rec["load_s"], 41.2)
        self.assertEqual(run_rec["candidate_id"], 1)
        self.assertEqual(run_rec["phase"], "run")
        self.assertEqual(run_rec["decode_tps"], 28.9)
        self.assertIsNone(run_rec["error"])
        self.assertEqual(probe_rec["phase"], "prefill")
        self.assertEqual(probe_rec["prefill_tps"], 380.0)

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
            measures.append(measure(cid, phase="prefill", run=None, prefill_tps=400))
        measures.append(measure(3, phase="load", load_s=50))
        measures.append(measure(3, phase="run", decode_tps=20, ttft_ms=900,
                                prefill_tps=300, vram_peak_mb=7500))
        measures.append(measure(3, phase="prefill", run=None, prefill_tps=300))
        for objective in ("decode", "balanced", "prefill", "load"):
            self.assertEqual(pareto_front(candidates, measures, objective), [1, 2],
                             msg=f"objective={objective}")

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
        # If the max (30) were used instead of the median, C1 (30, 5000) would
        # dominate C2 (25, 6000) -> front [1]. Median keeps both.
        candidates = {1: candidate(1), 2: candidate(2)}
        measures = [
            measure(1, phase="run", run=1, decode_tps=10, vram_peak_mb=5000),
            measure(1, phase="run", run=2, decode_tps=20, vram_peak_mb=5000),
            measure(1, phase="run", run=3, decode_tps=30, vram_peak_mb=5000),
            measure(2, phase="run", run=1, decode_tps=25, vram_peak_mb=6000),
        ]
        self.assertEqual(pareto_front(candidates, measures, "decode"), [1, 2])

    def test_prefill_objective_requires_probe(self):
        # Without any phase="prefill" records, no candidate is eligible for
        # the prefill objective; other objectives are unaffected.
        candidates, measures = front_fixture()
        no_probe = [m for m in measures if m["phase"] != "prefill"]
        self.assertEqual(pareto_front(candidates, no_probe, "prefill"), [])
        self.assertEqual(pareto_front(candidates, no_probe, "decode"), [1, 2, 3])
        self.assertEqual(pareto_front(candidates, no_probe, "balanced"), [1, 2, 3, 4])
        self.assertEqual(pareto_front(candidates, no_probe, "load"), [1, 2, 3, 4])

    def test_prefill_metric_from_probe_not_run_record(self):
        # C1's run-record prefill_tps is a decoy (999); its probe median is
        # 400. Under the prefill objective C2 (probe 450, ttft 700, vram 5900)
        # dominates C1 (probe 400, ttft 800, vram 7000) -> front [2].
        # If the run-record prefill_tps were used instead, C1 (999, ...) would
        # trade off with C2 and the front would be [1, 2].
        candidates = {1: candidate(1), 2: candidate(2)}
        measures = [
            measure(1, phase="run", decode_tps=30, ttft_ms=800, prefill_tps=999,
                    vram_peak_mb=7000),
            measure(1, phase="prefill", run=None, prefill_tps=300),
            measure(1, phase="prefill", run=None, prefill_tps=500),
            measure(2, phase="run", decode_tps=28, ttft_ms=700, prefill_tps=450,
                    vram_peak_mb=5900),
            measure(2, phase="prefill", run=None, prefill_tps=450),
        ]
        self.assertEqual(pareto_front(candidates, measures, "prefill"), [2])

    def test_no_probe_candidate_excluded_under_prefill_only(self):
        # C2 has successful runs but no probe record: eligible under decode,
        # ineligible under prefill.
        candidates = {1: candidate(1), 2: candidate(2)}
        measures = [
            measure(1, phase="run", decode_tps=30, ttft_ms=800, prefill_tps=400,
                    vram_peak_mb=7000),
            measure(1, phase="prefill", run=None, prefill_tps=400),
            measure(2, phase="run", decode_tps=25, ttft_ms=700, prefill_tps=450,
                    vram_peak_mb=6000),
        ]
        self.assertEqual(pareto_front(candidates, measures, "decode"), [1, 2])
        self.assertEqual(pareto_front(candidates, measures, "prefill"), [1])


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
        self.assertNotIn("--cache-ram", cmd)  # prompt cache, not a KV lever
        self.assertNotIn("-nkvo", cmd)

    def test_nkvo_emitted_when_true(self):
        cand = candidate(1, flags=["-ngl", "99"])
        cmd = fmt_command(cand, model_path="/m.gguf", engine_bin="llama-server",
                          port=8181, ctx=1024, nkvo=True)
        self.assertTrue(cmd.endswith("-nkvo"))
        self.assertNotIn("--cache-ram", cmd)

    def test_nkvo_default_off(self):
        cand = candidate(1, flags=["-ngl", "99"])
        for kwargs in ({}, {"nkvo": False}):
            cmd = fmt_command(cand, model_path="/m.gguf", engine_bin="llama-server",
                              port=8181, ctx=1024, **kwargs)
            self.assertNotIn("-nkvo", cmd)
            self.assertNotIn("--cache-ram", cmd)

    def test_np_emitted_when_not_one(self):
        cand = candidate(1, flags=["-ngl", "99"])
        cmd = fmt_command(cand, model_path="/m.gguf", engine_bin="llama-server",
                          port=8181, ctx=4096, np=2)
        self.assertIn("-c 4096 -np 2", cmd)
        # default np=1 stays omitted (engine default)
        cmd1 = fmt_command(cand, model_path="/m.gguf", engine_bin="llama-server",
                           port=8181, ctx=4096)
        self.assertNotIn("-np", cmd1)

    def test_batch_size_emitted_when_given(self):
        cand = candidate(1, flags=["-ngl", "99", "-ub", "2048"])
        cmd = fmt_command(cand, model_path="/m.gguf", engine_bin="llama-server",
                          port=8181, ctx=4096, batch_size=4096)
        self.assertIn("-b 4096", cmd)
        cmd_none = fmt_command(cand, model_path="/m.gguf",
                               engine_bin="llama-server", port=8181, ctx=4096)
        self.assertNotIn(" -b ", cmd_none)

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

    def command_line(self, text):
        return next(l for l in text.splitlines() if l.startswith("/opt/llama.cpp"))

    def test_decode_report_sections_and_content(self):
        front = write_report(self.results_path, self.out_md, "decode")
        self.assertEqual(front, [1, 2])
        text = self.read_report()

        # run metadata header: model identity incl. shards, engine, machine,
        # objective (labelled as a guess), ctx, vram cap, nkvo, port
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
        self.assertIn("KV offload (-nkvo): false", text)
        self.assertIn("- Port: 8282", text)
        self.assertNotIn("--cache-ram", text)
        objective_line = next(l for l in text.splitlines() if l.startswith("- Objective:"))
        self.assertIn("decode", objective_line)
        self.assertIn("guess", objective_line)

        # Pareto front table with medians; prefill column labelled by source
        # (C1 probe median 380, C2 fallback run median 445)
        self.assertIn("## Pareto front", text)
        self.assertIn("| 1 |", text)
        self.assertIn("| 2 |", text)
        self.assertIn("| 29 | — | 820 | 380 (probe) | 7405 | 41.2 | no |", text)
        self.assertIn("| 25 | — | 705 | 445 (run median) | 6050 | 35 | yes |", text)

        # dominated / excluded candidates with reasons
        self.assertIn("## Dominated / excluded", text)
        self.assertIn("no successful runs", text)
        self.assertIn("pruned infeasible", text)
        self.assertIn("dominated by id 1, 2", text)
        self.assertIn("missing metrics (null): decode_tps", text)

        # KV=q4_0 quality-caveat label
        self.assertIn("q4_0", text)
        self.assertIn("quality caveat", text)

        # recommended pasteable command: port read from the run header (8282),
        # nkvo false -> no -nkvo flag, candidate 1's flags (highest decode t/s)
        self.assertIn("## Recommended command", text)
        self.assertIn("```bash", text)
        self.assertIn("/opt/llama.cpp/build/bin/llama-server -m /models/test-model.gguf "
                      "--port 8282 -c 32764 -ngl 99 -ncmoe 24 -ub 2048 "
                      "--cache-type-k q8_0 --cache-type-v q8_0", text)
        self.assertFalse(self.command_line(text).endswith("-nkvo"))

    def test_prefill_objective_report(self):
        # C2 and C5 have no probe records -> ineligible under prefill with
        # reason "no prefill probe"; C6 dominated by id 1; front = [1].
        front = write_report(self.results_path, self.out_md, "prefill")
        self.assertEqual(front, [1])
        text = self.read_report()
        self.assertIn("no prefill probe", text)
        row2 = next(l for l in text.splitlines() if l.startswith("| 2 |"))
        self.assertIn("no prefill probe", row2)
        row6 = next(l for l in text.splitlines() if l.startswith("| 6 |"))
        self.assertIn("dominated by id 1", row6)
        # prefill column shows the probe value for the front candidate
        self.assertIn("| 29 | — | 820 | 380 (probe) | 7405 | 41.2 | no |", text)
        self.assertIn("- Port: 8282", text)

    def test_balanced_objective_not_labelled_guess(self):
        front = write_report(self.results_path, self.out_md, "balanced")
        self.assertEqual(front, [1, 2])
        text = self.read_report()
        self.assertNotIn("guess", text)
        objective_line = next(l for l in text.splitlines() if l.startswith("- Objective:"))
        self.assertIn("balanced", objective_line)

    def test_port_read_from_header(self):
        write_report(self.results_path, self.out_md, "decode")
        self.assertIn("--port 8282", self.command_line(self.read_report()))

    def test_port_defaults_to_8181_when_absent(self):
        records = report_fixture_records()
        records[0].pop("port")  # records[0] is the run header
        path = self.write_jsonl("noport.jsonl", records)
        write_report(path, self.out_md, "decode")
        self.assertIn("--port 8181", self.command_line(self.read_report()))

    def test_nkvo_true_from_header(self):
        path = self.write_jsonl("nkvo.jsonl", report_fixture_records(nkvo=True))
        write_report(path, self.out_md, "decode")
        text = self.read_report()
        self.assertIn("KV offload (-nkvo): true", text)
        self.assertTrue(self.command_line(text).endswith("-nkvo"))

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
