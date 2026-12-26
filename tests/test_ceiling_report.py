"""Report ceiling features: vs-ceiling column + verdict section (v1)."""

import json
import os
import tempfile
import unittest

from moe_pick.report import write_report, write_report_and_recommend


def _write_results(path, candidates, measures, header_extra=None):
    header = {"kind": "run", "ts": "2026-01-01T00:00:00+0000",
              "model": {"path": "/m.gguf", "architecture": "qwen3moe",
                        "identity": {"combined_sha256": "abc"}},
              "engine": {"bin": "/usr/sbin/llama-server", "commit": None,
                         "version": "version: 10015 (5d3321c)"},
              "machine": {"loadavg": [0.1, 0.2, 0.3]},
              "objective": "decode", "ctx": 4096, "vram_cap_mb": 7750,
              "nkvo": False, "port": 8181, "runs": 3, "cooldown_s": 10}
    if header_extra:
        header.update(header_extra)
    with open(path, "w") as f:
        f.write(json.dumps(header) + "\n")
        for c in candidates:
            rec = dict(c)
            rec["kind"] = "candidate"
            f.write(json.dumps(rec) + "\n")
        for m in measures:
            f.write(json.dumps(m) + "\n")


def _cand(cid, ceiling=None, decode_runs=(27, 27, 27), vram=5000):
    c = {"id": cid, "ncmoe": 34, "ub": 2048, "kv": "q8_0", "fits": True,
         "flags": ["-ngl", "99", "-ncmoe", "34", "-ub", "2048"]}
    if ceiling is not None:
        c.update({"ceiling_tps": ceiling, "ceiling_basis": "additive-bandwidth",
                  "ceiling_binding": "ram", "active_ram_bytes": 500_000_000})
    measures = [{"kind": "measure", "candidate_id": cid, "order": 0,
                 "phase": "load", "run": 0, "load_s": 10.0, "error": None}]
    for i, d in enumerate(decode_runs, 1):
        measures.append({"kind": "measure", "candidate_id": cid, "order": 0,
                         "phase": "run", "run": i, "decode_tps": d,
                         "ttft_ms": 400.0, "prefill_tps": 80.0,
                         "vram_peak_mb": vram, "clock_avg_mhz": 1000.0,
                         "throttle": False, "error": None})
    return c, measures


class TestCeilingReport(unittest.TestCase):
    def _report(self, candidates, measures):
        with tempfile.TemporaryDirectory() as d:
            rp = os.path.join(d, "results.jsonl")
            op = os.path.join(d, "report.md")
            _write_results(rp, candidates, measures)
            front = write_report(rp, op, "decode")
            with open(op) as f:
                return front, f.read()

    def test_vs_ceiling_column_and_wall_verdict(self):
        c, m = _cand(1, ceiling=30.0)          # 27/30 = 90% → at the wall
        front, text = self._report([c], m)
        self.assertEqual(front, [1])
        self.assertIn("vs ceiling", text)
        self.assertIn("90% (ram)", text)
        self.assertIn("## Ceiling verdict", text)
        self.assertIn("90% of its additive ram+vram bandwidth ceiling", text)
        self.assertIn("bandwidth-bound", text)
        self.assertIn("Stop tuning flags", text)

    def test_headroom_verdict(self):
        c, m = _cand(1, ceiling=100.0, decode_runs=(20, 20, 20))  # 20%
        _, text = self._report([c], m)
        self.assertIn("20% (ram)", text)
        self.assertIn("headroom remains", text)

    def test_above_ceiling_verdict(self):
        c, m = _cand(1, ceiling=30.0, decode_runs=(33, 33, 33))   # 110%
        _, text = self._report([c], m)
        self.assertIn("110% (ram)", text)
        self.assertIn("above the bound", text)
        self.assertIn("bandwidth estimate is too low", text)

    def test_no_ceiling_data(self):
        c, m = _cand(1, ceiling=None)
        _, text = self._report([c], m)
        self.assertIn("| — |", text)                    # vs-ceiling cell empty
        self.assertIn("No ceiling data", text)



    def test_pruned_before_any_run_exclusion_reason_and_footnote(self):
        c1, m1 = _cand(1, ceiling=40.0, decode_runs=(30, 30))
        c2 = {"id": 2, "ncmoe": 39, "ub": 2048, "kv": "q8_0", "fits": True,
              "flags": ["-ngl", "99", "-ncmoe", "39", "-ub", "2048"],
              "ceiling_tps": 20.0, "ceiling_basis": "additive-bandwidth",
              "ceiling_binding": "ram", "active_ram_bytes": 900_000_000}
        m2 = [{"kind": "measure", "candidate_id": 2, "order": 5, "phase": "pruned",
               "run": None, "ceiling_tps": 20.0, "best_measured_tps": 30.0,
               "prune_margin": 0.15, "error": None,
               "note": "ceiling 20.0 t/s < best measured 30.0 t/s x (1 - 0.15)"}]
        front, text = self._report([c1, c2], m1 + m2)
        self.assertEqual(front, [1])
        self.assertIn("pruned by ceiling before any successful run", text)
        self.assertIn("Candidates pruned by ceiling", text)
        self.assertIn("ceiling 20.0 t/s < best measured 30.0 t/s", text)

    def test_pruned_after_successful_runs_still_evaluated(self):
        """A candidate pruned in a later round keeps its earlier medians and is
        dominated/excluded on the numbers, not on the prune itself."""
        c1, m1 = _cand(1, ceiling=40.0, decode_runs=(30, 30))
        c2, m2 = _cand(2, ceiling=20.0, decode_runs=(25,))
        m2.append({"kind": "measure", "candidate_id": 2, "order": 6, "phase": "pruned",
                   "run": None, "ceiling_tps": 20.0, "best_measured_tps": 30.0,
                   "prune_margin": 0.15, "error": None,
                   "note": "ceiling 20.0 t/s < best measured 30.0 t/s x (1 - 0.15)"})
        front, text = self._report([c1, c2], m1 + m2)
        self.assertEqual(front, [1])
        self.assertIn("dominated by id 1", text)
        self.assertNotIn("pruned by ceiling before any successful run", text)
        self.assertIn("Candidates pruned by ceiling", text)

    def test_no_pruned_records_no_footnote(self):
        c1, m1 = _cand(1, ceiling=40.0)
        _, text = self._report([c1], m1)
        self.assertNotIn("Candidates pruned by ceiling", text)


    def _spec_cand(self, cid, ncmoe, decode_runs, accept=None):
        c, m = _cand(cid, decode_runs=decode_runs)
        c["ncmoe"] = ncmoe
        c["spec"] = "mtp3cpu" if accept is not None else "off"
        c["flags"] = ["-ngl", "99", "-ncmoe", str(ncmoe)] + (
            ["--spec-type", "draft-mtp"] if accept is not None else [])
        if accept is not None:
            for rec in m:
                if rec.get("phase") == "run":
                    rec["draft_n"] = 200
                    rec["draft_n_accepted"] = int(200 * accept)
                    rec["accept_rate"] = accept
        return c, m

    def test_accept_rate_label_and_speedup_footnote(self):
        c_off, m_off = self._spec_cand(1, 32, (36.0, 36.0), accept=None)
        c_spec, m_spec = self._spec_cand(2, 32, (48.0, 48.0), accept=0.85)
        front, text = self._report([c_off, c_spec], m_off + m_spec)
        self.assertIn("draft acc 85% (measured)", text)
        self.assertIn("Measured spec speedups", text)
        self.assertIn("candidate 2 (mtp3cpu) vs 1 (off, same k/ub/kv): +33%",
                      text)

    def test_no_speedup_footnote_without_off_pair(self):
        c_spec, m_spec = self._spec_cand(2, 32, (48.0,), accept=0.85)
        _, text = self._report([c_spec], m_spec)
        self.assertNotIn("Measured spec speedups", text)
        self.assertIn("draft acc 85%", text)

    def test_no_accept_label_for_off_candidates(self):
        c_off, m_off = self._spec_cand(1, 32, (36.0,), accept=None)
        _, text = self._report([c_off], m_off)
        self.assertNotIn("draft acc", text)


    def test_not_benchmarked_reason_for_unvisited_candidates(self):
        """Feasible but never visited (--limit) != visited-but-failed."""
        c1, m1 = _cand(1, decode_runs=(30,))
        c2, m2 = _cand(2, decode_runs=(25,))
        m2 = [dict(m, error="boom", decode_tps=None) if m.get("phase") == "run"
              else m for m in m2]  # visited but every run errored
        c3, _ = _cand(3, decode_runs=(20,))
        m3 = []  # never visited (skipped by --limit)
        front, text = self._report([c1, c2, c3], m1 + m2 + m3,
                                   )
        self.assertIn("not benchmarked", text)
        self.assertIn("no successful runs", text)

    def test_not_benchmarked_reason_includes_limit(self):
        c1, m1 = _cand(1, decode_runs=(30,))
        c2, _ = _cand(2, decode_runs=(25,))
        with tempfile.TemporaryDirectory() as d:
            rp = os.path.join(d, "results.jsonl")
            op = os.path.join(d, "report.md")
            _write_results(rp, [c1, c2], m1, header_extra={"limit": 1})
            write_report(rp, op, "decode")
            with open(op) as f:
                self.assertIn("not benchmarked (--limit 1)", f.read())

    def test_write_report_and_recommend_returns_command(self):
        c1, m1 = _cand(1, decode_runs=(30,))
        with tempfile.TemporaryDirectory() as d:
            rp = os.path.join(d, "results.jsonl")
            op = os.path.join(d, "report.md")
            _write_results(rp, [c1], m1)
            front, cmd = write_report_and_recommend(rp, op, "decode")
            self.assertEqual(front, [1])
            self.assertIsNotNone(cmd)
            self.assertIn("llama-server", cmd)
            self.assertIn("-ncmoe", cmd)
            # wrapper still returns just the front
            self.assertEqual(write_report(rp, op, "decode"), [1])

    def test_recommend_none_when_front_empty(self):
        c1, m1 = _cand(1, decode_runs=())
        m1 = [m for m in m1 if m.get("phase") == "load"]  # no successful runs
        with tempfile.TemporaryDirectory() as d:
            rp = os.path.join(d, "results.jsonl")
            op = os.path.join(d, "report.md")
            _write_results(rp, [c1], m1)
            front, cmd = write_report_and_recommend(rp, op, "decode")
            self.assertEqual(front, [])
            self.assertIsNone(cmd)

if __name__ == "__main__":
    unittest.main()
