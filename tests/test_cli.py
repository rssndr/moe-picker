"""CLI orchestration tests: fit-only end-to-end with a synthetic model.

Bench-loop behavior is covered by tests.test_bench (mocked server); here we
verify cli wiring: arg parsing, run header + candidate records, report
invocation, and error paths. load_model / engine commit / machine snapshot
are mocked; placement and report run for real.
"""

import io
import json
import os
import tempfile
import unittest
from unittest import mock

from moe_pick import cli
from moe_pick.placement import kv_bytes


def _synthetic_model(next_predict_count: int = 0) -> dict:
    """A small qwen3moe-like model dict per SPEC.md Interface 1.

    head_count=32, head_count_kv=8, head_dim=128, embd=4096; attn_k/v
    weights are [in=4096, out=1024] so out/head_count_kv = 128 = head_dim
    (satisfies the placement head_dim cross-check). GGUF dims convention:
    ne[0] = in features (fastest-varying).
    """
    tensors = [{"name": "output.weight", "layer": None, "group": "embd",
                "ggml_type": "q4_0", "ggml_type_id": 2, "dims": [4096, 32000],
                "nelements": 4096 * 32000, "n_bytes": 4096 * 32000 // 32 * 18,
                "shard": 0}]
    for layer in range(4):
        tensors += [
            {"name": f"blk.{layer}.attn_q.weight", "layer": layer, "group": "attn",
             "ggml_type": "q4_0", "ggml_type_id": 2, "dims": [4096, 4096],
             "nelements": 4096 * 4096, "n_bytes": 4096 * 4096 // 32 * 18, "shard": 0},
            {"name": f"blk.{layer}.attn_k.weight", "layer": layer, "group": "attn",
             "ggml_type": "q4_0", "ggml_type_id": 2, "dims": [4096, 1024],
             "nelements": 4096 * 1024, "n_bytes": 4096 * 1024 // 32 * 18, "shard": 0},
            {"name": f"blk.{layer}.attn_v.weight", "layer": layer, "group": "attn",
             "ggml_type": "q4_0", "ggml_type_id": 2, "dims": [4096, 1024],
             "nelements": 4096 * 1024, "n_bytes": 4096 * 1024 // 32 * 18, "shard": 0},
            {"name": f"blk.{layer}.ffn_gate_exps.weight", "layer": layer, "group": "expert",
             "ggml_type": "q4_0", "ggml_type_id": 2, "dims": [4096, 512, 8],
             "nelements": 4096 * 512 * 8, "n_bytes": 4096 * 512 * 8 // 32 * 18, "shard": 0},
        ]
    return {
        "path": "/fake/model.gguf", "shards": ["/fake/model.gguf"],
        "identity": {"algo": "sha256", "shard_sha256": ["0" * 64],
                     "combined_sha256": "1" * 64},
        "size_bytes": 10**9, "architecture": "qwen3moe", "metadata": {},
        "block_count": 4, "expert_count": 8, "expert_used_count": 2,
        "expert_feed_forward_length": 512,
        "expert_shared_feed_forward_length": 0, "expert_latent_length": None,
        "context_length": 32768, "embedding_length": 4096,
        "head_count": 32, "head_count_kv": 8, "head_dim": 128,
        "next_predict_count": next_predict_count, "tensors": tensors,
    }


class TestCliFitOnly(unittest.TestCase):
    def setUp(self):
        # r18: the pre-flight VRAM check loads a real server and sleeps;
        # mock it out for all cli tests (dedicated preflight tests patch
        # it explicitly)
        patcher = mock.patch.object(
            cli, "_preflight_vram",
            return_value={"candidate_id": 1, "load_ok": True,
                          "measured_vram_mb": 100, "baseline_vram_mb": 19,
                          "overhead_mb": 0, "error": None})
        patcher.start()
        self.addCleanup(patcher.stop)
        # r20: don't shell out to the fake engine bin for --help probes
        patcher = mock.patch.object(
            cli, "_engine_supports_draft_cache_type", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, extra_args, model=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "8192",
                "--ctx", "4096", "--ub", "1024 2048", "--kv", "q8_0",
                "--out-dir", tmp.name, "--fit-only"] + extra_args
        with mock.patch.object(cli, "load_model",
                               return_value=model or _synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None):
            rc = cli.main(argv)
        return rc, tmp.name

    def test_fit_only_end_to_end(self):
        rc, out_dir = self._run([])
        self.assertEqual(rc, 0)
        results = os.path.join(out_dir, "results.jsonl")
        with open(results) as f:
            records = [json.loads(line) for line in f if line.strip()]
        kinds = [r["kind"] for r in records]
        self.assertEqual(kinds[0], "run")
        self.assertEqual(kinds.count("candidate"), 5 * 2 * 1)  # k in 0..4 x 2 ub x 1 kv
        header = records[0]
        self.assertEqual(header["engine"]["commit"], "abc123")
        self.assertEqual(header["engine"]["version"], "v-test")
        self.assertEqual(header["nkvo"], False)
        self.assertEqual(header["port"], 8181)
        report = os.path.join(out_dir, "report.md")
        self.assertTrue(os.path.isfile(report))
        with open(report) as f:
            text = f.read()
        self.assertIn("Pareto front", text)
        self.assertIn("guess", text)  # default objective labelled

    def test_nkvo_recorded_in_header(self):
        rc, out_dir = self._run(["--nkvo"])
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["nkvo"], True)

    def test_sampling_recorded_in_header(self):
        # r20 (review point 6): the sampling protocol is recorded so runs
        # stay comparable; default is realistic sampling
        rc, out_dir = self._run([])
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["bench"]["sampling"],
                         {"temperature": 1.0, "top_p": 0.95, "top_k": 20,
                          "seed": 42})
        rc, out_dir = self._run(["--temperature", "0", "--top-p", "1.0",
                                 "--top-k", "0", "--seed", "7"])
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["bench"]["sampling"],
                         {"temperature": 0, "top_p": 1.0, "top_k": 0,
                          "seed": 7})

    def test_draft_cache_type_flags_recorded_and_emitted(self):
        # r20 (review point 4): engines with -ctkd/-ctvd get the draft KV
        # type set explicitly (sized at the candidate's KV type); the
        # header records the capability
        with mock.patch.object(cli, "_engine_supports_draft_cache_type",
                               return_value=True), \
             mock.patch.object(cli, "_engine_supports_spec",
                               return_value=True):
            rc, out_dir = self._run([], model=_synthetic_model(next_predict_count=1))
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            records = [json.loads(l) for l in f if l.strip()]
        self.assertEqual(records[0]["engine"]["draft_cache_type_flags"], True)
        spec = [r for r in records if r.get("kind") == "candidate"
                and r.get("spec") == "mtp3cpu" and r.get("fits")]
        self.assertTrue(spec)
        for c in spec:
            self.assertIn("-ctkd", c["flags"])
            i = c["flags"].index("-ctkd")
            self.assertEqual(c["flags"][i + 1], c["kv"])
            self.assertEqual(c["draft_kv_type"], c["kv"])
            # draft cache sized at the candidate's KV type, not f16
            self.assertEqual(c["draft_kv_bytes"],
                             kv_bytes(_synthetic_model(next_predict_count=1),
                                      4096, c["kv"], n_layers=1))

    def test_bench_path_flags_and_header(self):
        """Benchmark path: --n-predict/--extra-flags reach Server/run_candidate,
        and margin/bench config is recorded in the run header."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "100000",
                "--ctx", "4096", "--ub", "1024", "--kv", "q8_0",
                "--out-dir", tmp.name, "--limit", "1", "--rounds", "1",
                "--runs", "1", "--cooldown", "0", "--n-predict", "256",
                "--extra-flags", "-fa on -b 4096", "--margin-mb", "256",
                "--no-calibrate-bandwidth"]
        record = {"kind": "measure", "candidate_id": 1, "order": None,
                  "phase": "run", "run": 1, "ttft_ms": 1.0, "decode_tps": 2.0,
                  "prefill_tps": 3.0, "load_s": None, "vram_peak_mb": 100,
                  "clock_avg_mhz": 1000.0, "throttle": False, "error": None}
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "warm_page_cache", return_value=12.3), \
             mock.patch.object(cli, "Server") as MockServer, \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate",
                               return_value=[dict(record)]) as mock_run:
            rc = cli.main(argv)
        self.assertEqual(rc, 0)
        cand = mock_run.call_args[0][1]
        self.assertEqual(cand["n_predict"], 256)
        _, kwargs = MockServer.call_args
        self.assertIn("-fa", kwargs["base_flags"])
        self.assertIn("4096", kwargs["base_flags"])

        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["margin_mb"], 256)
        self.assertEqual(header["bench"]["n_predict"], 256)
        self.assertEqual(header["bench"]["extra_flags"], ["-fa", "on", "-b", "4096"])
        self.assertEqual(header["bench"]["page_cache_warm_s"], 12.3)
        self.assertEqual(header["rounds"], 1)
        self.assertEqual(header["limit"], 1)

    def test_batch_flag_defaults_to_max_ub(self):
        # r18: -ub is capped by -b (llama-context.cpp:321); the picker
        # passes -b max(ub grid) so ub candidates are never silently capped
        captured = {}

        def fake_run_candidate(server, cand, *a, **kw):
            captured["base_flags"] = server.base_flags
            return []

        argv = ["--model", "/fake/model.gguf", "--vram-cap", "7750",
                "--ctx", "4096", "--ub", "1024 2048 4096", "--kv", "q8_0",
                "--limit", "1", "--runs", "1", "--rounds", "1",
                "--cooldown", "0", "--no-warm", "--no-calibrate-bandwidth"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "_engine_supports_spec", return_value=False), \
             mock.patch.object(cli, "Server") as MockServer, \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate", side_effect=fake_run_candidate):
            MockServer.return_value.base_flags = None
            def server_ctor(engine_bin, model_path, port=8181, base_flags=None, sampling=None):
                m = mock.MagicMock()
                m.base_flags = base_flags
                return m
            MockServer.side_effect = server_ctor
            rc = cli.main(argv + ["--out-dir", tmp.name])
        self.assertEqual(rc, 0)
        bf = captured["base_flags"]
        i = bf.index("-b")
        self.assertEqual(bf[i + 1], "4096")  # max of the ub grid
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["bench"]["batch_size"], 4096)
        self.assertEqual(header["bench"]["batch_source"], "auto-max-ub")

    def test_batch_flag_explicit_extra_flags_win(self):
        # an explicit -b in --extra-flags overrides the auto default
        captured = {}

        def fake_run_candidate(server, cand, *a, **kw):
            captured["base_flags"] = server.base_flags
            return []

        argv = ["--model", "/fake/model.gguf", "--vram-cap", "7750",
                "--ctx", "4096", "--ub", "1024 2048", "--kv", "q8_0",
                "--extra-flags", "-b 8192 -fa on",
                "--limit", "1", "--runs", "1", "--rounds", "1",
                "--cooldown", "0", "--no-warm", "--no-calibrate-bandwidth"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "_engine_supports_spec", return_value=False), \
             mock.patch.object(cli, "Server") as MockServer, \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate", side_effect=fake_run_candidate):
            def server_ctor(engine_bin, model_path, port=8181, base_flags=None, sampling=None):
                m = mock.MagicMock()
                m.base_flags = base_flags
                return m
            MockServer.side_effect = server_ctor
            rc = cli.main(argv + ["--out-dir", tmp.name])
        self.assertEqual(rc, 0)
        bf = captured["base_flags"]
        # exactly one -b, from extra-flags (8192), not the auto 2048
        self.assertEqual(bf.count("-b"), 1)
        self.assertEqual(bf[bf.index("-b") + 1], "8192")
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertIsNone(header["bench"]["batch_size"])
        self.assertEqual(header["bench"]["batch_source"], "extra-flags")

    def test_no_warm_skips_page_cache_warm(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "100000",
                "--ctx", "4096", "--ub", "1024", "--kv", "q8_0",
                "--out-dir", tmp.name, "--limit", "1", "--rounds", "1",
                "--runs", "1", "--cooldown", "0", "--no-warm",
                "--no-calibrate-bandwidth"]
        record = {"kind": "measure", "candidate_id": 1, "order": None,
                  "phase": "run", "run": 1, "ttft_ms": 1.0, "decode_tps": 2.0,
                  "prefill_tps": 3.0, "load_s": None, "vram_peak_mb": 100,
                  "clock_avg_mhz": 1000.0, "throttle": False, "error": None}
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "warm_page_cache") as mock_warm, \
             mock.patch.object(cli, "Server"), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate", return_value=[dict(record)]):
            rc = cli.main(argv)
        self.assertEqual(rc, 0)
        mock_warm.assert_not_called()
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertIsNone(header["bench"]["page_cache_warm_s"])

    def test_warm_page_cache_readsWhole_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.gguf")
            with open(p, "wb") as f:
                f.write(b"x" * (3 * 1024 * 1024 + 123))  # not chunk-aligned
            t = cli.warm_page_cache([p], chunk_bytes=1 << 20)
            self.assertGreaterEqual(t, 0.0)
            self.assertLess(t, 5.0)


    def test_machine_snapshot_has_loadavg(self):
        snap = cli._machine_snapshot(hwprobe_bin="/nonexistent/hwprobe")
        self.assertIn("loadavg", snap)
        self.assertEqual(len(snap["loadavg"]), 3)


    def test_bw_ram_annotates_candidates(self):
        rc, out_dir = self._run(["--bw-ram", "18", "--ceiling-seq-len", "64"])
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            records = [json.loads(line) for line in f if line.strip()]
        header = records[0]
        self.assertEqual(header["bench"]["bw_ram_gbs"], 18.0)
        self.assertEqual(header["bench"]["ceiling_seq_len"], 64)
        cands = [r for r in records if r["kind"] == "candidate"]
        k0 = next(c for c in cands if c["ncmoe"] == 0)
        k4 = next(c for c in cands if c["ncmoe"] == 4)
        # k=0: no CPU experts, KV on GPU, no vram bw known → no ceiling
        self.assertIsNone(k0["ceiling_tps"])
        # k=4: all experts on CPU → RAM-bound ceiling from --bw-ram
        self.assertGreater(k4["active_ram_bytes"], 0)
        self.assertGreater(k4["ceiling_tps"], 0)
        self.assertEqual(k4["ceiling_basis"], "additive-bandwidth")
        self.assertEqual(k4["ceiling_binding"], "ram")


    def test_calibrate_bandwidth_probe(self):
        # r22: two-probe calibration — probe A (-cmoe) + probe B (lowest
        # fitting k) solve BOTH bandwidths from measurements
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "100000",
                "--ctx", "4096", "--ub", "1024", "--kv", "q8_0",
                "--out-dir", tmp.name, "--limit", "1", "--rounds", "1",
                "--runs", "1", "--cooldown", "0", "--calibrate-bandwidth"]
        def resp(tps):
            return {"timings": {"prompt_per_second": 100.0,
                                "predicted_per_second": tps,
                                "predicted_ms": 1000.0, "prompt_ms": 10.0}}
        record = {"kind": "measure", "candidate_id": 1, "order": None,
                  "phase": "run", "run": 1, "ttft_ms": 1.0, "decode_tps": 2.0,
                  "prefill_tps": 3.0, "load_s": None, "vram_peak_mb": 100,
                  "clock_avg_mhz": 1000.0, "throttle": False, "error": None}
        mock_server = mock.Mock()
        mock_server.start.return_value = 1.0
        model = _synthetic_model()
        # mock tps derived from chosen true bandwidths (X=20, Y=150 GB/s)
        # so the two-probe solve must recover them
        from moe_pick.ceiling import active_bytes
        X_TRUE, Y_TRUE = 20.0, 150.0
        L = model["block_count"]
        aA = active_bytes(model, {"ncmoe": L, "kv": "q8_0"}, seq_len=64)
        aB = active_bytes(model, {"ncmoe": 0, "kv": "q8_0"}, seq_len=64)
        tpsA = 1.0 / (aA["ram"] / (X_TRUE * 1e9) + aA["vram"] / (Y_TRUE * 1e9))
        tpsB = 1.0 / (aB["ram"] / (X_TRUE * 1e9) + aB["vram"] / (Y_TRUE * 1e9))
        # probe A warmup+measure, probe B warmup+measure
        mock_server.complete.side_effect = [resp(tpsA), resp(tpsA),
                                            resp(tpsB), resp(tpsB)]
        with mock.patch.object(cli, "load_model", return_value=model), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "warm_page_cache", return_value=1.0), \
             mock.patch.object(cli, "Server", return_value=mock_server), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate", return_value=[dict(record)]):
            rc = cli.main(argv)
        self.assertEqual(rc, 0)
        # probe A used the experts-on-CPU config; probe B ran at the
        # lowest fitting k (k=0 for the synthetic model under cap 100000)
        starts = mock_server.start.call_args_list
        self.assertIn("-cmoe", starts[0][0][0])
        self.assertIn("-ngl", starts[0][0][0])
        self.assertNotIn("-nkvo", starts[0][0][0])
        self.assertEqual(len(starts), 2)
        self.assertIn("-ncmoe", starts[1][0][0])
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            records = [json.loads(l) for l in f if l.strip()]
        header = records[0]
        cal = header["bench"]["calibration"]
        self.assertEqual(cal["two_probe"], "solved")
        self.assertAlmostEqual(cal["probe_a"]["decode_tps"], round(tpsA, 2),
                               places=2)
        self.assertAlmostEqual(cal["probe_b"]["decode_tps"], round(tpsB, 2),
                               places=2)
        self.assertEqual(header["bench"]["bw_ram_source"], "calibration")
        self.assertEqual(header["bench"]["bw_vram_source"], "calibration")
        # the solve must recover the true bandwidths the mock tps came from
        self.assertAlmostEqual(header["bench"]["bw_ram_gbs"], X_TRUE, places=1)
        self.assertAlmostEqual(header["bench"]["bw_vram_gbs"], Y_TRUE, places=1)
        self.assertAlmostEqual(cal["bw_vram_gbs_measured"], Y_TRUE, places=1)
        cands = [r for r in records if r["kind"] == "candidate"]
        k4 = next(c for c in cands if c["ncmoe"] == 4)
        self.assertIsNotNone(k4["ceiling_tps"])
        self.assertEqual(k4["ceiling_basis"], "additive-bandwidth")

    def test_ingest_failure_returns_2(self):
        from moe_pick.gguf import ModelError
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(cli, "load_model",
                               side_effect=ModelError("unknown arch")), \
             mock.patch.object(cli, "_engine_commit", return_value=None), \
             mock.patch.object(cli, "_engine_version", return_value=None), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None):
            rc = cli.main(["--model", "/fake/x.gguf", "--vram-cap", "8192",
                           "--ctx", "4096", "--out-dir", tmp.name, "--fit-only"])
        self.assertEqual(rc, 2)



    def _prune_argv(self, tmp, *extra):
        return ["--model", "/fake/model.gguf", "--vram-cap", "100000",
                "--ctx", "4096", "--ub", "1024", "--kv", "q8_0",
                "--out-dir", tmp.name, "--rounds", "2", "--runs", "1",
                "--cooldown", "0", "--n-predict", "256",
                "--ceiling-seq-len", "256", "--bw-ram", "0.2",
                "--no-warm"] + list(extra)

    def _fake_run(self, server, cand, **kwargs):
        tps = {0: 35.0, 1: 33.0, 2: 31.0, 3: 29.0, 4: 27.0}[cand["ncmoe"]]
        return [{"kind": "measure", "candidate_id": cand["id"], "order": None,
                 "phase": "run", "run": 1, "ttft_ms": 400.0, "decode_tps": tps,
                 "prefill_tps": 80.0, "load_s": None, "vram_peak_mb": 100,
                 "clock_avg_mhz": 1000.0, "throttle": False, "error": None}]

    def _run_bench(self, argv):
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "Server"), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate",
                               side_effect=self._fake_run) as mock_run:
            rc = cli.main(argv)
        return rc, mock_run

    def test_prune_by_ceiling_end_to_end(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        rc, mock_run = self._run_bench(
            self._prune_argv(tmp, "--prune-by-ceiling", "--prune-margin", "0.15"))
        self.assertEqual(rc, 0)
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            records = [json.loads(l) for l in f if l.strip()]
        cands = {r["id"]: r for r in records if r["kind"] == "candidate"}
        self.assertEqual(len(cands), 5)  # k = 0..4
        pruned = [r for r in records if r.get("phase") == "pruned"]
        # best measured = 35.0 (k=0); threshold = 35 * 0.85 = 29.75
        expected = {cid for cid, c in cands.items()
                    if c["ceiling_tps"] is not None and c["ceiling_tps"] < 35.0 * 0.85}
        self.assertTrue(expected, "fixture must actually exercise pruning")
        self.assertEqual({r["candidate_id"] for r in pruned}, expected)
        # 5 candidates x 2 rounds = 10 planned visits; pruned ones skipped
        self.assertEqual(mock_run.call_count, 10 - len(expected))
        for r in pruned:
            self.assertEqual(r["best_measured_tps"], 35.0)
            self.assertEqual(r["prune_margin"], 0.15)
            self.assertIsNone(r["error"])
            self.assertIsNotNone(r["order"])
            self.assertIn("ceiling", r["note"])
        header = records[0]
        self.assertTrue(header["bench"]["prune_by_ceiling"])
        self.assertEqual(header["bench"]["prune_margin"], 0.15)
        with open(os.path.join(tmp.name, "report.md")) as f:
            self.assertIn("Candidates pruned by ceiling", f.read())

    def test_no_prune_flag_runs_all_visits(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        rc, mock_run = self._run_bench(self._prune_argv(tmp))
        self.assertEqual(rc, 0)
        self.assertEqual(mock_run.call_count, 10)
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            records = [json.loads(l) for l in f if l.strip()]
        self.assertFalse(any(r.get("phase") == "pruned" for r in records))
        self.assertFalse(records[0]["bench"]["prune_by_ceiling"])


    def test_spec_grid_recorded_and_candidates_emit_flags(self):
        rc, out_dir = self._run(["--spec-grid", "off mtp3cpu", "--fit-only"],
                                model=_synthetic_model(next_predict_count=1))
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            records = [json.loads(l) for l in f if l.strip()]
        self.assertEqual(records[0]["spec_grid"], ["off", "mtp3cpu"])
        cands = [r for r in records if r["kind"] == "candidate"]
        self.assertEqual(len(cands), 20)  # 5 k x 2 ub x 2 spec (1 kv)
        spec = [c for c in cands if c["spec"] == "mtp3cpu"]
        self.assertEqual(len(spec), 10)
        for c in spec:
            if c["fits"]:
                self.assertIn("--spec-type", c["flags"])
                self.assertGreater(c["draft_kv_bytes"], 0)

    def test_spec_grid_rejected_for_non_mtp_model(self):
        rc, _ = self._run(["--spec-grid", "mtp3cpu", "--fit-only"])
        self.assertEqual(rc, 2)


    def test_warmup_runs_flag_passed_and_recorded(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "100000",
                "--ctx", "4096", "--ub", "1024", "--kv", "q8_0",
                "--out-dir", tmp.name, "--limit", "1", "--rounds", "1",
                "--runs", "1", "--cooldown", "0", "--no-warm",
                "--no-calibrate-bandwidth", "--warmup-runs", "3"]
        record = {"kind": "measure", "candidate_id": 1, "order": None,
                  "phase": "run", "run": 1, "ttft_ms": 1.0, "decode_tps": 2.0,
                  "prefill_tps": 3.0, "load_s": None, "vram_peak_mb": 100,
                  "clock_avg_mhz": 1000.0, "throttle": False, "error": None}
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "Server"), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate",
                               return_value=[dict(record)]) as mock_run:
            rc = cli.main(argv)
        self.assertEqual(rc, 0)
        self.assertEqual(mock_run.call_args[1]["warmup_runs"], 3)
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["bench"]["warmup_runs"], 3)


    def test_kv_spill_end_to_end(self):
        # cap 150 MB with margin 0: without spill nothing fits; with spill
        # the high-k candidates fit as ram-spill (verified fixture math)
        base = ["--model", "/fake/model.gguf", "--vram-cap", "150",
                "--ctx", "4096", "--ub", "1024", "--kv", "q8_0",
                "--margin-mb", "0", "--fit-only"]
        rc, out_dir = self._run(base)
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            records = [json.loads(l) for l in f if l.strip()]
        cands = [r for r in records if r["kind"] == "candidate"]
        self.assertFalse(any(c["fits"] for c in cands))
        self.assertFalse(records[0]["kv_spill"])

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = base[:-1] + ["--out-dir", tmp.name, "--fit-only", "--kv-spill"]
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None):
            rc = cli.main(argv)
        self.assertEqual(rc, 0)
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            records = [json.loads(l) for l in f if l.strip()]
        self.assertTrue(records[0]["kv_spill"])
        cands = [r for r in records if r["kind"] == "candidate"]
        spill = [c for c in cands if c["kv_location"] == "ram-spill"]
        self.assertTrue(spill)
        self.assertTrue(all(c["fits"] and c["flags"] for c in spill))
        # k=0/1 residents alone exceed the cap -> still infeasible
        self.assertTrue(any(not c["fits"] for c in cands))
        with open(os.path.join(tmp.name, "report.md")) as f:
            self.assertIn("KV in RAM", f.read())

    def test_kv_spill_ceiling_uses_ram_side(self):
        # spill candidates annotate active bytes with KV on RAM (nkvo path)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "150",
                "--ctx", "4096", "--ub", "1024", "--kv", "q8_0",
                "--margin-mb", "0", "--fit-only", "--kv-spill",
                "--bw-ram", "18", "--out-dir", tmp.name]
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None):
            rc = cli.main(argv)
        self.assertEqual(rc, 0)
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            records = [json.loads(l) for l in f if l.strip()]
        spill = [r for r in records if r.get("kv_location") == "ram-spill"]
        self.assertTrue(spill)
        for c in spill:
            # KV on RAM -> RAM-side active bytes include the KV read
            self.assertGreater(c["active_ram_bytes"], c["resident_bytes"] * 0)
            self.assertIsNotNone(c["ceiling_tps"])
            self.assertEqual(c["ceiling_binding"], "ram")


    def test_cpu_tensors_end_to_end(self):
        # synthetic model: output stem is ~70 MiB; cap 150 MB with
        # margin 0 -> base candidates infeasible (resident ~183 MB),
        # -ot variants fit (resident ~113 MB). min-mb 32 detects the stem.
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "150",
                "--ctx", "4096", "--ub", "1024", "--kv", "q8_0",
                "--margin-mb", "0", "--fit-only", "--cpu-tensors",
                "--cpu-tensor-min-mb", "32"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None):
            rc = cli.main(argv + ["--out-dir", tmp.name])
        self.assertEqual(rc, 0)
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            records = [json.loads(l) for l in f if l.strip()]
        header = records[0]
        self.assertTrue(header["cpu_tensors"])
        self.assertEqual(header["cpu_tensor_min_mb"], 32)
        cands = [r for r in records if r["kind"] == "candidate"]
        ot = [c for c in cands if c["cpu_tensors"]]
        base = [c for c in cands if not c["cpu_tensors"]]
        self.assertTrue(ot)
        self.assertEqual(len(ot), len(base))  # one variant per base candidate
        self.assertTrue(any(c["fits"] for c in ot))
        self.assertFalse(any(c["fits"] for c in base))
        for c in ot:
            if c["fits"]:
                i = c["flags"].index("-ot")
                self.assertEqual(c["flags"][i + 1], "output=CPU")
        # resident reduced by exactly the stem bytes
        pair = {c["ncmoe"]: c for c in ot if c["fits"]}
        base_by_k = {c["ncmoe"]: c for c in base}
        for k, c in pair.items():
            self.assertLess(c["resident_bytes"], base_by_k[k]["resident_bytes"])


    def _run_without_cap(self, extra_args, detect=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = ["--model", "/fake/model.gguf", "--ctx", "4096",
                "--ub", "1024", "--kv", "q8_0", "--fit-only",
                "--out-dir", tmp.name] + extra_args
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "_detect_vram_mb",
                               side_effect=detect) as mock_detect:
            rc = cli.main(argv)
        return rc, tmp.name, mock_detect

    def test_vram_cap_auto_default(self):
        rc, out_dir, mock_detect = self._run_without_cap(
            [], detect=lambda: (7839, 19, 7820))
        self.assertEqual(rc, 0)
        mock_detect.assert_called_once()
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["vram_cap_mb"], 7820 - 512)  # free - reserve
        self.assertEqual(header["vram_cap_source"], "auto")
        self.assertEqual(header["vram_total_mb"], 7839)
        self.assertEqual(header["vram_used_mb"], 19)
        self.assertEqual(header["vram_free_mb"], 7820)
        self.assertEqual(header["vram_reserve_mb"], 512)
        with open(os.path.join(out_dir, "report.md")) as f:
            self.assertIn("(auto: free 7820 MB - reserve 512 MB", f.read())

    def test_vram_cap_auto_custom_reserve(self):
        rc, out_dir, _ = self._run_without_cap(
            ["--vram-reserve-mb", "256"], detect=lambda: (7839, 19, 7820))
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["vram_cap_mb"], 7820 - 256)  # free - reserve
        self.assertEqual(header["vram_reserve_mb"], 256)

    def test_vram_cap_explicit_skips_detection(self):
        rc, out_dir, mock_detect = self._run_without_cap(
            ["--vram-cap", "7750"], detect=lambda: (7839, 19, 7820))
        self.assertEqual(rc, 0)
        mock_detect.assert_not_called()
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["vram_cap_mb"], 7750)
        self.assertEqual(header["vram_cap_source"], "explicit")
        self.assertIsNone(header["vram_total_mb"])
        self.assertIsNone(header["vram_used_mb"])

    def test_vram_cap_detection_failure_returns_2(self):
        from moe_pick.bench import BenchError
        rc, _, _ = self._run_without_cap(
            [], detect=mock.Mock(side_effect=BenchError("nvidia-smi not found")))
        self.assertEqual(rc, 2)

    def test_detect_vram_mb_parses_nvidia_smi(self):
        with mock.patch.object(cli.subprocess, "run") as mock_run:
            mock_run.return_value = mock.Mock(
                returncode=0, stdout="7839, 411, 7428\n", stderr="")
            self.assertEqual(cli._detect_vram_mb(), (7839, 411, 7428))
            cmd = mock_run.call_args[0][0]
            self.assertTrue(any("memory.total,memory.used,memory.free" in c
                                for c in cmd))

    def test_detect_vram_mb_failure_message(self):
        from moe_pick.bench import BenchError
        with mock.patch.object(cli.subprocess, "run") as mock_run:
            mock_run.return_value = mock.Mock(returncode=1, stdout="", stderr="boom")
            with self.assertRaises(BenchError) as ctx:
                cli._detect_vram_mb()
            self.assertIn("--vram-cap explicitly", str(ctx.exception))

    def test_vram_busy_warning_when_used_exceeds_reserve(self):
        # r18: auto cap ignores other processes' VRAM usage — warn
        import io
        from contextlib import redirect_stderr
        err = io.StringIO()
        with mock.patch.object(cli, "_detect_vram_mb", return_value=(8192, 3000, 5192)), \
             mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "enumerate_candidates", return_value=[]), \
             mock.patch.object(cli, "_resolve_engine_bin", return_value="/bin/true"), \
             mock.patch.object(cli, "_engine_commit", return_value="abc"), \
             mock.patch.object(cli, "_engine_version", return_value="v"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "_engine_supports_spec", return_value=False), \
             redirect_stderr(err):
            rc = cli.main(["--model", "/fake.gguf", "--ctx", "4096",
                           "--fit-only", "--out-dir", tempfile.mkdtemp()])
        self.assertEqual(rc, 0)
        self.assertIn("already in use", err.getvalue())
        self.assertIn("3000 MB", err.getvalue())


    def _run_auto(self, extra_args, model=None, spec_support=True,
                  calibrate_return=(18.0, {"decode_tps": 30.0})):
        """Run main with auto-defaults; mocks engine spec probe + calibration."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = ["--model", "/fake/model.gguf", "--ctx", "4096",
                "--ub", "1024", "--kv", "q8_0", "--fit-only",
                "--out-dir", tmp.name] + extra_args
        with mock.patch.object(cli, "load_model",
                               return_value=model or _synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "_detect_vram_mb", return_value=(8192, 19, 8173)), \
             mock.patch.object(cli, "_engine_supports_spec",
                               return_value=spec_support) as mock_spec, \
             mock.patch.object(cli, "calibrate_bw_ram",
                               return_value=calibrate_return) as mock_cal:
            rc = cli.main(argv)
        return rc, tmp.name, mock_spec, mock_cal

    def test_cpu_tensors_default_on(self):
        rc, out_dir, _, _ = self._run_auto([])
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertTrue(header["cpu_tensors"])

    def test_no_cpu_tensors_disables(self):
        rc, out_dir, _, _ = self._run_auto(["--no-cpu-tensors"])
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertFalse(header["cpu_tensors"])

    def test_spec_grid_auto_mtp_model_with_engine_support(self):
        rc, out_dir, mock_spec, _ = self._run_auto(
            [], model=_synthetic_model(next_predict_count=1), spec_support=True)
        self.assertEqual(rc, 0)
        mock_spec.assert_called_once()
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["spec_grid"], ["off", "mtp3cpu"])
        self.assertEqual(header["spec_grid_source"], "auto")

    def test_spec_grid_auto_engine_without_support(self):
        rc, out_dir, mock_spec, _ = self._run_auto(
            [], model=_synthetic_model(next_predict_count=1), spec_support=False)
        self.assertEqual(rc, 0)
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["spec_grid"], ["off"])

    def test_spec_grid_auto_non_mtp_skips_probe(self):
        rc, out_dir, mock_spec, _ = self._run_auto(
            [], model=_synthetic_model(next_predict_count=0))
        self.assertEqual(rc, 0)
        mock_spec.assert_not_called()
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["spec_grid"], ["off"])

    def test_spec_grid_explicit_overrides_auto(self):
        rc, out_dir, mock_spec, _ = self._run_auto(
            ["--spec-grid", "mtp1cpu"],
            model=_synthetic_model(next_predict_count=1))
        self.assertEqual(rc, 0)
        mock_spec.assert_not_called()
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["spec_grid"], ["mtp1cpu"])
        self.assertEqual(header["spec_grid_source"], "explicit")

    def test_engine_supports_spec_probe(self):
        with mock.patch.object(cli.subprocess, "run") as mock_run:
            mock_run.return_value = mock.Mock(
                returncode=0, stdout="--spec-type none,draft-mtp\n", stderr="")
            self.assertTrue(cli._engine_supports_spec("/fake/llama-server"))
            mock_run.return_value = mock.Mock(returncode=0, stdout="--help\n", stderr="")
            self.assertFalse(cli._engine_supports_spec("/fake/llama-server"))
            mock_run.side_effect = OSError("no such file")
            self.assertFalse(cli._engine_supports_spec("/fake/llama-server"))


    def _run_bench_auto(self, extra_args, calibrate_side_effect=None):
        """Bench-path run with auto-defaults; returns (rc, out_dir, mock_cal)."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = ["--model", "/fake/model.gguf", "--ctx", "4096",
                "--ub", "1024", "--kv", "q8_0", "--limit", "1",
                "--rounds", "1", "--runs", "1", "--cooldown", "0",
                "--no-warm", "--out-dir", tmp.name] + extra_args
        record = {"kind": "measure", "candidate_id": 1, "order": None,
                  "phase": "run", "run": 1, "ttft_ms": 1.0, "decode_tps": 2.0,
                  "prefill_tps": 3.0, "load_s": None, "vram_peak_mb": 100,
                  "clock_avg_mhz": 1000.0, "throttle": False, "error": None}
        cal_mock = mock.Mock()
        if calibrate_side_effect is not None:
            cal_mock.side_effect = calibrate_side_effect
        else:
            cal_mock.return_value = (18.0, {"decode_tps": 30.0})
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "_detect_vram_mb", return_value=(8192, 19, 8173)), \
             mock.patch.object(cli, "_engine_supports_spec", return_value=False), \
             mock.patch.object(cli, "Server"), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate", return_value=[dict(record)]), \
             mock.patch.object(cli, "calibrate_bw_ram", cal_mock):
            rc = cli.main(argv)
        return rc, tmp.name, cal_mock

    def test_auto_calibration_runs_when_bw_unknown(self):
        rc, out_dir, mock_cal = self._run_bench_auto([])
        self.assertEqual(rc, 0)
        mock_cal.assert_called_once()
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["bench"]["bw_ram_source"], "auto-calibration")
        self.assertEqual(header["bench"]["bw_ram_gbs"], 18.0)

    def test_explicit_bw_ram_skips_auto_calibration(self):
        rc, out_dir, mock_cal = self._run_bench_auto(["--bw-ram", "20"])
        self.assertEqual(rc, 0)
        mock_cal.assert_not_called()
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["bench"]["bw_ram_source"], "flag")
        self.assertEqual(header["bench"]["bw_ram_gbs"], 20.0)

    def test_no_calibrate_bandwidth_disables_auto(self):
        rc, out_dir, mock_cal = self._run_bench_auto(["--no-calibrate-bandwidth"])
        self.assertEqual(rc, 0)
        mock_cal.assert_not_called()
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertIsNone(header["bench"]["bw_ram_gbs"])

    def test_forced_calibration_overrides_explicit_bw(self):
        rc, out_dir, mock_cal = self._run_bench_auto(
            ["--bw-ram", "20", "--calibrate-bandwidth"])
        self.assertEqual(rc, 0)
        mock_cal.assert_called_once()
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["bench"]["bw_ram_source"], "calibration")

    def test_calibration_failure_degrades_gracefully(self):
        from moe_pick.bench import BenchError
        rc, out_dir, mock_cal = self._run_bench_auto(
            [], calibrate_side_effect=BenchError("probe OOM"))
        self.assertEqual(rc, 0)  # run continues without ceiling data
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertIsNone(header["bench"]["bw_ram_gbs"])


    def test_calibration_probe_gets_ot_flags(self):
        # synthetic output stem (~70 MiB) qualifies at min-mb 32;
        # the probe must receive the same -ot override the candidates get
        rc, out_dir, mock_cal = self._run_bench_auto(
            ["--cpu-tensor-min-mb", "32"])
        self.assertEqual(rc, 0)
        mock_cal.assert_called_once()
        self.assertEqual(mock_cal.call_args.kwargs["ot_flags"],
                         ["-ot", "output=CPU"])

    def test_calibration_probe_no_ot_when_disabled(self):
        rc, out_dir, mock_cal = self._run_bench_auto(["--no-cpu-tensors"])
        self.assertEqual(rc, 0)
        self.assertEqual(mock_cal.call_args.kwargs["ot_flags"], [])

    def test_recommended_command_printed_to_stdout(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = ["--model", "/fake/model.gguf", "--ctx", "4096",
                "--ub", "1024", "--kv", "q8_0", "--limit", "1",
                "--rounds", "1", "--runs", "1", "--cooldown", "0",
                "--no-warm", "--no-calibrate-bandwidth",
                "--out-dir", tmp.name]
        record = {"kind": "measure", "candidate_id": 1, "order": None,
                  "phase": "run", "run": 1, "ttft_ms": 1.0, "decode_tps": 2.0,
                  "prefill_tps": 3.0, "load_s": None, "vram_peak_mb": 100,
                  "clock_avg_mhz": 1000.0, "throttle": False, "error": None}
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "_detect_vram_mb", return_value=(8192, 19, 8173)), \
             mock.patch.object(cli, "_engine_supports_spec", return_value=False), \
             mock.patch.object(cli, "Server"), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate", return_value=[dict(record)]), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as mock_out:
            rc = cli.main(argv)
        self.assertEqual(rc, 0)
        out = mock_out.getvalue()
        self.assertIn("llama-server", out)
        self.assertIn("-ngl", out)
        self.assertIn("-ub", out)


    def test_probe_kv_overflows_helper(self):
        model = _synthetic_model()
        cands = cli.enumerate_candidates(model, vram_cap_mb=150, ctx=4096,
                                         ub_grid=[1024], kv_grid=["q8_0"],
                                         margin_mb=0, cpu_tensors=True,
                                         cpu_tensor_min_bytes=32 * 1024 ** 2)
        # most-offloaded full-k resident (ot variant) + KV vs cap 150 MB
        full_k = [c for c in cands if c["ncmoe"] == 4]
        resident = min(c["resident_bytes"] for c in full_k)
        kv = cli.kv_bytes(model, 4096, "q8_0")
        expect = resident + kv > 150 * 1024 ** 2
        self.assertEqual(cli._probe_kv_overflows(cands, model, 4096, "q8_0", 0),
                         expect)
        # huge cap -> no overflow
        big = cli.enumerate_candidates(model, vram_cap_mb=100000, ctx=4096,
                                       ub_grid=[1024], kv_grid=["q8_0"],
                                       margin_mb=0)
        self.assertFalse(cli._probe_kv_overflows(big, model, 4096, "q8_0", 0))

    def test_calibrate_bw_ram_nkvo_plumbing(self):
        resp = {"timings": {"prompt_n": 29, "prompt_ms": 10.0,
                            "prompt_per_second": 100.0, "predicted_n": 64,
                            "predicted_ms": 2000.0, "predicted_per_second": 32.0}}
        with mock.patch.object(cli, "Server") as MockServer, \
             mock.patch.object(cli, "active_bytes",
                               return_value={"ram": 5e8, "vram": 1e8}) as mock_active:
            server = MockServer.return_value
            server.start.return_value = 1.0
            server.complete.return_value = resp
            bw, info = cli.calibrate_bw_ram(
                "/fake/llama-server", _synthetic_model(), 8181, [], "q8_0", 64,
                "/tmp/probe-test.log", ot_flags=["-ot", "x=CPU"], nkvo=True)
            flags = server.start.call_args[0][0]
            self.assertIn("-nkvo", flags)
            self.assertIn("-ot", flags)
            self.assertTrue(mock_active.call_args.kwargs["nkvo"])
            self.assertTrue(info["nkvo"])
            self.assertIn("-nkvo", info["config"])
            self.assertAlmostEqual(bw, 5e8 * 32.0 / 1e9)

    def test_calibrate_bw_ram_default_no_nkvo(self):
        resp = {"timings": {"prompt_n": 29, "prompt_ms": 10.0,
                            "prompt_per_second": 100.0, "predicted_n": 64,
                            "predicted_ms": 2000.0, "predicted_per_second": 32.0}}
        with mock.patch.object(cli, "Server") as MockServer, \
             mock.patch.object(cli, "active_bytes",
                               return_value={"ram": 5e8, "vram": 1e8}) as mock_active:
            server = MockServer.return_value
            server.start.return_value = 1.0
            server.complete.return_value = resp
            bw, info = cli.calibrate_bw_ram(
                "/fake/llama-server", _synthetic_model(), 8181, [], "q8_0", 64,
                "/tmp/probe-test.log")
            flags = server.start.call_args[0][0]
            self.assertNotIn("-nkvo", flags)
            self.assertFalse(mock_active.call_args.kwargs["nkvo"])
            self.assertFalse(info["nkvo"])


    def test_ram_guard_skips_thrashing_nkvo_probe(self):
        # model 30 GiB + KV 6 GiB vs mocked 31 GiB RAM -> skip, no probe
        big_model = dict(_synthetic_model())
        big_model["size_bytes"] = 30 * 1024 ** 3
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # ctx 1048576 -> synthetic q4_0 KV ~4.5 GiB, so the probe must run
        # with -nkvo; model 30 GiB + KV 4.5 GiB > 85% of mocked 31 GiB RAM
        # -> the thrash guard skips calibration entirely.
        argv = ["--model", "/fake/model.gguf", "--ctx", "1048576",
                "--kv", "q4_0", "--kv-spill", "--margin-mb", "4000",
                "--vram-cap", "7750", "--ub", "1024", "--limit", "1",
                "--rounds", "1", "--runs", "1", "--cooldown", "0",
                "--no-warm", "--out-dir", tmp.name]
        record = {"kind": "measure", "candidate_id": 1, "order": None,
                  "phase": "run", "run": 1, "ttft_ms": 1.0, "decode_tps": 2.0,
                  "prefill_tps": 3.0, "load_s": None, "vram_peak_mb": 100,
                  "clock_avg_mhz": 1000.0, "throttle": False, "error": None}
        with mock.patch.object(cli, "load_model", return_value=big_model), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "_engine_supports_spec", return_value=False), \
             mock.patch.object(cli, "_ram_total_bytes",
                               return_value=31 * 1024 ** 3), \
             mock.patch.object(cli, "Server"), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate", return_value=[dict(record)]), \
             mock.patch.object(cli, "calibrate_bw_ram") as mock_cal:
            rc = cli.main(argv)
        self.assertEqual(rc, 0)
        mock_cal.assert_not_called()  # thrash guard skipped the probe
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertIsNone(header["bench"]["bw_ram_gbs"])

    def test_ram_total_bytes_reads_meminfo(self):
        # real /proc/meminfo on this machine is parseable and positive
        total = cli._ram_total_bytes()
        self.assertIsNotNone(total)
        self.assertGreater(total, 1 * 1024 ** 3)
    def test_preflight_demotes_candidates_over_measured_overhead(self):
        # r18: measured compute-buffer overhead above the margin demotes
        # analytically-fitting candidates whose adjusted need exceeds cap
        fake_pf = {"candidate_id": 1, "load_ok": True, "measured_vram_mb": 7000,
                   "baseline_vram_mb": 19, "overhead_mb": 2000, "error": None}
        # synthetic model: analytic need ~730 MB (fits under 1500 with margin
        # 512); with the measured 2000 MB overhead the adjusted need ~2200 MB
        # exceeds the cap -> demoted
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "1500",
                "--ctx", "4096", "--ub", "1024", "--kv", "q8_0",
                "--margin-mb", "512", "--limit", "50", "--runs", "1",
                "--rounds", "1", "--cooldown", "0", "--no-warm",
                "--no-calibrate-bandwidth"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        record = {"kind": "measure", "candidate_id": 1, "order": None,
                  "phase": "run", "run": 1, "ttft_ms": 1.0, "decode_tps": 2.0,
                  "prefill_tps": 3.0, "load_s": None, "vram_peak_mb": 100,
                  "clock_avg_mhz": 1000.0, "throttle": False, "error": None}
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "_engine_supports_spec", return_value=False), \
             mock.patch.object(cli, "_preflight_vram", return_value=fake_pf), \
             mock.patch.object(cli, "Server"), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate", return_value=[dict(record)]):
            rc = cli.main(argv + ["--out-dir", tmp.name])
        self.assertEqual(rc, 0)
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            records = [json.loads(l) for l in f if l.strip()]
        header = records[0]
        self.assertEqual(header["preflight"]["overhead_mb_by_variant"],
                         {"off": 2000})
        cands = [r for r in records if r["kind"] == "candidate"]
        demoted = [c for c in cands if not c["fits"] and "pre-flight" in c["notes"]]
        self.assertTrue(demoted)
        # every remaining fit respects resident+cache+draft+2000 <= 1500
        for c in cands:
            if c["fits"]:
                need = (c["resident_bytes"] + c["kv_bytes"]
                        + c.get("indexer_bytes", 0)
                        + c.get("draft_kv_bytes", 0)
                        + c.get("draft_indexer_bytes", 0)) / 1024 ** 2 + 2000
                self.assertLessEqual(need, 1500)

    def test_preflight_per_variant_overhead(self):
        # r19: the MTP draft context has its own compute buffer and
        # always-f16 KV cache, so the pre-flight measures the VRAM overhead
        # PER SPEC VARIANT and applies each variant's overhead only to that
        # variant's candidates. Cap 2500 with off-overhead 2000 / mtp
        # overhead 3000: off candidates (analytic need 136-163 MiB) survive
        # with 2000 but would be demoted with 3000; mtp candidates
        # (166-193 MiB) are demoted with 3000 but would survive with 2000 —
        # so the fit decisions prove each variant got its own overhead.
        def fake_pf(engine_bin, model, port, base_flags, candidate, log_path,
                    sampling=None, warmup_prompt=None):
            ov = 2000 if candidate["spec"] == "off" else 3000
            return {"candidate_id": candidate["id"], "load_ok": True,
                    "measured_vram_mb": 7000, "baseline_vram_mb": 19,
                    "overhead_mb": ov, "error": None}
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "2500",
                "--ctx", "4096", "--ub", "1024", "--kv", "q8_0",
                "--margin-mb", "512", "--limit", "50", "--runs", "1",
                "--rounds", "1", "--cooldown", "0", "--no-warm",
                "--no-calibrate-bandwidth"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        record = {"kind": "measure", "candidate_id": 1, "order": None,
                  "phase": "run", "run": 1, "ttft_ms": 1.0, "decode_tps": 2.0,
                  "prefill_tps": 3.0, "load_s": None, "vram_peak_mb": 100,
                  "clock_avg_mhz": 1000.0, "throttle": False, "error": None}
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model(next_predict_count=1)), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "_engine_supports_spec", return_value=True), \
             mock.patch.object(cli, "_preflight_vram", side_effect=fake_pf), \
             mock.patch.object(cli, "Server"), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate", return_value=[dict(record)]):
            rc = cli.main(argv + ["--out-dir", tmp.name])
        self.assertEqual(rc, 0)
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            records = [json.loads(l) for l in f if l.strip()]
        header = records[0]
        self.assertEqual(header["preflight"]["overhead_mb_by_variant"],
                         {"off": 2000, "mtp3cpu": 3000})
        cands = [r for r in records if r["kind"] == "candidate"]
        off = [c for c in cands if c["spec"] == "off"]
        mtp = [c for c in cands if c["spec"] == "mtp3cpu"]
        self.assertTrue(off and mtp)
        # off got 2000: all still fit (with 3000 none would)
        self.assertTrue(all(c["fits"] for c in off))
        # mtp got 3000: all demoted (with 2000 all would fit)
        self.assertTrue(all(not c["fits"] for c in mtp))
        self.assertTrue(all("pre-flight" in c["notes"] for c in mtp))

    def test_preflight_probes_largest_ub_first(self):
        # r20 (review point 3a): compute buffers grow with ub, so the
        # pre-flight probe candidate must be the largest-ub one of the
        # variant (an overhead measured at ub=1024 would be too small
        # for ub=4096 candidates)
        probed = []
        def fake_pf(engine_bin, model, port, base_flags, candidate, log_path,
                    sampling=None, warmup_prompt=None):
            probed.append((candidate["spec"], candidate["ub"],
                           candidate["ncmoe"]))
            return {"candidate_id": candidate["id"], "load_ok": True,
                    "measured_vram_mb": 100, "baseline_vram_mb": 19,
                    "overhead_mb": 0, "error": None}
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "8192",
                "--ctx", "4096", "--ub", "1024 4096", "--kv", "q8_0",
                "--limit", "50", "--runs", "1", "--rounds", "1",
                "--cooldown", "0", "--no-warm", "--no-calibrate-bandwidth"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        record = {"kind": "measure", "candidate_id": 1, "order": None,
                  "phase": "run", "run": 1, "ttft_ms": 1.0, "decode_tps": 2.0,
                  "prefill_tps": 3.0, "load_s": None, "vram_peak_mb": 100,
                  "clock_avg_mhz": 1000.0, "throttle": False, "error": None}
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "_engine_supports_spec", return_value=False), \
             mock.patch.object(cli, "_preflight_vram", side_effect=fake_pf), \
             mock.patch.object(cli, "Server"), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate", return_value=[dict(record)]):
            rc = cli.main(argv + ["--out-dir", tmp.name])
        self.assertEqual(rc, 0)
        self.assertTrue(probed)
        # first probe of the (only) variant: largest ub, highest need (k=0)
        self.assertEqual(probed[0], ("off", 4096, 0))

    def test_preflight_load_failure_keeps_analytic_fits_with_warning(self):
        import io
        from contextlib import redirect_stderr
        fake_pf = {"candidate_id": 1, "load_ok": False, "measured_vram_mb": None,
                   "baseline_vram_mb": 19, "overhead_mb": None, "error": "OOM"}
        err = io.StringIO()
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "7750",
                "--ctx", "4096", "--ub", "1024", "--kv", "q8_0",
                "--limit", "1", "--runs", "1", "--rounds", "1",
                "--cooldown", "0", "--no-warm", "--no-calibrate-bandwidth"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        record = {"kind": "measure", "candidate_id": 1, "order": None,
                  "phase": "run", "run": 1, "ttft_ms": 1.0, "decode_tps": 2.0,
                  "prefill_tps": 3.0, "load_s": None, "vram_peak_mb": 100,
                  "clock_avg_mhz": 1000.0, "throttle": False, "error": None}
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "_engine_supports_spec", return_value=False), \
             mock.patch.object(cli, "_preflight_vram", return_value=fake_pf), \
             mock.patch.object(cli, "Server"), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate", return_value=[dict(record)]), \
             redirect_stderr(err):
            rc = cli.main(argv + ["--out-dir", tmp.name])
        self.assertEqual(rc, 0)
        self.assertIn("pre-flight load", err.getvalue())
        self.assertIn("warning", err.getvalue())

    def test_no_preflight_flag_skips(self):
        called = []
        def fake_pf(*a, **kw):
            called.append(True)
            return {"candidate_id": 1, "load_ok": False, "measured_vram_mb": None,
                    "baseline_vram_mb": None, "overhead_mb": None, "error": "x"}
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "7750",
                "--ctx", "4096", "--ub", "1024", "--kv", "q8_0",
                "--limit", "1", "--runs", "1", "--rounds", "1",
                "--cooldown", "0", "--no-warm", "--no-calibrate-bandwidth",
                "--no-preflight"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        record = {"kind": "measure", "candidate_id": 1, "order": None,
                  "phase": "run", "run": 1, "ttft_ms": 1.0, "decode_tps": 2.0,
                  "prefill_tps": 3.0, "load_s": None, "vram_peak_mb": 100,
                  "clock_avg_mhz": 1000.0, "throttle": False, "error": None}
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "_engine_supports_spec", return_value=False), \
             mock.patch.object(cli, "_preflight_vram", side_effect=fake_pf), \
             mock.patch.object(cli, "Server"), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate", return_value=[dict(record)]):
            rc = cli.main(argv + ["--out-dir", tmp.name])
        self.assertEqual(rc, 0)
        self.assertEqual(called, [])



if __name__ == "__main__":
    unittest.main()


class TestCalibrationCorrection(unittest.TestCase):
    """r21: the probe's implied BW_ram is corrected to true BW_ram with
    the additive model (1/BW_ram = 1/implied - (vram/ram)/BW_vram)."""

    def _probe(self, tps, bw_vram):
        model = _synthetic_model()
        mock_server = mock.Mock()
        mock_server.start.return_value = 1.0
        resp = {"timings": {"predicted_per_second": tps}}
        mock_server.complete.side_effect = [resp, resp]  # warmup + measure
        with mock.patch.object(cli, "Server", return_value=mock_server):
            return cli.calibrate_bw_ram(
                "/fake/bin", model, 8181, ["-c", "4096"], "q8_0", 64,
                "/tmp/x.log", bw_vram_gbs=bw_vram)

    def test_correction_applied(self):
        bw, info = self._probe(tps=5.0, bw_vram=150.0)
        implied = info["active_ram_bytes"] * 5.0 / 1e9  # unrounded
        ram, vram = info["active_ram_bytes"], info["active_vram_bytes"]
        expected = 1.0 / (1.0 / implied - (vram / ram) / 150.0)
        self.assertAlmostEqual(bw, expected, places=9)
        self.assertAlmostEqual(info["bw_ram_gbs"], round(expected, 2), places=6)
        self.assertGreater(bw, implied)  # correction raises the estimate
        self.assertIn("additive", info["bw_correction"])

    def test_no_correction_without_bw_vram(self):
        bw, info = self._probe(tps=5.0, bw_vram=None)
        implied = info["active_ram_bytes"] * 5.0 / 1e9
        self.assertAlmostEqual(bw, implied, places=9)
        self.assertIn("none", info["bw_correction"])

    def test_correction_guard_keeps_implied_when_inapplicable(self):
        # BW_vram absurdly low -> denominator <= 0 -> keep implied
        bw, info = self._probe(tps=5.0, bw_vram=0.001)
        implied = info["active_ram_bytes"] * 5.0 / 1e9
        self.assertAlmostEqual(bw, implied, places=9)
        self.assertIn("not applicable", info["bw_correction"])


class TestCeilingSkipRule(unittest.TestCase):
    """r22 (review round 3 item 1): ceilings are skipped with an explicit
    reason when BW_vram would come from the hwprobe PEAK estimate, or when
    BW_ram is the probe's uncorrected implied value."""

    def _run(self, extra_args, machine=None, calibrate_mock=None,
             bench=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "8192",
                "--ctx", "4096", "--ub", "1024", "--kv", "q8_0",
                "--out-dir", tmp.name]
        if not bench:
            argv.append("--fit-only")
        argv += extra_args
        patches = [mock.patch.object(cli, "load_model",
                                     return_value=_synthetic_model()),
                   mock.patch.object(cli, "_engine_commit", return_value="abc"),
                   mock.patch.object(cli, "_engine_version", return_value="v"),
                   mock.patch.object(cli, "_machine_snapshot",
                                     return_value=machine)]
        if bench:
            record = {"kind": "measure", "candidate_id": 1, "order": None,
                      "phase": "run", "run": 1, "ttft_ms": 1.0,
                      "decode_tps": 2.0, "prefill_tps": 3.0, "load_s": None,
                      "vram_peak_mb": 100, "clock_avg_mhz": 1000.0,
                      "throttle": False, "error": None}
            patches += [mock.patch.object(cli, "Server"),
                        mock.patch.object(cli, "ClockSampler"),
                        mock.patch.object(cli, "warm_page_cache",
                                          return_value=1.0),
                        mock.patch.object(cli, "run_candidate",
                                          return_value=[dict(record)])]
            argv += ["--limit", "1", "--runs", "1", "--rounds", "1",
                     "--cooldown", "0", "--no-warm"]
        if calibrate_mock is not None:
            patches.append(mock.patch.object(cli, "calibrate_bw_ram",
                                             **calibrate_mock))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        import io
        from contextlib import redirect_stderr
        err = io.StringIO()
        with redirect_stderr(err):
            rc = cli.main(argv)
        return rc, tmp.name, err.getvalue()

    def test_hwprobe_peak_skips_ceiling_with_reason(self):
        machine = {"hwprobe": {"gpus": [{"primary": True,
                                         "bandwidth_gb_s": 300.0}]}}
        rc, out_dir, err = self._run(["--no-calibrate-bandwidth"],
                                     machine=machine)
        self.assertEqual(rc, 0)
        self.assertIn("ceiling annotations skipped", err)
        self.assertIn("hwprobe peak", err)
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            records = [json.loads(l) for l in f if l.strip()]
        header = records[0]
        self.assertEqual(header["bench"]["bw_vram_source"], "hwprobe-peak")
        self.assertIn("hwprobe peak", header["bench"]["ceiling_skip_reason"])
        cands = [r for r in records if r["kind"] == "candidate"]
        self.assertTrue(all(c.get("ceiling_tps") is None for c in cands))

    def test_explicit_bw_vram_overrides_skip(self):
        machine = {"hwprobe": {"gpus": [{"primary": True,
                                         "bandwidth_gb_s": 300.0}]}}
        rc, out_dir, err = self._run(["--no-calibrate-bandwidth",
                                      "--bw-ram", "18", "--bw-vram", "150"],
                                     machine=machine)
        self.assertEqual(rc, 0)
        self.assertNotIn("ceiling annotations skipped", err)
        with open(os.path.join(out_dir, "results.jsonl")) as f:
            records = [json.loads(l) for l in f if l.strip()]
        header = records[0]
        self.assertEqual(header["bench"]["bw_vram_source"], "flag")
        self.assertIsNone(header["bench"]["ceiling_skip_reason"])
        cands = [r for r in records if r["kind"] == "candidate"]
        self.assertTrue(any(c.get("ceiling_tps") for c in cands))

    def test_uncorrected_implied_bw_ram_skips_ceiling(self):
        # mocked calibration returns the OLD info shape (no two_probe, no
        # additive correction) -> implied BW_ram -> skip
        fake = (18.0, {"decode_tps": 30.0, "bw_ram_gbs": 18.0})
        rc, out_dir, err = self._run(
            [], calibrate_mock={"return_value": fake}, bench=True)
        self.assertEqual(rc, 0)
        self.assertIn("ceiling annotations skipped", err)
        self.assertIn("uncorrected implied", err)


class TestTwoProbeFallback(unittest.TestCase):
    """r22: probe B load failure falls back to the single-probe path."""

    def test_probe_b_failure_falls_back(self):
        from moe_pick.bench import BenchError
        model = _synthetic_model()
        mock_server = mock.Mock()
        mock_server.start.side_effect = [1.0, BenchError("OOM at load"),
                                         BenchError("OOM again")]
        resp = {"timings": {"predicted_per_second": 5.0}}
        mock_server.complete.side_effect = [resp, resp]
        with mock.patch.object(cli, "Server", return_value=mock_server):
            bw, info = cli.calibrate_bw_ram(
                "/fake/bin", model, 8181, ["-c", "4096"], "q8_0", 64,
                "/tmp/x.log", probe_b_ncmoe=[0, 1])
        self.assertIn("probe B failed", info["two_probe"])
        self.assertIn("single-probe fallback", info["two_probe"])
        implied = info["active_ram_bytes"] * 5.0 / 1e9
        self.assertAlmostEqual(bw, implied, places=9)  # no BW_vram -> implied
        self.assertEqual(info["bw_correction"], "none (no BW_vram)")

    def test_probe_b_tries_next_k_after_failure(self):
        from moe_pick.bench import BenchError
        model = _synthetic_model()
        mock_server = mock.Mock()
        # probe A ok; probe B k=0 OOMs; probe B k=1 loads
        mock_server.start.side_effect = [1.0, BenchError("OOM"), 1.0]
        resp = {"timings": {"predicted_per_second": 5.0}}
        mock_server.complete.side_effect = [resp, resp, resp, resp]
        with mock.patch.object(cli, "Server", return_value=mock_server):
            bw, info = cli.calibrate_bw_ram(
                "/fake/bin", model, 8181, ["-c", "4096"], "q8_0", 64,
                "/tmp/x.log", probe_b_ncmoe=[0, 1])
        # k=1 loaded -> solve attempted (may be implausible for the mock
        # tps, but probe_b must record k=1, not k=0)
        self.assertEqual(info.get("probe_b", {}).get("config"), "-ncmoe 1")


class TestPromptFile(unittest.TestCase):
    """r22 review item 3: --prompt-file replaces the bench prompt and is
    recorded; run_candidate receives it."""

    def test_prompt_file_recorded_and_passed(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt",
                                         delete=False) as f:
            f.write("CUSTOM BENCH PROMPT MARKER")
            path = f.name
        self.addCleanup(os.unlink, path)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "8192",
                "--ctx", "4096", "--ub", "1024", "--kv", "q8_0",
                "--out-dir", tmp.name, "--limit", "1", "--runs", "1",
                "--rounds", "1", "--cooldown", "0", "--no-warm",
                "--no-calibrate-bandwidth", "--no-preflight",
                "--prompt-file", path]
        record = {"kind": "measure", "candidate_id": 1, "order": None,
                  "phase": "run", "run": 1, "ttft_ms": 1.0, "decode_tps": 2.0,
                  "prefill_tps": 3.0, "load_s": None, "vram_peak_mb": 100,
                  "clock_avg_mhz": 1000.0, "throttle": False, "error": None}
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc"), \
             mock.patch.object(cli, "_engine_version", return_value="v"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "Server"), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "warm_page_cache", return_value=1.0), \
             mock.patch.object(cli, "run_candidate",
                               return_value=[dict(record)]) as mock_rc:
            rc = cli.main(argv)
        self.assertEqual(rc, 0)
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            header = json.loads(f.readline())
        self.assertEqual(header["bench"]["prompt_file"], path)
        kwargs = mock_rc.call_args[1]
        self.assertEqual(kwargs.get("prompt"), "CUSTOM BENCH PROMPT MARKER")


class TestPreflightWarmupPrompt(unittest.TestCase):
    """r22 (review round 3 item 2): the pre-flight warmup completion must
    fill the largest batch — a ~30-token prompt never triggers CUDA's
    large-batch working memory at ub=4096."""

    def _capture(self, extra_args):
        captured = []
        def fake_pf(engine_bin, model, port, base_flags, candidate, log_path,
                    sampling=None, warmup_prompt=None):
            captured.append(warmup_prompt)
            return {"candidate_id": candidate["id"], "load_ok": True,
                    "measured_vram_mb": 100, "baseline_vram_mb": 19,
                    "overhead_mb": 0, "error": None}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "8192",
                "--ctx", "4096", "--kv", "q8_0", "--out-dir", tmp.name,
                "--limit", "1", "--runs", "1", "--rounds", "1",
                "--cooldown", "0", "--no-warm", "--no-calibrate-bandwidth",
                ] + extra_args
        record = {"kind": "measure", "candidate_id": 1, "order": None,
                  "phase": "run", "run": 1, "ttft_ms": 1.0, "decode_tps": 2.0,
                  "prefill_tps": 3.0, "load_s": None, "vram_peak_mb": 100,
                  "clock_avg_mhz": 1000.0, "throttle": False, "error": None}
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc"), \
             mock.patch.object(cli, "_engine_version", return_value="v"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "_preflight_vram", side_effect=fake_pf), \
             mock.patch.object(cli, "Server"), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "warm_page_cache", return_value=1.0), \
             mock.patch.object(cli, "run_candidate",
                               return_value=[dict(record)]):
            rc = cli.main(argv)
        self.assertEqual(rc, 0)
        return captured

    def test_warmup_prompt_fills_max_ub(self):
        captured = self._capture(["--ub", "1024 4096"])
        self.assertTrue(captured)
        prompt = captured[0]
        self.assertIsNotNone(prompt)
        # ~4 chars/token: >= max_ub tokens means >= ~4*max_ub chars;
        # assert conservatively at 3x to allow tokenizer variance
        self.assertGreaterEqual(len(prompt), 4096 * 3)

    def test_warmup_prompt_uses_prefill_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt",
                                         delete=False) as f:
            f.write("PREFILL TEXT MARKER " * 100)
            path = f.name
        self.addCleanup(os.unlink, path)
        captured = self._capture(["--ub", "2048", "--prefill-file", path])
        self.assertEqual(captured[0], "PREFILL TEXT MARKER " * 100)
