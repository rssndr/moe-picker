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
        # r23: three-probe calibration — probe A (-cmoe) + probes at the
        # lowest and middle fitting k; the least-squares solve recovers
        # BOTH bandwidths and verifies itself via the residual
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
        model = _synthetic_model()
        # mock tps derived from chosen true bandwidths (X=20, Y=150 GB/s)
        # so the least-squares solve must recover them exactly
        from moe_pick.ceiling import active_bytes
        X_TRUE, Y_TRUE = 20.0, 150.0
        L = model["block_count"]

        def tps_for(k):
            a = active_bytes(model, {"ncmoe": k, "kv": "q8_0"}, seq_len=64)
            return 1.0 / (a["ram"] / (X_TRUE * 1e9)
                          + a["vram"] / (Y_TRUE * 1e9))

        # each probe server mock answers with the tps its own placement
        # flags imply (warmup + 3 measured runs, r23 median-of-3)
        servers = []

        def make_server(*args, **kwargs):
            m = mock.Mock()

            def start(flags, log_path):
                k = (L if "-cmoe" in flags
                     else int(flags[flags.index("-ncmoe") + 1]))
                m.probe_k = k
                m.complete.side_effect = [resp(tps_for(k))] * 4
                return 1.0
            m.start.side_effect = start
            servers.append(m)
            return m

        with mock.patch.object(cli, "load_model", return_value=model), \
             mock.patch.object(cli, "_engine_commit", return_value="abc123"), \
             mock.patch.object(cli, "_engine_version", return_value="v-test"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             mock.patch.object(cli, "warm_page_cache", return_value=1.0), \
             mock.patch.object(cli, "Server", side_effect=make_server), \
             mock.patch.object(cli, "ClockSampler"), \
             mock.patch.object(cli, "run_candidate", return_value=[dict(record)]):
            rc = cli.main(argv)
        self.assertEqual(rc, 0)
        # probe A (-cmoe, all experts on CPU) + lowest fitting k (0, all
        # on GPU) + middle fitting k (2) for the synthetic model (L=4,
        # fit_ks=[0,1,2,3] -> low=0, mid=2) under cap 100000; the bench
        # loop also constructs a Server but run_candidate is mocked, so
        # only count servers that were actually started
        started = [s for s in servers if s.start.called]
        self.assertEqual([s.probe_k for s in started], [L, 0, 2])
        starts = [s.start.call_args[0][0] for s in started]
        self.assertIn("-cmoe", starts[0])
        self.assertIn("-ngl", starts[0])
        self.assertNotIn("-nkvo", starts[0])
        self.assertIn("-ncmoe", starts[1])
        with open(os.path.join(tmp.name, "results.jsonl")) as f:
            records = [json.loads(l) for l in f if l.strip()]
        header = records[0]
        cal = header["bench"]["calibration"]
        self.assertEqual(cal["two_probe"], "solved")
        # the residual verifies the solve: exact mock data -> ~0 fit error
        self.assertAlmostEqual(cal["fit_error_pct"], 0.0, places=6)
        self.assertAlmostEqual(cal["probe_a"]["decode_tps"],
                               round(tps_for(L), 2), places=2)
        self.assertAlmostEqual(cal["probe_b"]["decode_tps"],
                               round(tps_for(0), 2), places=2)
        self.assertAlmostEqual(cal["probe_c"]["decode_tps"],
                               round(tps_for(2), 2), places=2)
        self.assertEqual(len(cal["probe_a"]["runs"]), 3)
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
                    sampling=None, **_kwargs):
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
                    sampling=None, **_kwargs):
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



class TestUsageSummary(unittest.TestCase):
    """v3 part 1 (r24): --usage-summary derives --ctx and --objective from
    an llmp usage-summary artifact; explicit flags always win; every
    derivation is recorded in the run header; the no-summary fallback is
    unchanged."""

    def setUp(self):
        patcher = mock.patch.object(cli, "_engine_supports_draft_cache_type",
                                    return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _write_summary(self, models):
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump({"v": 1, "window": {"start_ms": 1, "end_ms": 2},
                   "models": models}, f)
        f.close()
        self.addCleanup(os.unlink, f.name)
        return f.name

    def _entry(self, **kw):
        base = {"model": "sage", "requests": 10,
                "ctx_need_tokens": {"p50": 3000, "p90": 4000, "p99": 5000,
                                    "max": 6000, "source": "server"},
                "prefill_share": 0.1,
                "peak_parallel_conversations": 1,
                "peak_concurrent_requests": 2}
        base.update(kw)
        return base

    def _run(self, extra_args):
        from contextlib import redirect_stderr
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        argv = ["--model", "/fake/model.gguf", "--vram-cap", "8192",
                "--ub", "1024", "--kv", "q8_0", "--out-dir", tmp.name,
                "--fit-only"] + extra_args
        err = io.StringIO()
        with mock.patch.object(cli, "load_model",
                               return_value=_synthetic_model()), \
             mock.patch.object(cli, "_engine_commit", return_value="abc"), \
             mock.patch.object(cli, "_engine_version", return_value="v"), \
             mock.patch.object(cli, "_machine_snapshot", return_value=None), \
             redirect_stderr(err):
            rc = cli.main(argv)
        header = None
        results = os.path.join(tmp.name, "results.jsonl")
        if os.path.exists(results):
            with open(results) as f:
                header = json.loads(f.readline())
        report = ""
        rp = os.path.join(tmp.name, "report.md")
        if os.path.exists(rp):
            with open(rp) as f:
                report = f.read()
        return rc, header, err.getvalue(), report

    def test_derives_ctx_and_objective(self):
        path = self._write_summary([self._entry()])
        rc, header, err, report = self._run(["--usage-summary", path])
        self.assertEqual(rc, 0)
        # peak_concurrent_requests 2 -> -np 2; p90 = 4000 per request ->
        # 4096 per slot -> -c total 8192; prefill_share 0.1 -> decode
        self.assertEqual(header["np"], 2)
        self.assertEqual(header["np_source"], "llmp")
        self.assertEqual(header["slot_ctx"], 4096)
        self.assertEqual(header["ctx"], 8192)
        self.assertEqual(header["ctx_source"], "llmp")
        self.assertEqual(header["objective"], "decode")
        self.assertEqual(header["objective_source"], "llmp")
        us = header["usage_summary"]
        self.assertEqual(us["model"], "sage")
        self.assertEqual(us["np_derivation"]["derived"], 2)
        self.assertEqual(us["np_derivation"]["field"],
                         "peak_concurrent_requests")
        self.assertEqual(us["ctx_derivation"]["raw_tokens"], 4000)
        self.assertEqual(us["ctx_derivation"]["per_slot"], 4096)
        self.assertEqual(us["objective_derivation"]["derived"], "decode")
        self.assertIn("derived from usage summary", err)
        # a DERIVED decode is not labelled a guess
        self.assertIn("derived from llmp usage summary", report)
        self.assertNotIn("guess", report)

    def test_explicit_np_wins(self):
        path = self._write_summary([self._entry()])
        rc, header, err, report = self._run(
            ["--usage-summary", path, "--np", "3"])
        self.assertEqual(rc, 0)
        self.assertEqual(header["np"], 3)
        self.assertEqual(header["np_source"], "flag")
        # ctx still derived, now per_slot x 3
        self.assertEqual(header["ctx"], 4096 * 3)
        self.assertEqual(header["slot_ctx"], 4096)

    def test_explicit_ctx_with_np_warns_when_slots_truncate(self):
        # explicit --ctx 4096 with derived -np 2 -> 2048 per slot, but
        # the workload's p90 need is 4000 -> loud warning
        path = self._write_summary([self._entry()])
        rc, header, err, report = self._run(
            ["--usage-summary", path, "--ctx", "4096"])
        self.assertEqual(rc, 0)
        self.assertEqual(header["ctx"], 4096)
        self.assertEqual(header["ctx_source"], "flag")
        self.assertEqual(header["slot_ctx"], 2048)
        self.assertIn("warning", err)
        self.assertIn("raise --ctx", err)

    def test_np_default_without_summary(self):
        rc, header, err, report = self._run(["--ctx", "4096"])
        self.assertEqual(rc, 0)
        self.assertEqual(header["np"], 1)
        self.assertEqual(header["np_source"], "default")
        self.assertEqual(header["slot_ctx"], 4096)

    def test_np_invalid(self):
        rc, header, err, report = self._run(["--ctx", "4096", "--np", "0"])
        self.assertEqual(rc, 2)
        self.assertIn("--np must be >= 1", err)

    def test_np_from_conversations(self):
        # r26: --np-from conversations derives from
        # peak_parallel_conversations (5), not peak_concurrent_requests (2)
        path = self._write_summary([self._entry(
            peak_concurrent_requests=2, peak_parallel_conversations=5)])
        rc, header, err, report = self._run(
            ["--usage-summary", path, "--np-from", "conversations"])
        self.assertEqual(rc, 0)
        self.assertEqual(header["np"], 5)
        self.assertEqual(header["np_source"], "llmp")
        d = header["usage_summary"]["np_derivation"]
        self.assertEqual(d["field"], "peak_parallel_conversations")
        self.assertIn("estimate", d["caveat"])
        # the stderr message names the field actually used (r26 fix)
        self.assertIn("peak_parallel_conversations 5", err)
        self.assertNotIn("peak_concurrent_requests 2", err)
        # ctx derivation scales with the resolved np
        self.assertEqual(header["ctx"], 4096 * 5)
        self.assertEqual(header["slot_ctx"], 4096)

    def test_np_from_without_summary_notes(self):
        rc, header, err, report = self._run(
            ["--ctx", "4096", "--np-from", "conversations"])
        self.assertEqual(rc, 0)
        self.assertEqual(header["np"], 1)
        self.assertEqual(header["np_source"], "default")
        self.assertIn("no effect without --usage-summary", err)

    def test_slot_ctx_exceeding_training_context_warns(self):
        # r26: synthetic model context_length = 32768; --ctx 65536 with
        # np 1 -> per-slot 65536 > 32768 -> loud warning + header record
        rc, header, err, report = self._run(["--ctx", "65536"])
        self.assertEqual(rc, 0)
        self.assertEqual(header["slot_ctx"], 65536)
        self.assertEqual(header["slot_ctx_capped_at"], 32768)
        self.assertEqual(header["model"]["context_length"], 32768)
        self.assertIn("training context", err)
        self.assertIn("truncate", err)

    def test_no_cap_warning_within_training_context(self):
        rc, header, err, report = self._run(["--ctx", "32768"])
        self.assertEqual(rc, 0)
        self.assertIsNone(header["slot_ctx_capped_at"])
        self.assertNotIn("training context", err)

    def test_derived_ctx_exceeding_training_context_warns(self):
        # the cap check covers the derived path too: p90 40000 ->
        # per-slot 40960 > 32768
        path = self._write_summary([self._entry(
            ctx_need_tokens={"p50": 40000, "p90": 40000, "p99": 40000,
                             "max": 40000, "source": "server"},
            peak_concurrent_requests=1)])
        rc, header, err, report = self._run(["--usage-summary", path])
        self.assertEqual(rc, 0)
        self.assertEqual(header["slot_ctx"], 40960)
        self.assertEqual(header["slot_ctx_capped_at"], 32768)
        self.assertIn("training context", err)

    def test_explicit_ctx_wins(self):
        path = self._write_summary([self._entry()])
        rc, header, err, report = self._run(
            ["--usage-summary", path, "--ctx", "8192"])
        self.assertEqual(rc, 0)
        self.assertEqual(header["ctx"], 8192)
        self.assertEqual(header["ctx_source"], "flag")
        self.assertIsNotNone(header["usage_summary"])  # still recorded

    def test_explicit_objective_wins(self):
        path = self._write_summary([self._entry(prefill_share=0.9)])
        rc, header, err, report = self._run(
            ["--usage-summary", path, "--ctx", "4096", "--objective", "load"])
        self.assertEqual(rc, 0)
        self.assertEqual(header["objective"], "load")
        self.assertEqual(header["objective_source"], "flag")

    def test_ctx_required_without_summary(self):
        rc, header, err, report = self._run([])
        self.assertEqual(rc, 2)
        self.assertIn("--ctx is required", err)

    def test_multiple_models_require_usage_model(self):
        path = self._write_summary([self._entry(model="a"),
                                    self._entry(model="b")])
        rc, header, err, report = self._run(["--usage-summary", path])
        self.assertEqual(rc, 2)
        self.assertIn("--usage-model", err)

    def test_usage_model_selects(self):
        path = self._write_summary([self._entry(model="a"),
                                    self._entry(model="b", prefill_share=0.3,
                                                peak_concurrent_requests=1)])
        rc, header, err, report = self._run(
            ["--usage-summary", path, "--usage-model", "b"])
        self.assertEqual(rc, 0)
        self.assertEqual(header["usage_summary"]["model"], "b")
        self.assertEqual(header["objective"], "balanced")

    def test_derived_prefill_needs_prefill_file(self):
        path = self._write_summary([self._entry(prefill_share=0.9)])
        rc, header, err, report = self._run(["--usage-summary", path])
        self.assertEqual(rc, 2)
        self.assertIn("--prefill-file", err)

    def test_derived_prefill_with_prefill_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt",
                                         delete=False) as f:
            f.write("long prefill probe text " * 100)
            pf = f.name
        self.addCleanup(os.unlink, pf)
        path = self._write_summary([self._entry(prefill_share=0.9)])
        rc, header, err, report = self._run(
            ["--usage-summary", path, "--prefill-file", pf])
        self.assertEqual(rc, 0)
        self.assertEqual(header["objective"], "prefill")
        self.assertEqual(header["objective_source"], "llmp")

    def test_default_objective_still_labelled_guess(self):
        rc, header, err, report = self._run(["--ctx", "4096"])
        self.assertEqual(rc, 0)
        self.assertEqual(header["objective_source"], "default")
        self.assertIsNone(header["usage_summary"])
        self.assertIn("guess", report)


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
        # r23: warmup + 3 measured runs per probe (median-of-3)
        mock_server.complete.side_effect = [resp] * 4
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

    def test_fit_error_skips_ceiling(self):
        # r23: calibration fit error > 5% -> skip with the reason
        fake = (18.0, {"decode_tps": 30.0, "bw_ram_gbs": 18.0,
                       "fit_error_pct": 7.5,
                       "two_probe": "unverified solve (fit error 7.5%)"})
        rc, out_dir, err = self._run(
            [], calibrate_mock={"return_value": fake}, bench=True)
        self.assertEqual(rc, 0)
        self.assertIn("ceiling annotations skipped", err)
        self.assertIn("fit error 7.5%", err)

    def test_bw_vram_flag_keeps_single_probe(self):
        # r23: an explicit --bw-vram keeps the r21/r22 single-probe
        # additive correction — no extra probes are requested; without
        # the flag the extra probes ARE requested
        fake = (18.0, {"decode_tps": 30.0, "bw_ram_gbs": 18.0,
                       "bw_correction": "additive (BW_vram=150 GB/s)"})
        with mock.patch.object(cli, "calibrate_bw_ram",
                               return_value=fake) as m:
            rc, out_dir, err = self._run(["--bw-vram", "150"], bench=True)
        self.assertEqual(rc, 0)
        self.assertIsNone(m.call_args[1]["probe_b_ncmoe"])
        fake_solved = (20.0, {"two_probe": "solved", "fit_error_pct": 0.5,
                              "bw_vram_gbs_measured": 150.0,
                              "probe_a": {"decode_tps": 30.0}})
        with mock.patch.object(cli, "calibrate_bw_ram",
                               return_value=fake_solved) as m2:
            rc, out_dir, err = self._run([], bench=True)
        self.assertEqual(rc, 0)
        self.assertTrue(m2.call_args[1]["probe_b_ncmoe"])


class TestTwoProbeFallback(unittest.TestCase):
    """r22: probe B load failure falls back to the single-probe path."""

    def test_probe_b_failure_falls_back(self):
        from moe_pick.bench import BenchError
        model = _synthetic_model()
        mock_server = mock.Mock()
        mock_server.start.side_effect = [1.0, BenchError("OOM at load"),
                                         BenchError("OOM again")]
        resp = {"timings": {"predicted_per_second": 5.0}}
        # probe A only: warmup + 3 measured (r23); failed probes never
        # reach complete()
        mock_server.complete.side_effect = [resp] * 4
        with mock.patch.object(cli, "Server", return_value=mock_server):
            bw, info = cli.calibrate_bw_ram(
                "/fake/bin", model, 8181, ["-c", "4096"], "q8_0", 64,
                "/tmp/x.log", probe_b_ncmoe=[0, 1])
        self.assertIn("single-probe fallback", info["two_probe"])
        self.assertEqual(len(info["probe_failures"]), 2)
        self.assertIn("k=0", info["probe_failures"][0])
        self.assertIn("k=1", info["probe_failures"][1])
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
        # probe A warmup+3, probe B (k=1) warmup+3 (r23 median-of-3)
        mock_server.complete.side_effect = [resp] * 8
        with mock.patch.object(cli, "Server", return_value=mock_server):
            bw, info = cli.calibrate_bw_ram(
                "/fake/bin", model, 8181, ["-c", "4096"], "q8_0", 64,
                "/tmp/x.log", probe_b_ncmoe=[0, 1])
        # k=1 loaded -> 2 probes -> the exact 2-point solve is
        # UNVERIFIABLE (r23): recorded but the result falls back to the
        # single-probe path; probe_b must record k=1, not k=0
        self.assertEqual(info.get("probe_b", {}).get("config"), "-ncmoe 1")
        self.assertNotEqual(info.get("two_probe"), "solved")
        implied = info["active_ram_bytes"] * 5.0 / 1e9
        self.assertAlmostEqual(bw, implied, places=9)
        self.assertEqual(info["bw_correction"], "none (no BW_vram)")


class TestThreeProbeSolve(unittest.TestCase):
    """r23 (review round 4 item 1): each probe is the MEDIAN of 3 measured
    runs, and a third probe at middle k lets the least-squares solve be
    VERIFIED by its residual — an inconsistent probe set must fail
    verification and fall back, and a 2-probe exact solve is recorded as
    unverified (fits noise exactly, cannot be checked)."""

    def _make_server_factory(self, model, tps_by_k):
        """Server factory: each probe mock answers with tps_by_k[k] for
        its own placement flags (warmup + 3 measured runs)."""
        L = model["block_count"]
        servers = []

        def make_server(*args, **kwargs):
            m = mock.Mock()

            def start(flags, log_path):
                k = (L if "-cmoe" in flags
                     else int(flags[flags.index("-ncmoe") + 1]))
                m.probe_k = k
                resp = {"timings": {"predicted_per_second": tps_by_k[k]}}
                m.complete.side_effect = [resp] * 4
                return 1.0
            m.start.side_effect = start
            servers.append(m)
            return m
        return make_server, servers

    def test_median_of_three_runs(self):
        # runs [10, 30, 20] -> median 20 (not the mean 20.0 vs 26.7)
        model = _synthetic_model()
        mock_server = mock.Mock()
        mock_server.start.return_value = 1.0
        resps = [{"timings": {"predicted_per_second": t}}
                 for t in (99.0, 10.0, 30.0, 20.0)]  # warmup + 3 runs
        mock_server.complete.side_effect = resps
        with mock.patch.object(cli, "Server", return_value=mock_server):
            probe = cli._run_bw_probe(
                "/fake/bin", model, 8181, ["-c", "4096"], "q8_0", 64,
                "/tmp/x.log", ["-cmoe"], model["block_count"], [], False,
                None)
        self.assertEqual(probe["tps"], 20.0)
        self.assertEqual(probe["runs"], [10.0, 30.0, 20.0])

    def test_consistent_probes_solve_and_verify(self):
        # 3 probes consistent with X=20, Y=150 -> solved, fit error ~0
        from moe_pick.ceiling import active_bytes
        model = _synthetic_model()
        L = model["block_count"]
        X_TRUE, Y_TRUE = 20.0, 150.0

        def tps_for(k):
            a = active_bytes(model, {"ncmoe": k, "kv": "q8_0"}, seq_len=64)
            return 1.0 / (a["ram"] / (X_TRUE * 1e9)
                          + a["vram"] / (Y_TRUE * 1e9))

        make_server, servers = self._make_server_factory(
            model, {L: tps_for(L), 0: tps_for(0), 2: tps_for(2)})
        with mock.patch.object(cli, "Server", side_effect=make_server):
            bw, info = cli.calibrate_bw_ram(
                "/fake/bin", model, 8181, ["-c", "4096"], "q8_0", 64,
                "/tmp/x.log", probe_b_ncmoe=[0, 2])
        self.assertEqual([s.probe_k for s in servers], [L, 0, 2])
        self.assertEqual(info["two_probe"], "solved")
        self.assertAlmostEqual(info["fit_error_pct"], 0.0, places=6)
        self.assertAlmostEqual(bw, X_TRUE, places=6)
        self.assertAlmostEqual(info["bw_vram_gbs_measured"], Y_TRUE, places=6)
        self.assertEqual(info["bw_correction"],
                         "three-probe least-squares solve")

    def test_inconsistent_probes_fail_verification(self):
        # probe C wildly off the additive model -> fit error > 5% ->
        # solve rejected, fit error recorded, single-probe fallback
        from moe_pick.ceiling import active_bytes
        model = _synthetic_model()
        L = model["block_count"]
        X_TRUE, Y_TRUE = 20.0, 150.0

        def tps_for(k):
            a = active_bytes(model, {"ncmoe": k, "kv": "q8_0"}, seq_len=64)
            return 1.0 / (a["ram"] / (X_TRUE * 1e9)
                          + a["vram"] / (Y_TRUE * 1e9))

        make_server, servers = self._make_server_factory(
            model, {L: tps_for(L), 0: tps_for(0), 2: tps_for(2) * 3.0})
        with mock.patch.object(cli, "Server", side_effect=make_server):
            bw, info = cli.calibrate_bw_ram(
                "/fake/bin", model, 8181, ["-c", "4096"], "q8_0", 64,
                "/tmp/x.log", probe_b_ncmoe=[0, 2])
        self.assertEqual([s.probe_k for s in servers], [L, 0, 2])
        self.assertNotEqual(info.get("two_probe"), "solved")
        self.assertIsNotNone(info.get("fit_error_pct"))
        self.assertGreater(info["fit_error_pct"], 5.0)
        # falls back to the single-probe implied value (no BW_vram given)
        implied = info["active_ram_bytes"] * tps_for(L) / 1e9
        self.assertAlmostEqual(bw, implied, places=6)
        self.assertEqual(info["bw_correction"], "none (no BW_vram)")

    def test_two_probe_exact_solve_is_unverified(self):
        # only 2 probes load -> exact solve fits noise exactly, so it is
        # recorded as unverified and NOT returned (r23)
        from moe_pick.ceiling import active_bytes
        model = _synthetic_model()
        L = model["block_count"]
        X_TRUE, Y_TRUE = 20.0, 150.0

        def tps_for(k):
            a = active_bytes(model, {"ncmoe": k, "kv": "q8_0"}, seq_len=64)
            return 1.0 / (a["ram"] / (X_TRUE * 1e9)
                          + a["vram"] / (Y_TRUE * 1e9))

        make_server, servers = self._make_server_factory(
            model, {L: tps_for(L), 0: tps_for(0)})
        with mock.patch.object(cli, "Server", side_effect=make_server):
            bw, info = cli.calibrate_bw_ram(
                "/fake/bin", model, 8181, ["-c", "4096"], "q8_0", 64,
                "/tmp/x.log", probe_b_ncmoe=[0])
        self.assertEqual([s.probe_k for s in servers], [L, 0])
        self.assertEqual(info["two_probe"], "exact-2pt-unverified")
        # the exact solve recovered the true values but is not trusted
        self.assertAlmostEqual(info["two_point_solve"]["bw_ram_gbs"],
                               X_TRUE, places=1)
        self.assertAlmostEqual(info["two_point_solve"]["bw_vram_gbs"],
                               Y_TRUE, places=1)
        # returned value is the single-probe implied fallback
        implied = info["active_ram_bytes"] * tps_for(L) / 1e9
        self.assertAlmostEqual(bw, implied, places=6)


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
    """r22/r23 (review round 3 item 2 + round 4 item 2): the pre-flight
    warmup completion must fill the largest batch — the prompt is sized
    in TOKENS via /tokenize inside _preflight_vram, not guessed from
    character counts (the r22 guess could fall short of max(ub))."""

    def _capture(self, extra_args):
        captured = []
        def fake_pf(engine_bin, model, port, base_flags, candidate, log_path,
                    sampling=None, warmup_base=None, min_warmup_tokens=0,
                    max_warmup_tokens=0):
            captured.append({"base": warmup_base,
                             "min_tokens": min_warmup_tokens,
                             "max_tokens": max_warmup_tokens})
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

    def test_warmup_base_and_token_bounds_passed(self):
        captured = self._capture(["--ub", "1024 4096"])
        self.assertTrue(captured)
        c = captured[0]
        self.assertEqual(c["base"], cli.BENCH_PROMPT)
        # ctx 4096, max_ub 4096: min = min(4096, 4096-128) = 3968,
        # max = 4096-64 — the warmup itself must fit the context
        self.assertEqual(c["min_tokens"], 3968)
        self.assertEqual(c["max_tokens"], 4096 - 64)

    def test_warmup_uses_prefill_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt",
                                         delete=False) as f:
            f.write("PREFILL TEXT MARKER " * 100)
            path = f.name
        self.addCleanup(os.unlink, path)
        captured = self._capture(["--ub", "2048", "--prefill-file", path])
        self.assertEqual(captured[0]["base"], "PREFILL TEXT MARKER " * 100)


class TestBatchFillingPrompt(unittest.TestCase):
    """r23 (review round 4 item 2): _batch_filling_prompt sizes the
    warmup prompt in TOKENS via the server's /tokenize endpoint."""

    class _FakeServer:
        def __init__(self, chars_per_token=4.0, fail=False):
            self.chars_per_token = chars_per_token
            self.fail = fail

        def tokenize(self, text):
            if self.fail:
                from moe_pick.bench import BenchError
                raise BenchError("no /tokenize endpoint")
            return max(1, int(len(text) / self.chars_per_token))

    def test_base_already_large_enough(self):
        srv = self._FakeServer()
        base = "x" * 400  # 100 tokens at 4 chars/token
        prompt, info = cli._batch_filling_prompt(srv, base, 50)
        self.assertEqual(prompt, base)
        self.assertEqual(info["source"], "tokenize")
        self.assertEqual(info["tokens"], 100)

    def test_extends_to_min_tokens(self):
        srv = self._FakeServer()
        base = "x" * 40  # 10 tokens
        prompt, info = cli._batch_filling_prompt(srv, base, 100)
        self.assertEqual(info["source"], "tokenize")
        self.assertGreaterEqual(info["tokens"], 100)
        # the prompt is an exact repetition of base
        self.assertEqual(prompt, base * (len(prompt) // len(base)))

    def test_respects_max_tokens_cap(self):
        srv = self._FakeServer()
        base = "x" * 40  # 10 tokens
        # min 100 unreachable under max 55: doubling 10->20->40, then
        # 80 > 55 so single-copy top-ups 50, 60 > 55 -> stop at 50
        prompt, info = cli._batch_filling_prompt(srv, base, 100,
                                                 max_tokens=55)
        self.assertEqual(info["source"], "tokenize")
        self.assertLessEqual(info["tokens"], 55)
        self.assertGreater(info["tokens"], 40)

    def test_char_heuristic_fallback_without_tokenize(self):
        srv = self._FakeServer(fail=True)
        base = "x" * 40
        prompt, info = cli._batch_filling_prompt(srv, base, 100)
        self.assertEqual(info["source"], "char-heuristic (no /tokenize)")
        self.assertIn("tokenize_error", info)
        self.assertGreaterEqual(len(prompt), 4 * 100)

    def test_min_tokens_zero_returns_base(self):
        srv = self._FakeServer()
        prompt, info = cli._batch_filling_prompt(srv, "abc", 0)
        self.assertEqual(prompt, "abc")
        self.assertEqual(info["source"], "base-alone")

    def test_empty_base_falls_back_to_bench_prompt(self):
        # r23 follow-up (review): an empty --prompt-file tokenizes to 0
        # tokens and doubling it would loop forever — fall back to
        # BENCH_PROMPT, recorded (terminates; would hang before the fix)
        srv = self._FakeServer()
        prompt, info = cli._batch_filling_prompt(srv, "", 10)
        self.assertEqual(prompt, cli.BENCH_PROMPT)
        self.assertTrue(info["empty_base_fallback"])
        self.assertEqual(info["source"], "tokenize")

    def test_empty_base_with_tokenize_failure_terminates(self):
        # empty base AND no /tokenize: the char-heuristic loop must
        # also terminate (base is replaced before the fallback)
        srv = self._FakeServer(fail=True)
        prompt, info = cli._batch_filling_prompt(srv, "", 10)
        self.assertTrue(info["empty_base_fallback"])
        self.assertEqual(info["source"], "char-heuristic (no /tokenize)")
        self.assertGreaterEqual(len(prompt), 4 * 10)

    def test_stalled_token_count_terminates(self):
        # a base that tokenizes to 0 (or any count that stops growing)
        # must break the growth loop, not spin forever
        class _ZeroServer:
            def tokenize(self, text):
                return 0
        prompt, info = cli._batch_filling_prompt(_ZeroServer(), "x" * 40, 100)
        self.assertEqual(prompt, "x" * 40)
        self.assertEqual(info["source"], "tokenize")
        self.assertEqual(info["tokens"], 0)
