"""Task C tests — bench protocol. stdlib unittest only; subprocess and urllib
are mocked (no real server or GPU needed).

Fixtures are shaped like the REAL llama-server responses verified in the local
llama.cpp checkout (tools/server/server-task.cpp response builders,
server-common.cpp server_slot_stats::to_json()) and like the live nvidia-smi
output captured on the bench machine (see src/moe_pick/bench.py module
docstring for the verification trail).
"""

import itertools
import json
import os
import sys
import tempfile
import time
import unittest
import urllib.error
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))

from moe_pick import bench
from moe_pick.bench import (BenchError, ClockSampler, Server, make_order,
                            parse_timings, run_candidate)


# ---------------------------------------------------------------------------
# Fixtures shaped like real engine output (verified, see bench.py docstring)
# ---------------------------------------------------------------------------

# Legacy POST /completion response (tools/server/server-task.cpp:346-364) with
# the server_slot_stats timings object (server-common.cpp:148-168).
COMPLETION_RESPONSE = {
    "index": 0,
    "content": " the river report notes",
    "tokens": [1, 2, 3],
    "id_slot": 0,
    "stop": True,
    "model": "test-model",
    "tokens_predicted": 128,
    "tokens_evaluated": 2048,
    "generation_settings": {"n_predict": 128, "temperature": 0},
    "prompt": "the river report notes",
    "has_new_line": False,
    "truncated": False,
    "stop_type": "EOS",
    "stopping_word": "",
    "tokens_cached": 0,
    "timings": {
        "cache_n": 0,
        "prompt_n": 2048,
        "prompt_ms": 5000.0,
        "prompt_per_token_ms": 2.44140625,
        "prompt_per_second": 409.6,
        "predicted_n": 128,
        "predicted_ms": 500.0,
        "predicted_per_token_ms": 3.937007874015748,
        "predicted_per_second": 254.0,
    },
}

# Long-prompt prefill probe response (n_predict=1): ~15k-token prompt processed
# in 1 s, single free token (predicted_per_second = 0, predicted_ms ~ 1 ms).
PREFILL_RESPONSE = {
    "index": 0,
    "content": " done",
    "tokens": [4],
    "id_slot": 0,
    "stop": True,
    "model": "test-model",
    "tokens_predicted": 1,
    "tokens_evaluated": 15000,
    "generation_settings": {"n_predict": 1, "temperature": 0},
    "prompt": "long prefill prompt ...",
    "has_new_line": False,
    "truncated": False,
    "stop_type": "EOS",
    "stopping_word": "",
    "tokens_cached": 0,
    "timings": {
        "cache_n": 0,
        "prompt_n": 15000,
        "prompt_ms": 1000.0,
        "prompt_per_token_ms": 0.0666666667,
        "prompt_per_second": 15000.0,
        "predicted_n": 1,
        "predicted_ms": 1.0,
        "predicted_per_token_ms": 0.0,
        "predicted_per_second": 0.0,
    },
}

# OAI-compat POST /v1/completions response (server-task.cpp:395-413): same
# top-level "timings", plus choices/usage.
OAI_COMPLETION_RESPONSE = {
    "choices": [{"text": " the river report notes", "index": 0,
                 "logprobs": None, "finish_reason": "stop"}],
    "created": 1700000000,
    "model": "test-model",
    "system_fingerprint": "abc123",
    "object": "text_completion",
    "usage": {"completion_tokens": 128, "prompt_tokens": 2048,
              "total_tokens": 2176,
              "prompt_tokens_details": {"cached_tokens": 0}},
    "id": "chatcmpl-test",
    "timings": COMPLETION_RESPONSE["timings"],
}

# Live capture: nvidia-smi -i 0 -q -d PERFORMANCE (driver 610.57.04), GPU idle.
NVIDIA_SMI_PERFORMANCE_IDLE = """
==============NVSMI LOG==============

Timestamp                                              : Thu Dec 24 18:56:46 2026
Driver Version                                         : 610.57.04
CUDA Version                                           : 13.3

Attached GPUs                                          : 1
GPU 00000000:01:00.0
    Performance State                                  : P8
    Clocks Event Reasons
        Idle                                           : Active
        Applications Clocks Setting                    : Not Active
        SW Power Cap                                   : Not Active
        HW Slowdown                                    : Not Active
            HW Thermal Slowdown                        : Not Active
            HW Power Brake Slowdown                    : Not Active
        Sync Boost                                     : Not Active
        SW Thermal Slowdown                            : Not Active
        Display Clock Setting                          : Not Active
    Clocks Event Reasons Counters
        SW Power Capping                               : 2110761960 us
        Sync Boost                                     : 0 us
        SW Thermal Slowdown                            : 2110729980 us
        HW Thermal Slowdown                            : 0 us
        HW Power Braking                               : 79697 us
    Sparse Operation Mode                              : N/A
"""

# Same shape with thermal throttling active (synthetic variant of the capture).
NVIDIA_SMI_PERFORMANCE_THROTTLED = NVIDIA_SMI_PERFORMANCE_IDLE.replace(
    "        Idle                                           : Active",
    "        Idle                                           : Not Active").replace(
    "        HW Slowdown                                    : Not Active",
    "        HW Slowdown                                    : Active").replace(
    "            HW Thermal Slowdown                        : Not Active",
    "            HW Thermal Slowdown                        : Active").replace(
    "        SW Thermal Slowdown                            : Not Active",
    "        SW Thermal Slowdown                            : Active")

# Live capture: nvidia-smi -i 0 --query-gpu=clocks.sm,memory.used
# --format=csv,noheader,nounits
NVIDIA_SMI_QUERY = "210, 672\n"


def fake_response(obj, status=200):
    """A urllib response stand-in: context manager with .status/.read()."""
    resp = mock.MagicMock(name="http_response")
    resp.status = status
    resp.read.return_value = json.dumps(obj).encode("utf-8")
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def adjacent_repeats(order):
    return sum(1 for a, b in zip(order, order[1:]) if a == b)


def mock_server(response=COMPLETION_RESPONSE, load_s=41.2):
    server = mock.Mock(spec=Server)
    server.start.return_value = load_s
    server.complete.return_value = response
    server.stop.return_value = None
    return server


def mock_sampler(stats=None, unavailable_reason=None):
    sampler = mock.Mock()
    sampler.stop.return_value = stats or {
        "clock_avg_mhz": 1305.0, "vram_peak_mb": 7412,
        "throttle": False, "samples": 5}
    sampler.unavailable_reason = unavailable_reason
    return sampler


# ---------------------------------------------------------------------------
# Server lifecycle
# ---------------------------------------------------------------------------

class TestServerStart(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log_path = os.path.join(self.tmp.name, "server.log")

    def test_start_success_polls_health_and_returns_load_s(self):
        proc = mock.MagicMock()
        proc.poll.return_value = None
        with mock.patch("subprocess.Popen", return_value=proc) as popen, \
             mock.patch("urllib.request.urlopen",
                        return_value=fake_response({"status": "ok"})) as urlopen:
            server = Server("/fake/bin", "/models/m.gguf", port=8181,
                            base_flags=["-c", "32764"])
            load_s = server.start(["-ngl", "99", "-ncmoe", "24"], self.log_path)
            server.stop()
        self.assertIsInstance(load_s, float)
        self.assertGreaterEqual(load_s, 0.0)
        # command line: binary, -m model, --port, base flags, candidate flags
        cmd = popen.call_args[0][0]
        self.assertEqual(cmd, ["/fake/bin", "-m", "/models/m.gguf", "--port",
                               "8181", "-c", "32764", "-ngl", "99", "-ncmoe",
                               "24"])
        self.assertEqual(popen.call_args.kwargs["stderr"], bench.subprocess.STDOUT)
        # health polled on the fixed port (props identity check follows)
        urls = [c[0][0] for c in urlopen.call_args_list]
        self.assertIn("http://127.0.0.1:8181/health", urls)

    def test_start_port_in_use_raises(self):
        # r18: a foreign server on the port must not be benchmarked
        import socket as sock_mod
        blocker = sock_mod.socket(sock_mod.AF_INET, sock_mod.SOCK_STREAM)
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        self.addCleanup(blocker.close)
        port = blocker.getsockname()[1]
        proc = mock.MagicMock()
        proc.poll.return_value = None
        with mock.patch("subprocess.Popen", return_value=proc) as popen:
            server = Server("/fake/bin", "/models/m.gguf", port=port)
            with self.assertRaises(bench.BenchError) as ctx:
                server.start([], self.log_path)
        self.assertIn("already in use", str(ctx.exception))
        popen.assert_not_called()  # never spawned

    def test_start_foreign_server_identity_mismatch_raises(self):
        # r18: /health answers but /props shows a different model
        def fake_urlopen(url, timeout=None):
            if url.endswith("/health"):
                return fake_response({"status": "ok"})
            return fake_response({"model_path": "/models/OTHER.gguf"})
        proc = mock.MagicMock()
        proc.poll.return_value = None
        with mock.patch("subprocess.Popen", return_value=proc), \
             mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            server = Server("/fake/bin", "/models/m.gguf", port=8181)
            with self.assertRaises(bench.BenchError) as ctx:
                server.start([], self.log_path)
        self.assertIn("different model", str(ctx.exception))
        proc.terminate.assert_called()  # foreign server stopped

    def test_start_identity_match_ok(self):
        def fake_urlopen(url, timeout=None):
            if url.endswith("/health"):
                return fake_response({"status": "ok"})
            return fake_response({"model_path": "/models/m.gguf"})
        proc = mock.MagicMock()
        proc.poll.return_value = None
        with mock.patch("subprocess.Popen", return_value=proc), \
             mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            server = Server("/fake/bin", "/models/m.gguf", port=8181)
            load_s = server.start([], self.log_path)
            server.stop()
        self.assertIsInstance(load_s, float)

    def test_engine_bin_directory_is_joined_with_llama_server(self):
        with tempfile.TemporaryDirectory() as bindir:
            proc = mock.MagicMock()
            proc.poll.return_value = None
            with mock.patch("subprocess.Popen", return_value=proc) as popen, \
                 mock.patch("urllib.request.urlopen",
                            return_value=fake_response({"status": "ok"})):
                server = Server(bindir, "/models/m.gguf")
                server.start([], self.log_path)
                server.stop()
            self.assertEqual(popen.call_args[0][0][0],
                             os.path.join(bindir, "llama-server"))

    def test_start_early_exit_raises_bench_error(self):
        proc = mock.MagicMock()
        proc.poll.return_value = 1  # process already dead
        with mock.patch("subprocess.Popen", return_value=proc), \
             mock.patch("urllib.request.urlopen",
                        return_value=fake_response({"status": "ok"})):
            server = Server("/fake/bin", "/models/m.gguf")
            with self.assertRaises(BenchError) as cm:
                server.start(["-ngl", "99"], self.log_path)
        self.assertIn("exited early", str(cm.exception))
        proc.wait.assert_called()  # cleaned up on failure

    def test_start_timeout_raises_bench_error(self):
        proc = mock.MagicMock()
        proc.poll.return_value = None  # stays alive but never healthy
        with mock.patch("subprocess.Popen", return_value=proc), \
             mock.patch("urllib.request.urlopen",
                        side_effect=urllib.error.URLError("refused")) as urlopen:
            server = Server("/fake/bin", "/models/m.gguf")
            with self.assertRaises(BenchError) as cm:
                server.start(["-ngl", "99"], self.log_path,
                             timeout_s=0, poll_s=0.01)
        self.assertIn("did not answer /health", str(cm.exception))
        self.assertGreaterEqual(urlopen.call_count, 1)  # health was polled
        proc.terminate.assert_called()  # killed on failure

    def test_start_spawn_failure_raises_bench_error(self):
        with mock.patch("subprocess.Popen",
                        side_effect=FileNotFoundError("no such file")):
            server = Server("/fake/bin", "/models/m.gguf")
            with self.assertRaises(BenchError) as cm:
                server.start([], self.log_path)
        self.assertIn("failed to spawn", str(cm.exception))

    def test_start_unwritable_log_raises_bench_error(self):
        with mock.patch("subprocess.Popen") as popen:
            server = Server("/fake/bin", "/models/m.gguf")
            with self.assertRaises(BenchError) as cm:
                server.start([], os.path.join(self.tmp.name, "no-such-dir",
                                              "server.log"))
        self.assertIn("cannot open server log", str(cm.exception))
        popen.assert_not_called()

    def test_stop_is_idempotent(self):
        server = Server("/fake/bin", "/models/m.gguf")
        server.stop()  # never started: no-op, must not raise
        server.stop()


class TestServerHTTP(unittest.TestCase):

    def test_props_returns_parsed_json(self):
        server = Server("/fake/bin", "/models/m.gguf", port=9999)
        payload = {"model_path": "/models/m.gguf", "build_info": "abc123",
                   "total_slots": 1}
        with mock.patch("urllib.request.urlopen",
                        return_value=fake_response(payload)) as urlopen:
            props = server.props()
        self.assertEqual(props, payload)
        self.assertEqual(urlopen.call_args[0][0],
                         "http://127.0.0.1:9999/props")

    def test_props_failure_raises_bench_error(self):
        server = Server("/fake/bin", "/models/m.gguf")
        with mock.patch("urllib.request.urlopen",
                        side_effect=urllib.error.URLError("down")):
            with self.assertRaises(BenchError):
                server.props()

    def test_complete_posts_verified_payload_and_parses_response(self):
        server = Server("/fake/bin", "/models/m.gguf", port=8181)
        with mock.patch("urllib.request.urlopen",
                        return_value=fake_response(COMPLETION_RESPONSE)) as urlopen:
            resp = server.complete("hello world", n_predict=32)
        self.assertEqual(resp, COMPLETION_RESPONSE)
        req = urlopen.call_args[0][0]
        self.assertEqual(req.full_url, "http://127.0.0.1:8181/completion")
        self.assertEqual(json.loads(req.data.decode()),
                         {"prompt": "hello world", "n_predict": 32,
                          "cache_prompt": False, "temperature": 0,
                          "ignore_eos": True})

    def test_complete_applies_sampling_dict(self):
        # r20 (review point 6): the sampling protocol is part of the
        # payload — realistic sampling is the default since temp 0
        # inflated spec-decode speedups
        server = Server("/fake/bin", "/models/m.gguf", port=8181,
                        sampling={"temperature": 1.0, "top_p": 0.95,
                                  "top_k": 20})
        with mock.patch("urllib.request.urlopen",
                        return_value=fake_response(COMPLETION_RESPONSE)) as urlopen:
            server.complete("hello world", n_predict=32)
        req = urlopen.call_args[0][0]
        self.assertEqual(json.loads(req.data.decode()),
                         {"prompt": "hello world", "n_predict": 32,
                          "cache_prompt": False, "ignore_eos": True,
                          "temperature": 1.0, "top_p": 0.95, "top_k": 20})

    def test_complete_payload_includes_seed(self):
        # r22 review item 3: a fixed seed makes sampled runs deterministic
        server = Server("/fake/bin", "/models/m.gguf", port=8181,
                        sampling={"temperature": 1.0, "top_p": 0.95,
                                  "top_k": 20, "seed": 42})
        with mock.patch("urllib.request.urlopen",
                        return_value=fake_response(COMPLETION_RESPONSE)) as urlopen:
            server.complete("hello", n_predict=32)
        payload = json.loads(urlopen.call_args[0][0].data.decode())
        self.assertEqual(payload["seed"], 42)
        self.assertEqual(payload["temperature"], 1.0)

    def test_complete_http_error_raises_bench_error(self):
        import io
        server = Server("/fake/bin", "/models/m.gguf")
        err = urllib.error.HTTPError("http://x/completion", 500, "boom", {},
                                     io.BytesIO(b'{"error": "boom"}'))
        self.addCleanup(err.close)
        with mock.patch("urllib.request.urlopen", side_effect=err):
            with self.assertRaises(BenchError):
                server.complete("hello")


# ---------------------------------------------------------------------------
# parse_timings
# ---------------------------------------------------------------------------

class TestParseTimings(unittest.TestCase):

    def test_legacy_completion_fixture(self):
        t = parse_timings(COMPLETION_RESPONSE)
        self.assertEqual(t["cache_n"], 0)
        self.assertEqual(t["prompt_n"], 2048)
        self.assertEqual(t["prompt_ms"], 5000.0)
        self.assertEqual(t["prompt_per_token_ms"], 2.44140625)
        self.assertEqual(t["prompt_per_second"], 409.6)
        self.assertEqual(t["predicted_n"], 128)
        self.assertEqual(t["predicted_ms"], 500.0)
        self.assertEqual(t["predicted_per_token_ms"], 3.937007874015748)
        self.assertEqual(t["predicted_per_second"], 254.0)
        # derived throughputs
        self.assertEqual(t["prefill_tps"], 409.6)
        self.assertEqual(t["decode_tps"], 254.0)
        # optional spec-decode fields absent -> None
        self.assertIsNone(t["draft_n"])
        self.assertIsNone(t["draft_n_accepted"])

    def test_oai_completion_fixture(self):
        t = parse_timings(OAI_COMPLETION_RESPONSE)
        self.assertEqual(t["prompt_n"], 2048)
        self.assertEqual(t["predicted_per_second"], 254.0)
        self.assertEqual(t["prefill_tps"], 409.6)
        self.assertEqual(t["decode_tps"], 254.0)

    def test_spec_decode_draft_fields(self):
        resp = {"timings": dict(COMPLETION_RESPONSE["timings"],
                                draft_n=10, draft_n_accepted=7)}
        t = parse_timings(resp)
        self.assertEqual(t["draft_n"], 10)
        self.assertEqual(t["draft_n_accepted"], 7)

    def test_missing_timings_raises_bench_error(self):
        with self.assertRaises(BenchError):
            parse_timings({})
        with self.assertRaises(BenchError):
            parse_timings({"timings": None})
        with self.assertRaises(BenchError):
            parse_timings("not a dict")

    def test_partial_timings_yield_none(self):
        t = parse_timings({"timings": {"prompt_ms": 12.5}})
        self.assertEqual(t["prompt_ms"], 12.5)
        self.assertIsNone(t["prompt_n"])
        self.assertIsNone(t["predicted_ms"])
        self.assertIsNone(t["prefill_tps"])
        self.assertIsNone(t["decode_tps"])


# ---------------------------------------------------------------------------
# make_order
# ---------------------------------------------------------------------------

class TestMakeOrder(unittest.TestCase):

    def test_each_id_appears_exactly_rounds_times(self):
        from collections import Counter
        for strategy in ("interleaved", "sequential", "random"):
            with self.subTest(strategy=strategy):
                order = make_order([1, 2, 3], strategy, rounds=4, seed=7)
                self.assertEqual(len(order), 12)
                self.assertEqual(Counter(order), {1: 4, 2: 4, 3: 4})

    def test_interleaved_is_abab_pattern(self):
        self.assertEqual(make_order([1, 2], "interleaved", rounds=3),
                         [1, 2, 1, 2, 1, 2])
        self.assertEqual(make_order([1, 2, 3], "interleaved", rounds=2),
                         [1, 2, 3, 1, 2, 3])

    def test_sequential_is_all_rounds_per_candidate(self):
        self.assertEqual(make_order([1, 2], "sequential", rounds=3),
                         [1, 1, 1, 2, 2, 2])

    def test_interleaved_minimizes_adjacent_repeats_vs_sequential(self):
        ids = [1, 2, 3]
        inter = make_order(ids, "interleaved", rounds=3)
        seq = make_order(ids, "sequential", rounds=3)
        self.assertEqual(adjacent_repeats(inter), 0)
        self.assertGreater(adjacent_repeats(seq), 0)
        self.assertLess(adjacent_repeats(inter), adjacent_repeats(seq))

    def test_random_is_deterministic_given_seed(self):
        a = make_order([1, 2, 3, 4], "random", rounds=3, seed=42)
        b = make_order([1, 2, 3, 4], "random", rounds=3, seed=42)
        self.assertEqual(a, b)
        from collections import Counter
        self.assertEqual(Counter(a), {1: 3, 2: 3, 3: 3, 4: 3})
        # a different seed produces a different plan for this case
        c = make_order([1, 2, 3, 4], "random", rounds=3, seed=1)
        self.assertNotEqual(a, c)

    def test_unknown_strategy_raises(self):
        with self.assertRaises(ValueError):
            make_order([1, 2], "sideways")

    def test_empty_inputs(self):
        self.assertEqual(make_order([], "interleaved"), [])
        self.assertEqual(make_order([1, 2], "random", rounds=0), [])
        self.assertEqual(make_order([1, 2], "sequential", rounds=-1), [])


# ---------------------------------------------------------------------------
# run_candidate
# ---------------------------------------------------------------------------

class TestRunCandidate(unittest.TestCase):

    def setUp(self):
        # Deterministic wall clock: each monotonic() call advances 1.0 s, so
        # every completion request takes exactly 1.0 s of wall time and
        # ttft_ms = 1000 - predicted_ms(500) = 500.0.
        self.counter = itertools.count(0.0, 1.0)
        patcher = mock.patch.object(bench.time, "monotonic",
                                    side_effect=lambda: next(self.counter))
        patcher.start()
        self.addCleanup(patcher.stop)
        sleep_patcher = mock.patch.object(bench.time, "sleep")
        self.sleep_mock = sleep_patcher.start()
        self.addCleanup(sleep_patcher.stop)

    def test_record_phases_and_counts(self):
        server = mock_server()
        records = run_candidate(server, {"id": 1, "flags": ["-ngl", "99"]},
                                runs=3, cooldown_s=20)
        self.assertEqual(len(records), 5)  # load + warmup + 3 runs
        self.assertEqual([r["phase"] for r in records],
                         ["load", "warmup", "run", "run", "run"])
        self.assertEqual([r["run"] for r in records], [0, 0, 1, 2, 3])
        for r in records:
            self.assertEqual(r["kind"], "measure")
            self.assertEqual(r["candidate_id"], 1)
            self.assertIsNone(r["order"])  # caller fills from the plan
            self.assertIsNone(r["error"])
        load = records[0]
        self.assertEqual(load["load_s"], 41.2)
        self.assertIsNone(load["ttft_ms"])
        for r in records[1:]:
            self.assertIsNone(r["load_s"])
        # metrics come from the (mocked) server timings via parse_timings
        for r in records[2:]:
            self.assertEqual(r["prefill_tps"], 409.6)
            self.assertEqual(r["decode_tps"], 254.0)
            self.assertEqual(r["ttft_ms"], 500.0)  # 1000 ms wall - 500 ms gen
        # server lifecycle calls
        server.start.assert_called_once_with(
            ["-ngl", "99"], "bench-candidate-1.server.log")
        self.assertEqual(server.complete.call_count, 4)  # warmup + 3 runs
        server.stop.assert_called_once_with()

    def test_cooldown_slept_between_runs(self):
        server = mock_server()
        run_candidate(server, {"id": 1, "flags": []}, runs=3, cooldown_s=7.5)
        # gaps: warmup->run1, run1->run2, run2->run3 (no sleep after last run)
        self.assertEqual(self.sleep_mock.call_count, 3)
        for call in self.sleep_mock.call_args_list:
            self.assertEqual(call.args, (7.5,))

    def test_prefill_probe_emitted_when_set(self):
        server = mock_server()
        server.complete.side_effect = [
            COMPLETION_RESPONSE,  # warmup
            PREFILL_RESPONSE,     # prefill probe (n_predict=1)
            COMPLETION_RESPONSE,  # run 1
            COMPLETION_RESPONSE,  # run 2
        ]
        long_prompt = "long prefill prompt " * 100
        records = run_candidate(server, {"id": 9, "flags": []}, runs=2,
                                cooldown_s=5, prefill_prompt=long_prompt)
        self.assertEqual([r["phase"] for r in records],
                         ["load", "warmup", "prefill", "run", "run"])
        probe = records[2]
        self.assertEqual(probe["run"], 0)
        self.assertEqual(probe["prefill_tps"], 15000.0)  # server prompt_per_second
        self.assertEqual(probe["ttft_ms"], 999.0)  # 1000 ms wall - 1 ms gen
        self.assertIsNone(probe["decode_tps"])  # n_predict=1: no decode phase
        self.assertIsNone(probe["load_s"])
        self.assertIsNone(probe["error"])
        # the probe request went out with the long prompt and n_predict=1
        probe_call = server.complete.call_args_list[1]
        self.assertEqual(probe_call.args[0], long_prompt)
        self.assertEqual(probe_call.kwargs["n_predict"], 1)
        self.assertEqual(server.complete.call_count, 4)  # warmup+probe+2 runs
        # cooldown applies around the probe like any other request:
        # 4 requests -> 3 gaps
        self.assertEqual(self.sleep_mock.call_count, 3)
        for call in self.sleep_mock.call_args_list:
            self.assertEqual(call.args, (5,))

    def test_prefill_probe_absent_when_none(self):
        server = mock_server()
        records = run_candidate(server, {"id": 10, "flags": []}, runs=1,
                                cooldown_s=0)
        self.assertEqual([r["phase"] for r in records],
                         ["load", "warmup", "run"])
        self.assertNotIn("prefill", [r["phase"] for r in records])
        self.assertEqual(server.complete.call_count, 2)  # warmup + 1 run

    def test_clock_sampler_attached_to_run_records(self):
        server = mock_server()
        sampler = mock_sampler()
        records = run_candidate(server, {"id": 2, "flags": []}, runs=2,
                                cooldown_s=0, clock_sampler=sampler)
        self.assertEqual(sampler.start.call_count, 2)
        self.assertEqual(sampler.stop.call_count, 2)
        for r in records:
            if r["phase"] == "run":
                self.assertEqual(r["vram_peak_mb"], 7412)
                self.assertEqual(r["clock_avg_mhz"], 1305.0)
                self.assertIs(r["throttle"], False)
            else:
                self.assertIsNone(r["vram_peak_mb"])
                self.assertIsNone(r["clock_avg_mhz"])
                self.assertIsNone(r["throttle"])

    def test_clock_sampler_unavailable_is_recorded(self):
        server = mock_server()
        sampler = mock_sampler(
            stats={"clock_avg_mhz": None, "vram_peak_mb": None,
                   "throttle": None, "samples": 0},
            unavailable_reason="nvidia-smi not found on PATH")
        records = run_candidate(server, {"id": 3, "flags": []}, runs=1,
                                cooldown_s=0, clock_sampler=sampler)
        run_rec = [r for r in records if r["phase"] == "run"][0]
        self.assertIsNone(run_rec["vram_peak_mb"])
        self.assertIsNone(run_rec["clock_avg_mhz"])
        self.assertIsNone(run_rec["throttle"])
        self.assertEqual(run_rec["clock_note"], "nvidia-smi not found on PATH")

    def test_failed_run_records_error_and_continues(self):
        server = mock_server()
        server.complete.side_effect = [
            COMPLETION_RESPONSE, COMPLETION_RESPONSE,
            RuntimeError("boom"), COMPLETION_RESPONSE]
        records = run_candidate(server, {"id": 4, "flags": []}, runs=3,
                                cooldown_s=0)
        self.assertEqual(len(records), 5)
        run2 = [r for r in records if r["phase"] == "run" and r["run"] == 2][0]
        self.assertIn("boom", run2["error"])
        self.assertIsNone(run2["ttft_ms"])
        self.assertIsNone(run2["decode_tps"])
        # other runs unaffected
        run3 = [r for r in records if r["phase"] == "run" and r["run"] == 3][0]
        self.assertIsNone(run3["error"])
        self.assertEqual(run3["decode_tps"], 254.0)
        server.stop.assert_called_once_with()

    def test_response_without_timings_is_a_failed_run(self):
        server = mock_server(response={"content": "no timings here"})
        records = run_candidate(server, {"id": 5, "flags": []}, runs=1,
                                cooldown_s=0)
        run_rec = [r for r in records if r["phase"] == "run"][0]
        self.assertIn("timings", run_rec["error"])
        self.assertIsNone(run_rec["decode_tps"])

    def test_start_failure_returns_load_record_with_error(self):
        server = mock_server()
        server.start.side_effect = BenchError(
            "llama-server did not answer /health within 600s")
        records = run_candidate(server, {"id": 6, "flags": []}, runs=3,
                                cooldown_s=0)
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec["phase"], "load")
        self.assertIsNone(rec["load_s"])
        self.assertIn("did not answer /health", rec["error"])
        server.complete.assert_not_called()
        # Server.start cleans up after itself on failure
        server.stop.assert_not_called()

    def test_candidate_prompt_and_n_predict_override(self):
        server = mock_server()
        run_candidate(server, {"id": 7, "flags": [], "prompt": "custom prompt",
                               "n_predict": 32}, runs=1, cooldown_s=0)
        server.complete.assert_called_with("custom prompt", n_predict=32)

    def test_candidate_log_path_override(self):
        server = mock_server()
        run_candidate(server, {"id": 8, "flags": [],
                               "log_path": "/tmp/c8.log"}, runs=1,
                      cooldown_s=0)
        server.start.assert_called_once_with([], "/tmp/c8.log")


# ---------------------------------------------------------------------------
# ClockSampler
# ---------------------------------------------------------------------------

class TestClockSamplerParsing(unittest.TestCase):

    def test_query_gpu_csv(self):
        self.assertEqual(bench._parse_query_gpu_csv("210, 672\n"),
                         (210.0, 672.0))
        # multi-GPU output: first device line is used (we pass -i anyway)
        self.assertEqual(bench._parse_query_gpu_csv("210, 672\n215, 700\n"),
                         (210.0, 672.0))
        with self.assertRaises(BenchError):
            bench._parse_query_gpu_csv("garbage\n")

    def test_clock_event_reasons_idle(self):
        active = bench._parse_clock_event_reasons(NVIDIA_SMI_PERFORMANCE_IDLE)
        self.assertEqual(active, {"Idle"})
        self.assertFalse(any(r not in bench._NON_THROTTLE_REASONS
                             for r in active))

    def test_clock_event_reasons_throttled(self):
        active = bench._parse_clock_event_reasons(
            NVIDIA_SMI_PERFORMANCE_THROTTLED)
        self.assertIn("HW Slowdown", active)
        self.assertIn("HW Thermal Slowdown", active)  # nested reason
        self.assertIn("SW Thermal Slowdown", active)
        self.assertNotIn("Idle", active)
        self.assertTrue(any(r not in bench._NON_THROTTLE_REASONS
                            for r in active))
        # the "Clocks Event Reasons Counters" section must not leak in
        self.assertNotIn("SW Power Capping", active)


class TestClockSampler(unittest.TestCase):

    def test_stop_without_start_returns_nulls(self):
        stats = ClockSampler().stop()
        self.assertEqual(stats, {"clock_avg_mhz": None, "vram_peak_mb": None,
                                 "throttle": None, "samples": 0})

    def test_unavailable_when_nvidia_smi_missing(self):
        sampler = ClockSampler()
        with mock.patch.object(bench.shutil, "which", return_value=None):
            sampler.start()
        self.assertEqual(sampler.unavailable_reason,
                         "nvidia-smi not found on PATH")
        self.assertIsNone(sampler._thread)  # no thread started
        stats = sampler.stop()
        self.assertEqual(stats, {"clock_avg_mhz": None, "vram_peak_mb": None,
                                 "throttle": None, "samples": 0})

    def _run_sampler(self, perf_text):
        def fake_run(cmd, **kwargs):
            res = mock.Mock()
            res.returncode = 0
            res.stderr = ""
            if "--query-gpu=clocks.sm,memory.used" in cmd:
                res.stdout = NVIDIA_SMI_QUERY
            else:
                res.stdout = perf_text
            return res

        sampler = ClockSampler(interval_s=0.01)
        with mock.patch.object(bench.shutil, "which",
                               return_value="/usr/sbin/nvidia-smi"), \
             mock.patch.object(bench.subprocess, "run",
                               side_effect=fake_run) as run_mock:
            sampler.start()
            time.sleep(0.2)
            stats = sampler.stop()
        return sampler, stats, run_mock

    def test_samples_clocks_vram_and_throttle(self):
        sampler, stats, run_mock = self._run_sampler(
            NVIDIA_SMI_PERFORMANCE_IDLE)
        self.assertGreaterEqual(stats["samples"], 1)
        self.assertEqual(stats["clock_avg_mhz"], 210.0)
        self.assertEqual(stats["vram_peak_mb"], 672.0)
        self.assertIs(stats["throttle"], False)
        self.assertIsNone(sampler.unavailable_reason)
        # nvidia-smi invoked scoped to the configured GPU
        cmd = run_mock.call_args[0][0]
        self.assertEqual(cmd[:3], ["nvidia-smi", "-i", "0"])

    def test_throttle_detected_from_clock_event_reasons(self):
        _, stats, _ = self._run_sampler(NVIDIA_SMI_PERFORMANCE_THROTTLED)
        self.assertGreaterEqual(stats["samples"], 1)
        self.assertIs(stats["throttle"], True)



class TestWarmupRuns(unittest.TestCase):
    """--warmup-runs knob (default 1 preserves existing behavior)."""

    def setUp(self):
        self.counter = itertools.count(0.0, 1.0)
        patcher = mock.patch.object(bench.time, "monotonic",
                                    side_effect=lambda: next(self.counter))
        patcher.start()
        self.addCleanup(patcher.stop)
        sleep_patcher = mock.patch.object(bench.time, "sleep")
        self.sleep_mock = sleep_patcher.start()
        self.addCleanup(sleep_patcher.stop)

    def test_default_is_single_warmup(self):
        server = mock_server()
        records = run_candidate(server, {"id": 1, "flags": []},
                                runs=2, cooldown_s=5)
        self.assertEqual([r["phase"] for r in records],
                         ["load", "warmup", "run", "run"])
        self.assertEqual(records[1]["run"], 0)
        self.assertEqual(server.complete.call_count, 3)

    def test_zero_warmups(self):
        server = mock_server()
        records = run_candidate(server, {"id": 1, "flags": []},
                                runs=3, cooldown_s=5, warmup_runs=0)
        self.assertEqual([r["phase"] for r in records],
                         ["load", "run", "run", "run"])
        self.assertEqual(server.complete.call_count, 3)
        self.assertEqual(self.sleep_mock.call_count, 2)  # run1->run2->run3

    def test_two_warmups_sequence_and_cooldowns(self):
        server = mock_server()
        records = run_candidate(server, {"id": 1, "flags": []},
                                runs=3, cooldown_s=7.5, warmup_runs=2)
        self.assertEqual([r["phase"] for r in records],
                         ["load", "warmup", "warmup", "run", "run", "run"])
        self.assertEqual([r["run"] for r in records[1:3]], [0, 1])
        self.assertEqual(server.complete.call_count, 5)  # 2 warmups + 3 runs
        # sleeps between every consecutive pair: w1->w2->r1->r2->r3 = 4
        self.assertEqual(self.sleep_mock.call_count, 4)
        for call in self.sleep_mock.call_args_list:
            self.assertEqual(call.args, (7.5,))

    def test_warmups_with_prefill_probe(self):
        server = mock_server()
        server.complete.side_effect = [
            COMPLETION_RESPONSE,  # warmup 1
            COMPLETION_RESPONSE,  # warmup 2
            PREFILL_RESPONSE,     # probe
            COMPLETION_RESPONSE,  # run 1
        ]
        records = run_candidate(server, {"id": 1, "flags": []}, runs=1,
                                cooldown_s=5, warmup_runs=2,
                                prefill_prompt="long " * 100)
        self.assertEqual([r["phase"] for r in records],
                         ["load", "warmup", "warmup", "prefill", "run"])
        self.assertEqual(server.complete.call_count, 4)


class TestDraftTelemetry(unittest.TestCase):
    """v2.2: realized spec acceptance recorded on measure records."""

    def setUp(self):
        self.counter = itertools.count(0.0, 1.0)
        patcher = mock.patch.object(bench.time, "monotonic",
                                    side_effect=lambda: next(self.counter))
        patcher.start()
        self.addCleanup(patcher.stop)
        sleep_patcher = mock.patch.object(bench.time, "sleep")
        self.sleep_mock = sleep_patcher.start()
        self.addCleanup(sleep_patcher.stop)

    def _spec_response(self):
        resp = json.loads(json.dumps(COMPLETION_RESPONSE))
        resp["timings"]["draft_n"] = 212
        resp["timings"]["draft_n_accepted"] = 184
        return resp

    def test_draft_fields_recorded_when_present(self):
        server = mock_server(response=self._spec_response())
        records = run_candidate(server, {"id": 1, "flags": []},
                                runs=2, cooldown_s=5)
        runs = [r for r in records if r["phase"] == "run"]
        self.assertEqual(len(runs), 2)
        for r in runs:
            self.assertEqual(r["draft_n"], 212)
            self.assertEqual(r["draft_n_accepted"], 184)
            self.assertAlmostEqual(r["accept_rate"], 184 / 212)

    def test_draft_fields_null_without_spec(self):
        server = mock_server()  # plain response, no draft timings
        records = run_candidate(server, {"id": 1, "flags": []},
                                runs=1, cooldown_s=5)
        run = [r for r in records if r["phase"] == "run"][0]
        self.assertIsNone(run["draft_n"])
        self.assertIsNone(run["draft_n_accepted"])
        self.assertIsNone(run["accept_rate"])

if __name__ == "__main__":
    unittest.main()
