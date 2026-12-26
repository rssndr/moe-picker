"""Benchmark protocol: server lifecycle, measurement, thermal sampling, ordering.

Task C — see SPEC.md. Prior art (approach only): /home/rssndr/projects/bench/
ctx256k-sweep.sh (server lifecycle, /health polling, bench loop) and
/home/rssndr/projects/bench/engine-comparison/bench.py (telemetry parsing).

Ground truth for the HTTP shapes was verified against the local llama.cpp
checkout (/home/rssndr/projects/llama.cpp, server under tools/server/):

- GET /health (also /v1/health, public): 200 {"status": "ok"} once the model is
  loaded; loading/error states are answered non-200 by middleware
  (tools/server/server-context.cpp:6187, routes in tools/server/server.cpp:200).
  We poll it until HTTP 200, like the prior-art `curl -sf` loop.
- GET /props: JSON with model_path, build_info, total_slots, ...
  (tools/server/server-context.cpp:6106-6147).
- POST /completion (legacy) accepts {"prompt": str, "n_predict": int,
  "cache_prompt": bool, "temperature": ...} (tools/server/server-schema.cpp;
  same payload shape as the prior-art sweep) and returns a JSON object with a
  top-level "timings" dict (tools/server/server-task.cpp:346-364). The OAI
  /v1/completions response also carries "timings" at the top level
  (server-task.cpp:395-413).
- "timings" = server_slot_stats::to_json() (tools/server/server-common.cpp:148-
  168): cache_n, prompt_n, prompt_ms, prompt_per_token_ms, prompt_per_second,
  predicted_n, predicted_ms, predicted_per_token_ms, predicted_per_second
  (plus draft_n/draft_n_accepted under spec decoding). Semantics
  (server-common.h:440-525): prompt_ms is the prompt-processing phase; the
  FIRST generated token is free (it comes from the last prompt batch's
  logits), so predicted_* covers n_gen-1 decode steps. This llama.cpp version
  exposes NO separate TTFT field.
- nvidia-smi output shapes were captured live on the bench machine:
  `--query-gpu=clocks.sm,memory.used --format=csv,noheader,nounits` ->
  "210, 672"; `-q -d PERFORMANCE` -> a "Clocks Event Reasons" section of
  "<reason> : Active|Not Active" lines (Idle, SW Power Cap, HW Slowdown, ...).
"""

import json
import os
import random
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request


class BenchError(Exception):
    """Raised on server start failure, timeout, or benchmark failure."""


# Fixed bench prompt set (ARCHITECTURE.md stage 4): one short fixed prompt per
# run; the server timings of that single request yield prefill and decode
# throughputs together. Overridable per candidate via the "prompt" / "n_predict"
# keys of the candidate record.
BENCH_PROMPT = (
    "The river report notes that maintenance crews inspected valves, pumps, "
    "cables and sensors along northern sections during autumn while engineers "
    "logged pressure readings and updated schedules."
)
BENCH_N_PREDICT = 64

# Clock-event reasons that mean "GPU idle", i.e. NOT throttling. Every other
# active reason in the nvidia-smi "Clocks Event Reasons" section (SW Power Cap,
# HW/SW Thermal Slowdown, HW Power Brake, Sync Boost, Display Clock Setting,
# Applications Clocks Setting, ...) counts as throttle=True.
_NON_THROTTLE_REASONS = frozenset({"Idle"})


class Server:
    """llama-server lifecycle for one candidate at a time.

    engine_bin is either the llama-server binary itself or a directory
    containing it (the ARCHITECTURE.md CLI sketch passes a bin dir).
    base_flags are the run-wide flags (-m is added from model_path, --port from
    port); candidate_flags are the per-candidate placement/batch/KV flags from
    Interface 2. Command line:

        <engine_bin>/llama-server -m <model> --port <port> <base_flags...> <candidate_flags...>

    stdout+stderr of the server go to the per-candidate log file.
    """

    def __init__(self, engine_bin: str, model_path: str, port: int = 8181,
                 base_flags: list[str] | None = None,
                 sampling: dict | None = None):
        if os.path.isdir(engine_bin):
            engine_bin = os.path.join(engine_bin, "llama-server")
        self.engine_bin = engine_bin
        self.model_path = model_path
        self.port = port
        self.base_flags = list(base_flags or [])
        # Sampling protocol for every completion this server serves
        # (r20, external review point 6): temperature 0 made spec-decode
        # candidates look far faster than they are at real sampling
        # settings (draft acceptance is sampling-dependent — measured:
        # 88.5% at temp 0 vs ~51% at temp 1.0/top_p 0.95/top_k 20 on
        # Sage, +43% speedup evaporating to -3%). The cli always passes
        # an explicit dict; the default here keeps the legacy temp-0
        # payload for direct Server users.
        self.sampling = dict(sampling or {"temperature": 0})
        self.proc = None          # subprocess.Popen while running
        self.log_path = None
        self._log_file = None

    # -- lifecycle ---------------------------------------------------------

    def start(self, candidate_flags: list[str], log_path: str,
              timeout_s: float = 600.0, poll_s: float = 0.5) -> float:
        """Start the server with candidate flags; return load time in seconds.

        Polls GET /health until HTTP 200 (model loaded). Raises BenchError on
        spawn failure, early process exit, or timeout; the process is killed
        again on any failure. Server output is appended to log_path.
        """
        cmd = ([self.engine_bin, "-m", self.model_path, "--port", str(self.port)]
               + list(self.base_flags) + list(candidate_flags))
        # Refuse to spawn when the port is already taken: a foreign server
        # would answer /health and we would benchmark the WRONG process
        # under this candidate's flags (external review, r18). The props
        # identity check below covers the check-then-spawn race.
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                # SO_REUSEADDR: tolerate TIME_WAIT sockets from recent runs
                # (the server itself sets it); an active LISTEN socket still
                # fails the bind, which is the foreign-server case we catch.
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", self.port))
        except OSError as e:
            raise BenchError(
                f"port {self.port} is already in use ({e}); pass --port "
                f"with a free port") from e
        try:
            self._log_file = open(log_path, "w")
        except OSError as e:
            raise BenchError(f"cannot open server log {log_path!r}: {e}") from e
        self.log_path = log_path
        try:
            self.proc = subprocess.Popen(cmd, stdout=self._log_file,
                                         stderr=subprocess.STDOUT)
        except OSError as e:
            self._close_log()
            raise BenchError(f"failed to spawn {self.engine_bin!r}: {e}") from e
        t0 = time.monotonic()
        deadline = t0 + timeout_s
        try:
            while True:
                if self.proc.poll() is not None:
                    raise BenchError(
                        f"llama-server exited early (code {self.proc.returncode}); "
                        f"see {log_path}")
                if self._health_ok():
                    self._verify_identity()
                    return time.monotonic() - t0
                if time.monotonic() >= deadline:
                    raise BenchError(
                        f"llama-server did not answer /health within {timeout_s}s; "
                        f"see {log_path}")
                time.sleep(poll_s)
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        """Kill the server (terminate, then kill after a grace period)."""
        proc, self.proc = self.proc, None
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            else:
                proc.wait()
        self._close_log()

    def _close_log(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            finally:
                self._log_file = None

    # -- HTTP ---------------------------------------------------------------

    def _url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def _health_ok(self) -> bool:
        """True iff GET /health answers HTTP 200 (verified shape: {"status":"ok"})."""
        try:
            with urllib.request.urlopen(self._url("/health"), timeout=2) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _verify_identity(self) -> None:
        """Check the server answering on the port is the one we spawned.

        /health alone cannot distinguish our process from a foreign
        llama-server already on the port (external review, r18). /props
        carries model_path; a mismatch means we are talking to the wrong
        server — stop it and fail loudly. When /props is unreachable the
        check is skipped (health already answered; logged per-candidate).
        """
        try:
            props = self.props()
        except BenchError:
            return
        mp = props.get("model_path")
        if mp and os.path.realpath(mp) != os.path.realpath(self.model_path):
            self.stop()
            raise BenchError(
                f"port {self.port} answers with a different model "
                f"({mp!r} != {self.model_path!r}); refusing to benchmark "
                f"a foreign server")

    def props(self) -> dict:
        """GET /props; returns the parsed JSON object. BenchError on failure."""
        try:
            with urllib.request.urlopen(self._url("/props"), timeout=10) as resp:
                return json.loads(resp.read().decode())
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise BenchError(f"GET /props failed: {e}") from e

    def complete(self, prompt: str, *, n_predict: int = BENCH_N_PREDICT,
                 timeout_s: float = 3600.0) -> dict:
        """POST /completion with the bench payload; return the parsed JSON.

        Payload: {"prompt", "n_predict", "cache_prompt": false,
        "ignore_eos": true} plus the server's sampling dict (temperature,
        top_p, top_k — r20). ignore_eos keeps generation length uniform
        across candidates (an early EOS would otherwise make
        cross-candidate decode comparisons noisy). The response carries
        the server "timings" object (see module docstring). Raises
        BenchError on HTTP/JSON failure.
        """
        payload = {"prompt": prompt, "n_predict": n_predict,
                   "cache_prompt": False, "ignore_eos": True,
                   **self.sampling}
        req = urllib.request.Request(
            self._url("/completion"), data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode())
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise BenchError(f"POST /completion failed: {e}") from e

    def tokenize(self, text: str, timeout_s: float = 60.0) -> int:
        """POST /tokenize {"content": text}; return the token count.

        Used to size the pre-flight warmup prompt in TOKENS (r23,
        review round 4 item 2) instead of guessing from character
        counts — the r22 guess could fall short of max(ub) tokens, so
        CUDA's large-batch working memory was never allocated. Raises
        BenchError on HTTP/JSON failure; callers fall back to a char
        heuristic and record that they did.
        """
        req = urllib.request.Request(
            self._url("/tokenize"), data=json.dumps({"content": text}).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode())
            return len(body["tokens"])
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            raise BenchError(f"POST /tokenize failed: {e}") from e


class _SamplerUnavailable(Exception):
    """Internal: nvidia-smi cannot be used at all (recorded, not raised)."""


def _parse_query_gpu_csv(text: str) -> tuple[float, float]:
    """Parse `--query-gpu=clocks.sm,memory.used --format=csv,noheader,nounits`.

    Verified shape: one line "<clock_mhz>, <mem_mib>" (e.g. "210, 672").
    """
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            return float(parts[0]), float(parts[1])
    raise BenchError(f"unparseable nvidia-smi query output: {text!r}")


def _parse_clock_event_reasons(perf_text: str) -> set[str]:
    """Parse `nvidia-smi -q -d PERFORMANCE` clock event reasons.

    Verified shape (captured live):
        Clocks Event Reasons
            Idle                                           : Active
            Applications Clocks Setting                    : Not Active
            HW Slowdown                                    : Not Active
                HW Thermal Slowdown                        : Not Active
    Returns the set of reasons whose status is "Active". The section ends at
    the first line not more indented than the "Clocks Event Reasons" header
    (e.g. "Clocks Event Reasons Counters").
    """
    active: set[str] = set()
    in_section = False
    section_indent = 0
    for line in perf_text.splitlines():
        stripped = line.strip()
        if not in_section:
            if stripped == "Clocks Event Reasons":
                in_section = True
                section_indent = len(line) - len(line.lstrip())
            continue
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        if indent <= section_indent:
            break
        m = re.match(r"^(.*?)\s*:\s*(Active|Not Active)\s*$", stripped)
        if m and m.group(2) == "Active":
            active.add(m.group(1))
    return active


class ClockSampler:
    """Background thread polling nvidia-smi during a measured run.

    Each sample runs two commands (verified shapes):
      nvidia-smi -i <gpu> --query-gpu=clocks.sm,memory.used --format=csv,noheader,nounits
      nvidia-smi -i <gpu> -q -d PERFORMANCE   (clock event reasons -> throttle)

    stop() returns {"clock_avg_mhz", "vram_peak_mb", "throttle", "samples"}:
    mean SM clock (MHz), peak memory used (MiB), whether any sample saw an
    active clock-event reason other than "Idle", and the sample count. If
    nvidia-smi is unavailable the metrics degrade to nulls with samples=0 and
    the reason is recorded in the `unavailable_reason` attribute (run_candidate
    copies it into the measure record as "clock_note").
    """

    def __init__(self, interval_s: float = 1.0, gpu_index: int = 0):
        self.interval_s = interval_s
        self.gpu_index = gpu_index
        self.unavailable_reason: str | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._samples: list[dict] = []
        self._lock = threading.Lock()

    def start(self) -> None:
        """Start polling. Degrades silently (unavailable_reason set) if
        nvidia-smi is missing; stop() then returns nulls."""
        self.unavailable_reason = None
        if shutil.which("nvidia-smi") is None:
            self.unavailable_reason = "nvidia-smi not found on PATH"
            return
        self._stop_event.clear()
        with self._lock:
            self._samples = []
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        """Stop polling and aggregate: {"clock_avg_mhz", "vram_peak_mb",
        "throttle", "samples"}. Nulls + samples=0 when nothing was sampled."""
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=5)
            self._thread = None
        with self._lock:
            samples = list(self._samples)
        clocks = [s["clock_mhz"] for s in samples if s.get("clock_mhz") is not None]
        vram = [s["vram_mb"] for s in samples if s.get("vram_mb") is not None]
        return {
            "clock_avg_mhz": (sum(clocks) / len(clocks)) if clocks else None,
            "vram_peak_mb": max(vram) if vram else None,
            "throttle": any(s.get("throttle") for s in samples) if samples else None,
            "samples": len(samples),
        }

    # -- internals -----------------------------------------------------------

    def _run_nvidia_smi(self, args: list[str]) -> str:
        cmd = ["nvidia-smi", "-i", str(self.gpu_index)] + args
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        except FileNotFoundError as e:
            raise _SamplerUnavailable("nvidia-smi not found on PATH") from e
        if res.returncode != 0:
            raise BenchError(
                f"nvidia-smi {' '.join(args)} failed: {res.stderr.strip()}")
        return res.stdout

    def _sample_once(self) -> dict:
        out = self._run_nvidia_smi(
            ["--query-gpu=clocks.sm,memory.used", "--format=csv,noheader,nounits"])
        clock_mhz, vram_mb = _parse_query_gpu_csv(out)
        perf = self._run_nvidia_smi(["-q", "-d", "PERFORMANCE"])
        active = _parse_clock_event_reasons(perf)
        throttle = any(r not in _NON_THROTTLE_REASONS for r in active)
        return {"clock_mhz": clock_mhz, "vram_mb": vram_mb,
                "throttle": throttle, "active_reasons": sorted(active)}

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                sample = self._sample_once()
            except _SamplerUnavailable as e:
                self.unavailable_reason = str(e)
                break
            except Exception:
                pass  # transient sample failure: skip this tick
            else:
                with self._lock:
                    self._samples.append(sample)
            self._stop_event.wait(self.interval_s)


def parse_timings(completion_response: dict) -> dict:
    """Extract the llama-server "timings" object from a /completion response.

    Verified shape (tools/server/server-common.cpp:148-168): cache_n, prompt_n,
    prompt_ms, prompt_per_token_ms, prompt_per_second, predicted_n, predicted_ms,
    predicted_per_token_ms, predicted_per_second (+ draft_n/draft_n_accepted under
    spec decoding). Missing individual fields come back as None.

    Also derives: "prefill_tps" = prompt_per_second and "decode_tps" =
    predicted_per_second (server-side throughputs; the first generated token is
    free in the server accounting, so predicted_* covers n_gen-1 steps).

    Raises BenchError if the response has no "timings" object (a run without
    server timings is a failed run, not a zero measurement).
    """
    if not isinstance(completion_response, dict):
        raise BenchError("completion response is not a JSON object")
    t = completion_response.get("timings")
    if not isinstance(t, dict):
        raise BenchError("completion response has no 'timings' object")
    out = {k: t.get(k) for k in (
        "cache_n", "prompt_n", "prompt_ms", "prompt_per_token_ms",
        "prompt_per_second", "predicted_n", "predicted_ms",
        "predicted_per_token_ms", "predicted_per_second",
        "draft_n", "draft_n_accepted")}
    out["prefill_tps"] = out["prompt_per_second"]
    out["decode_tps"] = out["predicted_per_second"]
    return out


def make_order(candidate_ids: list[int], strategy: str = "interleaved",
               rounds: int = 2, seed: int = 0) -> list[int]:
    """Execution order of (candidate, round) pairs — a pure function.

    Every candidate id appears exactly `rounds` times, for every strategy:
      - "sequential": all rounds of A, then all rounds of B, ...
        ([A,A,B,B] for ids [A,B], rounds=2)
      - "interleaved": round-robin A-B-A-B... — each round visits every
        candidate once ([A,B,A,B]); minimises adjacent repeats vs sequential,
        which is what keeps thermal drift from confounding comparisons.
      - "random": each round is shuffled independently with random.Random(seed)
        (deterministic given seed; every round still contains each id once).
    Unknown strategy -> ValueError. Empty ids or rounds <= 0 -> [].
    """
    ids = list(candidate_ids)
    if rounds <= 0 or not ids:
        return []
    if strategy == "sequential":
        return [cid for cid in ids for _ in range(rounds)]
    if strategy == "interleaved":
        return [cid for _ in range(rounds) for cid in ids]
    if strategy == "random":
        rng = random.Random(seed)
        order: list[int] = []
        for _ in range(rounds):
            round_ids = list(ids)
            rng.shuffle(round_ids)
            order.extend(round_ids)
        return order
    raise ValueError(f"unknown ordering strategy: {strategy!r}")


def _measure_record(candidate_id: int, phase: str, run: int) -> dict:
    """One Interface 3 measure record, all fields present (nulls where N/A).

    "order" is left as None: run_candidate does not know the position in the
    executed plan — the caller (cli) fills it in from make_order's plan before
    writing the record to results.jsonl.
    """
    return {"kind": "measure", "candidate_id": candidate_id, "order": None,
            "phase": phase, "run": run, "ttft_ms": None, "decode_tps": None,
            "prefill_tps": None, "load_s": None, "vram_peak_mb": None,
            "clock_avg_mhz": None, "throttle": None, "error": None,
            "draft_n": None, "draft_n_accepted": None, "accept_rate": None}


def run_candidate(server: Server, candidate: dict, *, runs: int,
                  cooldown_s: float, clock_sampler: ClockSampler | None = None,
                  prefill_prompt: str | None = None,
                  warmup_runs: int = 1,
                  prompt: str | None = None) -> list[dict]:
    """One benchmark "battery" for one candidate: load + warmup(s) + optional
    prefill probe + N measured runs; returns Interface 3 measure records.

    INTEGRATION CONTRACT: the cli calls run_candidate ONCE per visit of the
    executed plan (one battery = one server start, warmup, optional prefill
    probe, N runs) and fills the "order" field on each returned record from
    the make_order plan position (run_candidate itself does not know the
    plan position, so "order" is None in every record it returns).

    Record sequence emitted: one phase="load" record (run=0, carries load_s =
    seconds from server spawn to /health answering 200), `warmup_runs`
    phase="warmup" records (run = 0..warmup_runs-1, metrics recorded but
    excluded from aggregation by phase), optionally one phase="prefill"
    record (run=0, see below), then one phase="run" record per measured run
    (run = 1..runs). cooldown_s is slept between consecutive completion
    requests (after the warmups, around the probe if present, and between
    measured runs; no sleep after the final run).

    warmup_runs (default 1): number of full-length warmup requests before
    measuring. A controlled A/B (results/warmup-ab/) showed warmup length
    and count make no measurable difference to run-1 coldness on this
    machine (spreads <=1.3 t/s in all regimes; the picker's single
    full-length warmup already produces tight runs) — the knob exists for
    machines/sessions where cold first runs do appear, not because the
    default needed changing.

    Prefill probe (SPEC r3): when prefill_prompt is set, after the warmup
    issue ONE long-prompt /completion request with n_predict=1 (the spec's
    ~15k-token prefill measurement — the short-prompt prefill_tps on run
    records is NOT a substitute) and emit a phase="prefill" record carrying
    prefill_tps (server timings prompt_per_second) and ttft_ms (the same
    wall-minus-predicted_ms proxy as run records). decode_tps is null on
    prefill records: with n_predict=1 the single token is free (it comes from
    the last prompt batch's logits), so there is no decode phase to measure.
    The clock sampler is not attached to the probe record. When prefill_prompt
    is None no prefill record is emitted.

    Metric derivation (documented choice):
      - prefill_tps / decode_tps come from the server "timings" object via
        parse_timings (prompt_per_second / predicted_per_second). These are
        server-internal timestamps and exclude HTTP transfer time.
      - ttft_ms is the CLIENT-OBSERVED proxy: wall time of the /completion
        request (time.monotonic around the POST) minus the server-reported
        generation time (timings.predicted_ms), clamped at 0. The server has no
        dedicated TTFT field in this version (the first token is produced from
        the last prompt batch's logits), so this is request wall time minus the
        generation phase; it includes HTTP/scheduling overhead (see the
        ARCHITECTURE.md stage-4 caveat). The overhead-free server-side prompt
        time is available as parse_timings(...) ["prompt_ms"] if needed.
      - vram_peak_mb / clock_avg_mhz / throttle come from clock_sampler (if
        given) around each measured run; when nvidia-smi is unavailable they
        are null and the record carries a "clock_note" with the reason.

    Optional candidate keys: "prompt" and "n_predict" override BENCH_PROMPT /
    BENCH_N_PREDICT; "log_path" overrides the default per-candidate server log
    path (<cwd>/bench-candidate-<id>.server.log).

    A server start failure is recorded as a single phase="load" record with
    load_s=null and error set (Server.start has already cleaned up); per-request
    failures (HTTP error, missing timings) set error on that request's record
    and the remaining requests are still attempted. server.stop() is always
    called after a successful start.
    """
    cid = candidate["id"]
    flags = list(candidate.get("flags") or [])
    log_path = candidate.get("log_path") or f"bench-candidate-{cid}.server.log"
    prompt = prompt or candidate.get("prompt") or BENCH_PROMPT
    n_predict = candidate.get("n_predict") or BENCH_N_PREDICT

    records: list[dict] = []
    load_rec = _measure_record(cid, "load", 0)
    try:
        load_rec["load_s"] = server.start(flags, log_path)
    except BenchError as e:
        load_rec["error"] = str(e)
        records.append(load_rec)
        return records
    records.append(load_rec)

    try:
        # Request plan: warmup(s), optional prefill probe, then the measured runs.
        plan = [("warmup", i, prompt, n_predict) for i in range(warmup_runs)]
        if prefill_prompt is not None:
            plan.append(("prefill", 0, prefill_prompt, 1))
        plan += [("run", i, prompt, n_predict) for i in range(1, runs + 1)]
        for idx, (phase, run_no, req_prompt, req_n_predict) in enumerate(plan):
            rec = _measure_record(cid, phase, run_no)
            if phase == "run" and clock_sampler is not None:
                clock_sampler.start()
            try:
                t0 = time.monotonic()
                response = server.complete(req_prompt, n_predict=req_n_predict)
                wall_s = time.monotonic() - t0
                timings = parse_timings(response)
                rec["prefill_tps"] = timings["prefill_tps"]
                if phase == "prefill":
                    # n_predict=1: the single token is free (last prompt
                    # batch logits) — no decode phase to report.
                    rec["decode_tps"] = None
                else:
                    rec["decode_tps"] = timings["decode_tps"]
                pred_ms = timings.get("predicted_ms")
                if isinstance(pred_ms, (int, float)) and pred_ms > 0:
                    rec["ttft_ms"] = max(0.0, wall_s * 1000.0 - pred_ms)
                # Spec-decode telemetry (v2.2): realized draft acceptance,
                # recorded when the server reports it (spec candidates only).
                draft_n = timings.get("draft_n")
                if draft_n:
                    rec["draft_n"] = draft_n
                    da = timings.get("draft_n_accepted")
                    rec["draft_n_accepted"] = da
                    if isinstance(da, (int, float)):
                        rec["accept_rate"] = da / draft_n
            except Exception as e:  # failed request: record it, keep going
                rec["error"] = str(e)
            if phase == "run" and clock_sampler is not None:
                stats = clock_sampler.stop()
                rec["vram_peak_mb"] = stats["vram_peak_mb"]
                rec["clock_avg_mhz"] = stats["clock_avg_mhz"]
                rec["throttle"] = stats["throttle"]
                reason = getattr(clock_sampler, "unavailable_reason", None)
                if reason:
                    rec["clock_note"] = reason
            records.append(rec)
            if idx < len(plan) - 1:
                time.sleep(cooldown_s)
    finally:
        server.stop()
    return records
