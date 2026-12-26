"""CLI orchestration for moe-picker v0 — see SPEC.md "Integration".

Flow: load_model → enumerate_candidates → write run header + candidate
records → make_order → execute plan as battery visits (one run_candidate
call per visit; cli fills "order") → write_report.
"""

import argparse
import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import time

from .gguf import load_model, ModelError
from .placement import (enumerate_candidates, find_cpu_tensor_stems,
                       indexer_bytes, kv_bytes, PlacementError)
from .ceiling import annotate_candidate, active_bytes, should_prune
from .bench import (Server, ClockSampler, make_order, run_candidate, BenchError,
                    BENCH_N_PREDICT, BENCH_PROMPT, parse_timings)
from .report import write_report_and_recommend, ReportError

OBJECTIVES = ("decode", "balanced", "prefill", "load")


def _resolve_engine_bin(engine_bin: str) -> str:
    """Resolve to an explicit path: dir -> dir/llama-server, bare name -> PATH lookup."""
    if os.path.isdir(engine_bin):
        return os.path.join(engine_bin, "llama-server")
    if os.path.sep not in engine_bin:
        return shutil.which(engine_bin) or engine_bin
    return engine_bin


def _engine_supports_spec(engine_bin: str) -> bool:
    """Probe `llama-server --help` for spec-decode flags (--spec-type with
    draft-mtp). Fail-soft: any error -> False (conservative; the auto
    spec-grid then falls back to ["off"]). Used to auto-enable spec
    variants only on engines that actually accept the flags.
    """
    try:
        res = subprocess.run([engine_bin, "--help"], capture_output=True,
                             text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    if res.returncode != 0:
        return False
    out = res.stdout + res.stderr
    return "--spec-type" in out and "draft-mtp" in out


def _engine_supports_draft_cache_type(engine_bin: str) -> bool:
    """Probe `llama-server --help` for -ctkd/-ctvd (draft KV cache type
    flags, r20 review point 4). When present, the tool sets the draft
    cache type explicitly per candidate instead of assuming the engine's
    f16 default. Fail-soft: any error -> False."""
    try:
        res = subprocess.run([engine_bin, "--help"], capture_output=True,
                             text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    if res.returncode != 0:
        return False
    out = res.stdout + res.stderr
    return "-ctkd" in out or "--cache-type-k-draft" in out


def _engine_version(engine_bin: str):
    """`llama-server --version` output (first line), else None.

    Recorded alongside the git commit: distro binaries have no git commit,
    and the version string is what reveals build mismatches (e.g. benchmarking
    a Debug build while daily-driving a release build).
    """
    resolved = _resolve_engine_bin(engine_bin)
    try:
        res = subprocess.run([resolved, "--version"], capture_output=True,
                             text=True, timeout=15)
        # some builds print the version to stderr
        out = (res.stdout + res.stderr).strip()
        if res.returncode == 0 and out:
            return out.splitlines()[0]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _engine_commit(engine_bin: str):
    """git commit of the repo containing the engine binary, else None."""
    resolved = _resolve_engine_bin(engine_bin)
    path = resolved if os.path.isdir(resolved) else os.path.dirname(os.path.abspath(resolved))
    try:
        rev = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if rev.returncode == 0:
            return rev.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def _machine_snapshot(hwprobe_bin: str | None = None):
    """Machine snapshot: hwprobe --json if available, plus /proc/loadavg.

    loadavg matters for cross-session comparability: ambient system load
    moved absolute t/s ~20% between an idle-midnight sweep and a
    working-hours sweep on identical configs.
    """
    snap = {"loadavg": [round(x, 2) for x in os.getloadavg()]}
    candidates = [hwprobe_bin, shutil.which("hwprobe"),
                  os.path.expanduser("~/projects/hwprobe/target/release/hwprobe"),
                  os.path.expanduser("~/projects/hwprobe/target/debug/hwprobe")]
    for binary in candidates:
        if binary and os.path.isfile(binary):
            try:
                res = subprocess.run([binary, "--json"], capture_output=True,
                                     text=True, timeout=30)
                if res.returncode == 0:
                    snap["hwprobe"] = json.loads(res.stdout)
                    break
            except (OSError, subprocess.TimeoutExpired, ValueError):
                continue
    return snap


def warm_page_cache(shards: list[str], chunk_bytes: int = 8 << 20) -> float:
    """Sequentially read every shard once; returns seconds taken.

    Faults all model pages into the OS page cache before benchmarking, so
    measured runs don't page-fault mid-generation. Without this, the first
    visits of a session run cold: each visit's short warmup only touches a
    fraction of the experts, and the k-sweep showed first visits ~15% slower
    than warm repeats of the same candidate.
    """
    t0 = time.monotonic()
    for shard in shards:
        with open(shard, "rb") as f:
            while f.read(chunk_bytes):
                pass
    return time.monotonic() - t0


def calibrate_bw_ram(engine_bin: str, model: dict, port: int, base_flags: list[str],
                     kv_type: str, n_predict: int, log_path: str,
                     ot_flags: list[str] | None = None,
                     nkvo: bool = False,
                     sampling: dict | None = None,
                     bw_vram_gbs: float | None = None) -> tuple[float, dict]:
    """Active probe: measure effective RAM bandwidth for expert reads.

    Config: -ngl L+1 -cmoe → routed experts on CPU (RAM), everything else
    (attention, shared experts, output, KV) on GPU. This matches the
    candidate regime where RAM expert reads bind. An all-CPU probe
    (-ngl 0) was tried and rejected: it makes CPU *compute* the bottleneck
    and underestimates bandwidth ~2.5× (measured 7.4 vs curve-implied 18).
    BW_eff = active RAM expert bytes × measured t/s — the IMPLIED
    bandwidth. r21: since the ceiling model is additive (r21 k-sweep),
    the implied value underestimates true BW_ram (the token time includes
    the VRAM-side term); when bw_vram_gbs is given the result is
    corrected via 1/BW_ram = 1/bw_implied - (vram/ram)/BW_vram, and the
    info dict records both (bw_ram_implied_gbs, bw_ram_gbs,
    bw_correction). One extra server load; warmup request discarded. ot_flags: '-ot <stem>=CPU' pairs for detected
    large global tensors, so the probe fits models whose resident floor
    exceeds VRAM without them. Returns (bw_gbs, info dict).
    """
    L = model["block_count"]
    # -ot overrides for detected large global tensors (v2.3): without them
    # the probe itself OOMs on models like Qwen4 whose always-resident
    # floor exceeds VRAM (found via the user's 262k run: probe failed to
    # allocate the KV cache because per_layer_token_embd stayed on GPU).
    # nkvo: when the probe's KV cache does not fit VRAM headroom, force it
    # to RAM with the explicit -nkvo flag (works on any engine, unlike
    # auto-offload which cannot be probed). Found via the user's 262k run:
    # with -ot applied the probe still OOMed on the KV alloc because their
    # 1.1.1-dev engine does not auto-offload KV.
    probe_flags = (["-ngl", str(model["block_count"] + 1), "-cmoe"]
                   + list(ot_flags or [])
                   + (["-nkvo"] if nkvo else []))
    server = Server(engine_bin, model["path"], port=port, base_flags=base_flags,
                    sampling=sampling)
    try:
        load_s = server.start(probe_flags, log_path)
        server.complete(BENCH_PROMPT, n_predict=min(32, n_predict))  # warmup, discarded
        resp = server.complete(BENCH_PROMPT, n_predict=n_predict)
        t = parse_timings(resp)
        tps = t["decode_tps"]
        if not tps:
            raise BenchError("calibration probe produced no decode t/s")
        cand = {"ncmoe": L, "kv": kv_type}   # -cmoe: all layers' experts on CPU
        # RAM-side active bytes must match the probe's KV placement so the
        # bw estimate stays consistent with spill-candidate annotation.
        active = active_bytes(model, cand, nkvo=nkvo, seq_len=n_predict)
        bw_implied = active["ram"] * tps / 1e9
        # r21 (review point 5, confirmed by k-sweep): the probe measures
        # IMPLIED bandwidth (ram bytes / total token time), which
        # underestimates true BW_ram because the token time also includes
        # the VRAM-side term. Correct with the additive model:
        #   1/BW_ram = 1/bw_implied - (vram/ram)/BW_vram
        # (fitted on the dev machine: implied ~20.7 -> true ~28.5 GB/s).
        bw = bw_implied
        correction = "none (no BW_vram)"
        if bw_vram_gbs and active.get("vram", 0) > 0 and active["ram"] > 0:
            inv = 1.0 / bw_implied - (active["vram"] / active["ram"]) / bw_vram_gbs
            if inv > 0:
                bw = 1.0 / inv
                correction = f"additive (BW_vram={bw_vram_gbs} GB/s)"
            else:
                correction = ("not applicable (BW_vram too low for the "
                              "probe's vram/ram ratio); kept implied")
        info = {"config": (f"experts-on-CPU (-ngl {L + 1} -cmoe)"
                           + (" + KV-on-RAM (-nkvo)" if nkvo else "")),
                "load_s": round(load_s, 1),
                "decode_tps": round(tps, 2), "n_predict": n_predict,
                "nkvo": nkvo,
                "active_ram_bytes": round(active["ram"]),
                "active_vram_bytes": round(active.get("vram", 0)),
                "bw_ram_implied_gbs": round(bw_implied, 2),
                "bw_ram_gbs": round(bw, 2),
                "bw_correction": correction}
        return bw, info
    finally:
        server.stop()


def _probe_kv_overflows(candidates: list[dict], model: dict, ctx: int,
                        kv_type: str, margin_mb: int) -> bool:
    """True when the calibration probe's KV cache exceeds VRAM headroom.

    Uses the most-offloaded full-k candidate's resident bytes (i.e. with
    any -ot stem variants applied) plus the probe's KV size against the
    cap minus margin. When True the probe must run with -nkvo.
    """
    L = model["block_count"]
    full_k = [c for c in candidates if c.get("ncmoe") == L]
    if not full_k:
        return False
    resident = min(c["resident_bytes"] for c in full_k)
    cap_bytes = full_k[0]["vram_cap_bytes"]
    # context cache = KV + QSA indexer (r17); both move with -nkvo
    cache = kv_bytes(model, ctx, kv_type) + indexer_bytes(model, ctx, kv_type)
    return resident + cache + margin_mb * 1024 ** 2 > cap_bytes


def _error_record(cid: int, order: int, msg: str) -> dict:
    return {"kind": "measure", "candidate_id": cid, "order": order,
            "phase": "load", "run": 0, "ttft_ms": None, "decode_tps": None,
            "prefill_tps": None, "load_s": None, "vram_peak_mb": None,
            "clock_avg_mhz": None, "throttle": None, "error": msg}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="moe-pick",
        description="Recommend llama.cpp flags for an MoE GGUF under a VRAM cap (v0).")
    p.add_argument("--model", required=True, help="path to the GGUF (shard 1 for split models)")
    p.add_argument("--vram-cap", type=int, default=None, metavar="MB",
                   help="VRAM cap in MB (default: auto — nvidia-smi "
                        "memory.total minus --vram-reserve-mb)")
    p.add_argument("--vram-reserve-mb", type=int, default=512, metavar="MB",
                   help="reserve subtracted from the auto-detected VRAM total "
                        "(default: 512 MB; ignored with explicit --vram-cap)")
    p.add_argument("--ctx", type=int, required=True, help="context length (-c)")
    p.add_argument("--engine-bin", default="llama-server",
                   help="llama-server binary or the dir containing it")
    p.add_argument("--ub", default="1024 2048 4096", help="space-separated ub grid")
    p.add_argument("--kv", default="q8_0", help="space-separated KV type grid")
    p.add_argument("--spec-grid", default="auto", metavar="VARIANTS",
                   help="space-separated spec-decode variants (v2): "
                        "off mtp1cpu mtp3cpu mtp3gpu. Default 'auto': "
                        "['off', 'mtp3cpu'] when the model has MTP "
                        "(next_predict_count > 0) AND the engine --help "
                        "advertises spec support; ['off'] otherwise")
    p.add_argument("--runs", type=int, default=3, help="measured runs per battery visit")
    p.add_argument("--warmup-runs", type=int, default=1, metavar="N",
                   help="full-length warmup requests per battery visit before "
                        "measuring (default: 1; a controlled A/B showed warmup "
                        "count does not affect run-1 coldness on this machine — "
                        "raise it only if you see cold first runs)")
    p.add_argument("--cooldown", type=float, default=20, help="seconds between requests")
    p.add_argument("--nkvo", action="store_true", help="keep KV cache on CPU (-nkvo)")
    p.add_argument("--kv-spill", action="store_true",
                   help="allow candidates whose KV cache overflows VRAM: they "
                        "load with KV in RAM on engines with auto-KV-offload "
                        "(verified on distro 10015); off by default because "
                        "engines without it OOM at load")
    p.add_argument("--cpu-tensors", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="auto-detect large always-resident global tensors "
                        "(>= --cpu-tensor-min-mb) and emit '-ot <stem>=CPU' "
                        "variants with their exact bytes subtracted from the "
                        "resident base (e.g. Qwen4's per_layer_token_embd); "
                        "default: on (--no-cpu-tensors to disable)")
    p.add_argument("--cpu-tensor-min-mb", type=int, default=512, metavar="MB",
                   help="minimum stem size for --cpu-tensors detection "
                        "(default: 512 MB)")
    p.add_argument("--port", type=int, default=8181)
    p.add_argument("--objective", default="decode", choices=OBJECTIVES)
    p.add_argument("--margin-mb", type=int, default=512, help="VRAM safety margin (incl. compute buf)")
    p.add_argument("--order", default="interleaved",
                   choices=("interleaved", "sequential", "random"))
    p.add_argument("--rounds", type=int, default=2, help="battery visits per candidate")
    p.add_argument("--limit", type=int, default=None,
                   help="benchmark at most N feasible candidates (smoke tests)")
    p.add_argument("--prefill-file", default=None,
                   help="text file for the long-prompt prefill probe (enables phase=prefill records)")
    p.add_argument("--n-predict", type=int, default=None,
                   help=f"generated tokens per measured run (default: {BENCH_N_PREDICT})")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="sampling temperature for all bench completions "
                        "(default: 1.0 — realistic sampling; r20: temp 0 "
                        "inflated spec-decode speedups, measured +43%% at "
                        "temp 0 vs -3%% at temp 1.0 on Sage)")
    p.add_argument("--top-p", type=float, default=0.95,
                   help="sampling top_p for bench completions (default: 0.95)")
    p.add_argument("--top-k", type=int, default=20,
                   help="sampling top_k for bench completions (default: 20; "
                        "0 disables)")
    p.add_argument("--extra-flags", default="",
                   help="extra raw llama-server flags, shell-split passthrough "
                        "(e.g. \"-fa on -b 4096 --load-mode none\")")
    p.add_argument("--hwprobe-bin", default=None, help="hwprobe binary for the machine snapshot")
    p.add_argument("--out-dir", default=None, help="output dir (default run-<timestamp>)")
    p.add_argument("--json", default=None, help="results.jsonl path (default <out-dir>/results.jsonl)")
    p.add_argument("--no-preflight", action="store_true",
                   help="skip the pre-flight VRAM measurement (default: load the "
                        "worst-case fitting candidate once and adjust fit "
                        "decisions by the measured compute-buffer overhead)")
    p.add_argument("--fit-only", action="store_true",
                   help="enumerate the frontier and write the report without benchmarking")
    p.add_argument("--no-warm", action="store_true",
                   help="skip the session page-cache warm (default: read all shards once "
                        "before benchmarking to avoid cold-start bias)")
    p.add_argument("--bw-ram", type=float, default=None, metavar="GB/S",
                   help="effective RAM bandwidth for ceiling prediction (decimal GB/s; "
                        "hwprobe does not report RAM bandwidth on this machine)")
    p.add_argument("--bw-vram", type=float, default=None, metavar="GB/S",
                   help="effective VRAM bandwidth for ceiling prediction "
                        "(default: hwprobe GPU estimate if available). With "
                        "the additive ceiling model (r21) this should be the "
                        "EFFECTIVE bandwidth, which absorbs GPU-side compute "
                        "and sits below peak (fitted ~140 GB/s vs ~300 peak "
                        "on the dev machine) — pass it explicitly for "
                        "accurate low-ncmoe ceilings")
    p.add_argument("--ceiling-seq-len", type=int, default=None,
                   help="sequence length proxy for the KV-read ceiling cost "
                        "(default: --n-predict)")
    p.add_argument("--calibrate-bandwidth",
                   action=argparse.BooleanOptionalAction, default=None,
                   help="RAM bandwidth probe (one extra server load). "
                        "Default auto: runs when benchmarking and no "
                        "bandwidth source is known (no --bw-ram, hwprobe "
                        "reports none); --calibrate-bandwidth forces it "
                        "(overrides --bw-ram), --no-calibrate-bandwidth "
                        "disables it")
    p.add_argument("--prune-by-ceiling", action="store_true",
                   help="adaptive pruning: skip remaining visits of already-measured "
                        "candidates whose predicted ceiling is more than --prune-margin "
                        "below the best measured decode t/s (requires --bw-ram/--bw-vram "
                        "or --calibrate-bandwidth; candidates without ceiling data are "
                        "never pruned)")
    p.add_argument("--prune-margin", type=float, default=0.15, metavar="FRAC",
                   help="fraction below best measured t/s that a ceiling must fall "
                        "under to trigger --prune-by-ceiling (default: 0.15)")
    return p


def _detect_vram_mb(gpu_index: int = 0) -> tuple[int, int, int]:
    """(total, used, free) VRAM of GPU `gpu_index` in MiB via nvidia-smi.

    Raises BenchError with an actionable message when detection fails —
    the caller then asks for an explicit --vram-cap (never guess).
    r20 (review point 7): the auto cap is based on memory.free (minus
    the reserve), not memory.total — other processes' usage is excluded
    instead of merely warned about. `used` still drives the busy-GPU
    warning and the pre-flight baseline.
    """
    cmd = ["nvidia-smi", "-i", str(gpu_index),
           "--query-gpu=memory.total,memory.used,memory.free",
           "--format=csv,noheader,nounits"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except FileNotFoundError as e:
        raise BenchError(
            "nvidia-smi not found on PATH; pass --vram-cap explicitly") from e
    if res.returncode != 0:
        raise BenchError(
            f"nvidia-smi memory.total,memory.used,memory.free failed: "
            f"{res.stderr.strip()}; pass --vram-cap explicitly")
    try:
        total_s, used_s, free_s = res.stdout.strip().splitlines()[0].split(",")
        return int(total_s), int(used_s), int(free_s)
    except (ValueError, IndexError) as e:
        raise BenchError(
            f"cannot parse nvidia-smi output {res.stdout!r}; "
            "pass --vram-cap explicitly") from e


def _ram_total_bytes() -> int | None:
    """Total RAM in bytes from /proc/meminfo (None when unavailable)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _preflight_vram(engine_bin: str, model: dict, port: int,
                    base_flags: list[str], candidate: dict,
                    log_path: str, gpu_index: int = 0,
                    sampling: dict | None = None) -> dict:
    """Load one fitting candidate; measure actual VRAM (r18, r19, r20).

    The analytic budget folds the compute buffer into margin_mb, but the
    buffer is large (measured 1.7-3.5 GB at b=2048-4096 on this machine)
    and grows with ctx/batch/fa — a flat default margin marks configs as
    fitting that OOM at load (reproduced live: Sage k=29 @32k loaded at
    7784 MB against a 7680 MB cap). Measure instead of guessing: the
    overhead (measured VRAM minus baseline minus predicted resident+cache)
    is applied to the candidate's budget, conservatively.

    r19: predicted includes the draft cache bytes (draft_kv_bytes +
    draft_indexer_bytes) — the MTP draft context has its own KV cache
    and its own compute buffer, so the overhead is measured and applied
    PER SPEC VARIANT by the caller (a draft compute buffer of ~1846 MiB
    was measured at -c 262144 on Sage; an off-variant overhead would not
    cover it).

    r20 (external review point 3): two measurement holes fixed.
    (a) The probe candidate is now the LARGEST-ub candidate of the
    variant (the caller sorts ub-desc): compute buffers grow with ub, so
    an overhead measured at ub=1024 would be too small for ub=4096
    candidates; measuring at the largest ub and applying it to all is
    conservative in the safe direction. (b) VRAM is read AFTER one
    warmup completion, as the peak of several samples — CUDA working
    memory grows during inference (the r18 OOM repro happened on the
    SECOND request, not at load), so a reading 1 s after /health
    underestimates.

    Returns a dict recorded in the run header; load failures degrade to a
    warning (the bench records OOMs honestly per candidate anyway).
    """
    MiB = 1024 ** 2
    out = {"candidate_id": candidate["id"], "load_ok": False,
           "measured_vram_mb": None, "baseline_vram_mb": None,
           "overhead_mb": None, "error": None}
    try:
        baseline = _detect_vram_mb(gpu_index)[1]
    except BenchError:
        baseline = None
    out["baseline_vram_mb"] = baseline
    server = Server(engine_bin, model["path"], port=port, base_flags=base_flags,
                    sampling=sampling)
    try:
        server.start(candidate["flags"], log_path)
        # r20: measure after one warmup completion — VRAM grows during
        # inference (CUDA working memory), not just at load.
        server.complete(BENCH_PROMPT, n_predict=32)
        used = 0
        for _ in range(3):  # peak of several samples, not a single reading
            used = max(used, _detect_vram_mb(gpu_index)[1])
            time.sleep(0.7)
        out["load_ok"] = True
        out["measured_vram_mb"] = used
        predicted = (candidate["resident_bytes"] + candidate["kv_bytes"]
                     + candidate.get("indexer_bytes", 0)
                     + candidate.get("draft_kv_bytes", 0)
                     + candidate.get("draft_indexer_bytes", 0))
        if baseline is not None:
            out["overhead_mb"] = max(
                0, round(((used - baseline) * MiB - predicted) / MiB))
    except BenchError as e:
        out["error"] = str(e)
    finally:
        server.stop()
    return out


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    # Resolve the VRAM cap: explicit flag wins; otherwise auto-detect.
    vram_cap_source = "explicit"
    vram_total_mb = None
    vram_used_mb = None
    vram_free_mb = None
    if args.vram_cap is not None:
        vram_cap = args.vram_cap
    else:
        try:
            vram_total_mb, vram_used_mb, vram_free_mb = _detect_vram_mb()
        except BenchError as e:
            print(f"moe-pick: {e}", file=sys.stderr)
            return 2
        # r20 (review point 7): base the auto cap on memory.free, not
        # memory.total — VRAM used by other processes is excluded from
        # the cap instead of merely warned about.
        vram_cap = vram_free_mb - args.vram_reserve_mb
        vram_cap_source = "auto"
        if vram_used_mb > args.vram_reserve_mb:
            print(f"moe-pick: warning: {vram_used_mb} MB VRAM already in use "
                  f"by other processes; the auto cap ({vram_cap} MB = free "
                  f"{vram_free_mb} - reserve {args.vram_reserve_mb}) already "
                  f"excludes it", file=sys.stderr)
        if vram_cap <= 0:
            print(f"moe-pick: auto VRAM cap {vram_cap} MB (free "
                  f"{vram_free_mb} - reserve {args.vram_reserve_mb}) is not "
                  "positive; pass --vram-cap explicitly", file=sys.stderr)
            return 2
        print(f"moe-pick: auto VRAM cap {vram_cap} MB "
              f"(free {vram_free_mb} - reserve {args.vram_reserve_mb}; "
              f"total {vram_total_mb}, used {vram_used_mb})",
              file=sys.stderr)

    engine_bin = _resolve_engine_bin(args.engine_bin)

    out_dir = args.out_dir or f"run-{time.strftime('%Y%m%d-%H%M%S')}"
    logs_dir = os.path.join(out_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    results_path = args.json or os.path.join(out_dir, "results.jsonl")

    try:
        model = load_model(args.model)
    except (ModelError, FileNotFoundError) as e:
        print(f"moe-pick: ingest failed: {e}", file=sys.stderr)
        return 2

    ub_grid = [int(x) for x in args.ub.split()]
    kv_grid = args.kv.split()
    spec_grid_source = "explicit"
    if args.spec_grid == "auto":
        spec_grid_source = "auto"
        if model.get("next_predict_count") and _engine_supports_spec(engine_bin):
            spec_grid = ["off", "mtp3cpu"]
            print("moe-pick: auto spec-grid [off, mtp3cpu] "
                  "(MTP model + engine spec support)", file=sys.stderr)
        else:
            spec_grid = ["off"]
            why = ("model has no MTP draft" if not model.get("next_predict_count")
                   else "engine --help shows no spec support")
            print(f"moe-pick: auto spec-grid [off] ({why})", file=sys.stderr)
    else:
        spec_grid = args.spec_grid.split()
    # r20 (review point 4): engines with -ctkd/-ctvd let the tool set the
    # draft KV cache type explicitly (sized at the candidate's KV type);
    # without them the engine's f16 default is assumed (r19).
    draft_ct_flags = _engine_supports_draft_cache_type(engine_bin)
    try:
        candidates = enumerate_candidates(
            model, vram_cap_mb=vram_cap, ctx=args.ctx,
            ub_grid=ub_grid, kv_grid=kv_grid,
            nkvo=args.nkvo, margin_mb=args.margin_mb,
            spec_grid=spec_grid, kv_spill=args.kv_spill,
            cpu_tensors=args.cpu_tensors,
            cpu_tensor_min_bytes=args.cpu_tensor_min_mb * 1024 ** 2,
            draft_cache_type_flags=draft_ct_flags)
    except PlacementError as e:
        print(f"moe-pick: placement failed: {e}", file=sys.stderr)
        return 2

    n_predict = args.n_predict if args.n_predict is not None else BENCH_N_PREDICT
    extra_flags = shlex.split(args.extra_flags)
    # Sampling protocol (r20, external review point 6): one protocol for
    # ALL candidates in a run so off-vs-spec comparisons stay valid.
    # Default is realistic sampling (temp 1.0 / top_p 0.95 / top_k 20) —
    # temp 0 inflated spec-decode speedups (draft acceptance is
    # sampling-dependent: measured 88.5% at temp 0 vs ~51% at temp 1.0
    # on Sage, +43% speedup evaporating to -3%). Recorded in the header.
    sampling = {"temperature": args.temperature,
                "top_p": args.top_p, "top_k": args.top_k}

    # -b (logical batch) caps -ub: n_ubatch = min(n_batch, n_ubatch)
    # (llama-context.cpp:321). Without -b, ub values above the default
    # batch (2048) are silently capped — ub=4096 candidates would be
    # duplicates of ub=2048 and waste benchmark time (external review,
    # r18). Default: -b max(ub grid), matching real-world usage
    # (-b 4096 -ub 2048); an explicit -b in --extra-flags wins.
    batch_size = max(ub_grid)
    batch_source = "auto-max-ub"
    if any(f.split("=")[0] in ("-b", "--batch", "--batch-size")
           for f in extra_flags):
        batch_size = None
        batch_source = "extra-flags"
    batch_flags = [] if batch_size is None else ["-b", str(batch_size)]

    # Session page-cache warm: read all shards once before benchmarking so
    # measured runs don't page-fault mid-generation (cold-start bias).
    warm_s = None
    if not args.fit_only and not args.no_warm and any(c["fits"] for c in candidates):
        print("moe-pick: warming page cache (reading all shards once)...",
              file=sys.stderr)
        warm_s = warm_page_cache(model["shards"])
        print(f"moe-pick: page cache warm in {warm_s:.1f}s", file=sys.stderr)

    machine = _machine_snapshot(args.hwprobe_bin) or {}

    # RAM bandwidth source: forced probe > explicit flag > auto probe > none.
    # --calibrate-bandwidth is tri-state: True=force, False=off, None=auto
    # (probe only when benchmarking and no bandwidth source is known).
    # Ceiling prediction (v1): needs a bandwidth source. VRAM defaults to
    # the hwprobe primary-GPU estimate when available; RAM comes from the
    # calibration probe or --bw-ram (hwprobe reports no RAM bandwidth
    # here). Resolved BEFORE calibration (r21): the probe's additive
    # correction needs BW_vram.
    bw_vram = args.bw_vram
    bw_vram_source = "flag" if bw_vram is not None else None
    if bw_vram is None:
        gpus = (machine.get("hwprobe") or {}).get("gpus") or []
        primary = next((g for g in gpus if g.get("primary")), gpus[0] if gpus else None)
        if primary and primary.get("bandwidth_gb_s"):
            bw_vram = primary["bandwidth_gb_s"]
            bw_vram_source = "hwprobe"
    bw_ram = args.bw_ram
    bw_ram_source = "flag" if bw_ram is not None else None
    calibration = None
    calibrate = args.calibrate_bandwidth
    should_calibrate = (calibrate is True) or (calibrate is None and bw_ram is None)
    if should_calibrate:
        skip_reason = None
        ot_probe_flags: list[str] = []
        probe_nkvo = False
        if args.fit_only or not any(c["fits"] for c in candidates):
            skip_reason = "fit-only or nothing fits"
        else:
            if args.cpu_tensors:
                for stem in find_cpu_tensor_stems(
                        model, args.cpu_tensor_min_mb * 1024 ** 2):
                    ot_probe_flags += ["-ot", f"{stem['pattern']}=CPU"]
            probe_nkvo = _probe_kv_overflows(candidates, model, args.ctx,
                                             kv_grid[0], args.margin_mb)
            if probe_nkvo:
                # Forcing the full KV cache into RAM can thrash when the
                # model (mmap/page-cache) plus KV exceeds RAM — found live:
                # Qwen4 29.8 GiB + 5.8 GiB KV vs 31 GiB RAM calibrated a
                # bogus 1.8 GB/s (thrash) instead of failing. Guard: skip
                # when model + KV would exceed 85% of RAM.
                ram_total = _ram_total_bytes()
                probe_kv = (kv_bytes(model, args.ctx, kv_grid[0])
                            + indexer_bytes(model, args.ctx, kv_grid[0]))
                ram_needed = model.get("size_bytes", 0) + probe_kv
                if ram_total is None:
                    skip_reason = "RAM size unknown; -nkvo probe unsafe"
                elif ram_needed > ram_total * 0.85:
                    skip_reason = (f"probe KV {probe_kv / 2**30:.1f} GiB in RAM "
                                   f"would thrash (model "
                                   f"{model.get('size_bytes', 0) / 2**30:.1f} GiB "
                                   f"+ KV vs RAM {ram_total / 2**30:.1f} GiB)")
        if skip_reason:
            print(f"moe-pick: bandwidth calibration skipped ({skip_reason})",
                  file=sys.stderr)
        else:
            if probe_nkvo:
                print("moe-pick: probe KV exceeds VRAM headroom -> probing "
                      "with -nkvo (KV in RAM)", file=sys.stderr)
            print("moe-pick: calibrating RAM bandwidth (experts-on-CPU probe)...",
                  file=sys.stderr)
            try:
                bw_ram, calibration = calibrate_bw_ram(
                    engine_bin, model, args.port,
                    ["-c", str(args.ctx), "-np", "1"] + batch_flags + extra_flags,
                    kv_grid[0], n_predict,
                    os.path.join(logs_dir, "calibration.log"),
                    ot_flags=ot_probe_flags, nkvo=probe_nkvo,
                    sampling=sampling, bw_vram_gbs=bw_vram)
            except BenchError as e:
                # A failed probe must not kill the run: continue without
                # ceiling data (same degrade-don't-guess philosophy as the
                # clock sampler).
                print(f"moe-pick: bandwidth calibration failed: {e} "
                      "(continuing without ceiling data)", file=sys.stderr)
            else:
                bw_ram_source = ("calibration" if calibrate is True
                                 else "auto-calibration")
                print(f"moe-pick: calibrated BW_ram = {bw_ram:.1f} GB/s "
                      f"(probe {calibration.get('decode_tps')} t/s"
                      + (f", implied {calibration['bw_ram_implied_gbs']} GB/s, "
                         f"{calibration['bw_correction']}"
                         if "bw_ram_implied_gbs" in calibration else "")
                      + ")", file=sys.stderr)

    ceiling_seq_len = args.ceiling_seq_len or n_predict
    if bw_ram is not None or bw_vram is not None:
        candidates = [annotate_candidate(
            model, c,
            nkvo=args.nkvo or c.get("kv_location") == "ram-spill",
            seq_len=ceiling_seq_len,
            bw_ram_gbs=bw_ram, bw_vram_gbs=bw_vram) for c in candidates]

    run_header = {
        "kind": "run", "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": {"path": model["path"], "identity": model["identity"],
                  "architecture": model["architecture"]},
        "engine": {"bin": engine_bin, "commit": _engine_commit(engine_bin),
                   "version": _engine_version(engine_bin),
                   "draft_cache_type_flags": draft_ct_flags},
        "machine": machine,
        "objective": args.objective, "ctx": args.ctx,
        "vram_cap_mb": vram_cap, "vram_cap_source": vram_cap_source,
        "vram_total_mb": vram_total_mb, "vram_used_mb": vram_used_mb,
        "vram_free_mb": vram_free_mb,
        "vram_reserve_mb": (args.vram_reserve_mb if vram_cap_source == "auto" else None),
        "nkvo": args.nkvo, "kv_spill": args.kv_spill,
        "cpu_tensors": args.cpu_tensors,
        "cpu_tensor_min_mb": args.cpu_tensor_min_mb, "port": args.port,
        "runs": args.runs, "cooldown_s": args.cooldown,
        "ub_grid": ub_grid, "kv_grid": kv_grid, "spec_grid": spec_grid,
        "spec_grid_source": spec_grid_source,
        "margin_mb": args.margin_mb, "limit": args.limit,
        "rounds": args.rounds, "order": args.order,
        "bench": {"n_predict": n_predict, "extra_flags": extra_flags,
                  "sampling": sampling,
                  "batch_size": batch_size, "batch_source": batch_source,
                  "warmup_runs": args.warmup_runs,
                  "page_cache_warm_s": (round(warm_s, 1) if warm_s is not None else None),
                  "bw_ram_gbs": bw_ram, "bw_ram_source": bw_ram_source,
                  "bw_vram_gbs": bw_vram, "bw_vram_source": bw_vram_source,
                  "ceiling_seq_len": ceiling_seq_len,
                  "calibration": calibration,
                  "prune_by_ceiling": args.prune_by_ceiling,
                  "prune_margin": args.prune_margin},
    }
    # Pre-flight VRAM measurement (r18, per-variant since r19): the analytic
    # budget folds compute buffers into margin_mb, but they are large and
    # grow with ctx/batch — measure instead of guessing. The MTP draft
    # context adds its own compute buffer and always-f16 KV cache (r19), so
    # the overhead is measured PER SPEC VARIANT: walk each variant's fitting
    # candidates from highest predicted need down (max 2 loads per variant,
    # 4 total); candidates that OOM at load are demoted with the measured
    # error; the first successful load of a variant yields its overhead,
    # applied conservatively to that variant's remaining fitting candidates.
    preflight = None
    if not args.fit_only and not args.no_preflight \
            and any(c["fits"] for c in candidates):
        pf_base = (["-c", str(args.ctx), "-np", "1"] + batch_flags
                   + (["-nkvo"] if args.nkvo else []) + extra_flags)
        MiB = 1024 ** 2

        def need_bytes(c):
            return (c["resident_bytes"] + c["kv_bytes"]
                    + c.get("indexer_bytes", 0)
                    + c.get("draft_kv_bytes", 0)
                    + c.get("draft_indexer_bytes", 0))

        by_variant = {}
        # r20 (review point 3a): probe the LARGEST ub first within each
        # variant — compute buffers grow with ub, so an overhead measured
        # at a small ub would be too small for larger-ub candidates.
        # Applying the largest-ub overhead to all candidates of the
        # variant is conservative in the safe direction (may over-demote
        # small-ub candidates, never under-demote large-ub ones).
        for c in sorted((c for c in candidates if c["fits"]),
                        key=lambda c: (-c["ub"], -need_bytes(c))):
            by_variant.setdefault(c["spec"], []).append(c)
        attempts = []
        overhead_by_variant = {}
        n_attempts = 0
        for variant, group in by_variant.items():
            for worst in group[:2]:
                if n_attempts >= 4:
                    break
                n_attempts += 1
                print(f"moe-pick: pre-flight VRAM check (candidate {worst['id']}, "
                      f"k={worst['ncmoe']} {worst['spec']})...", file=sys.stderr)
                pf = _preflight_vram(
                    engine_bin, model, args.port, pf_base, worst,
                    os.path.join(logs_dir, f"preflight-{worst['id']}.log"),
                    sampling=sampling)
                attempts.append(pf)
                if pf["load_ok"]:
                    overhead_by_variant[variant] = pf["overhead_mb"]
                    break
                worst["fits"] = False
                worst["flags"] = []
                worst["notes"] = (worst["notes"] + " " if worst["notes"] else "") + \
                    f"pre-flight: load failed ({pf['error']}) — demoted"
                print(f"moe-pick: pre-flight: candidate {worst['id']} failed to "
                      f"load ({pf['error']}) — demoted", file=sys.stderr)
        preflight = {"attempts": attempts,
                     "overhead_mb_by_variant": overhead_by_variant}
        run_header["preflight"] = preflight
        for variant, overhead_mb in overhead_by_variant.items():
            if overhead_mb is None:
                continue
            effective_margin = max(args.margin_mb, overhead_mb)
            if effective_margin > args.margin_mb:
                print(f"moe-pick: pre-flight measured {overhead_mb} MB VRAM "
                      f"overhead ({variant}) > margin {args.margin_mb} MB "
                      f"— adjusting fit decisions", file=sys.stderr)
            cap_bytes = vram_cap * MiB
            for c in candidates:
                if not c["fits"] or c["spec"] != variant:
                    continue
                if need_bytes(c) + effective_margin * MiB > cap_bytes:
                    c["fits"] = False
                    c["flags"] = []
                    c["notes"] = (c["notes"] + " " if c["notes"] else "") + \
                        (f"pre-flight: measured overhead {overhead_mb} MB "
                         f"(compute buffers, {variant}) exceeds margin "
                         f"{args.margin_mb} MB; adjusted need exceeds cap")
        if attempts and not any(pf["load_ok"] for pf in attempts):
            print(f"moe-pick: warning: all pre-flight loads failed; analytic "
                  f"fit decisions kept for the un-probed candidates — raise "
                  f"--margin-mb if visits OOM", file=sys.stderr)
        n_fit = sum(1 for c in candidates if c["fits"])
        if attempts:
            print(f"moe-pick: {n_fit}/{len(candidates)} candidates fit after "
                  f"pre-flight adjustment", file=sys.stderr)

    with open(results_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(run_header) + "\n")
        for c in candidates:
            rec = dict(c)
            rec["kind"] = "candidate"
            f.write(json.dumps(rec) + "\n")

    feasible = [c for c in candidates if c["fits"]]
    print(f"moe-pick: {len(feasible)}/{len(candidates)} candidates fit under "
          f"{vram_cap} MB VRAM cap", file=sys.stderr)

    if not args.fit_only and feasible:
        if args.limit is not None:
            feasible = feasible[: args.limit]
        prefill_prompt = None
        if args.prefill_file:
            with open(args.prefill_file, encoding="utf-8") as f:
                prefill_prompt = f.read()
        base_flags = (["-c", str(args.ctx), "-np", "1"] + batch_flags
                      + (["-nkvo"] if args.nkvo else []) + extra_flags)
        by_id = {c["id"]: c for c in candidates}
        plan = make_order([c["id"] for c in feasible], strategy=args.order,
                          rounds=args.rounds)
        decode_samples = {}  # cid -> [decode_tps of successful run records]

        def best_measured_tps():
            meds = [statistics.median(v) for v in decode_samples.values() if v]
            return max(meds) if meds else None

        with open(results_path, "a", encoding="utf-8") as f:
            for order, cid in enumerate(plan):
                cand = dict(by_id[cid])
                if args.prune_by_ceiling and should_prune(
                        cand, best_measured_tps=best_measured_tps(),
                        margin=args.prune_margin,
                        already_measured=bool(decode_samples.get(cid))):
                    best = best_measured_tps()
                    rec = {"kind": "measure", "candidate_id": cid, "order": order,
                           "phase": "pruned", "run": None,
                           "ceiling_tps": cand.get("ceiling_tps"),
                           "best_measured_tps": best,
                           "prune_margin": args.prune_margin, "error": None,
                           "note": (f"ceiling {cand['ceiling_tps']:.1f} t/s < best measured "
                                    f"{best:.1f} t/s x (1 - {args.prune_margin})")}
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    print(f"moe-pick: visit {order + 1}/{len(plan)} (candidate {cid}) "
                          f"pruned by ceiling ({rec['note']})", file=sys.stderr)
                    continue
                cand["n_predict"] = n_predict
                cand["log_path"] = os.path.join(
                    logs_dir, f"candidate-{cid}-visit-{order}.log")
                server = Server(engine_bin, model["path"], port=args.port,
                                base_flags=base_flags, sampling=sampling)
                try:
                    records = run_candidate(
                        server, cand, runs=args.runs, cooldown_s=args.cooldown,
                        clock_sampler=ClockSampler(), prefill_prompt=prefill_prompt,
                        warmup_runs=args.warmup_runs)
                except BenchError as e:
                    records = [_error_record(cid, order, str(e))]
                for rec in records:
                    rec["order"] = order
                    f.write(json.dumps(rec) + "\n")
                    if (rec.get("phase") == "run" and not rec.get("error")
                            and rec.get("decode_tps") is not None):
                        decode_samples.setdefault(cid, []).append(rec["decode_tps"])
                f.flush()
                print(f"moe-pick: visit {order + 1}/{len(plan)} "
                      f"(candidate {cid}) done", file=sys.stderr)

    try:
        front, recommended_cmd = write_report_and_recommend(
            results_path, os.path.join(out_dir, "report.md"), args.objective)
    except ReportError as e:
        print(f"moe-pick: report failed: {e}", file=sys.stderr)
        return 2
    print(f"moe-pick: report at {os.path.join(out_dir, 'report.md')}; "
          f"Pareto front: {front}", file=sys.stderr)
    if recommended_cmd:
        # Also print to the terminal (stdout, so `2>/dev/null` yields just
        # the pasteable command); the report file carries it too.
        print("moe-pick: recommended command:", file=sys.stderr)
        print(recommended_cmd)
    return 0
