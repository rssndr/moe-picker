# moe-picker

[![PyPI](https://img.shields.io/pypi/v/moe-picker.svg)](https://pypi.org/project/moe-picker/)

Pick the best llama.cpp offload flags for an MoE GGUF under your VRAM cap —
enumerates candidates, benchmarks them, recommends a command.

Python 3 stdlib only. Docs: [ARCHITECTURE](docs/ARCHITECTURE.md) ·
[NOTES](docs/NOTES.md) (design rationale + validation log) ·
[SPEC](docs/SPEC.md) (module interfaces + revision history).

## Requirements

- An MoE GGUF with routed experts (shared experts supported; hybrid
  attention/recurrent layouts supported)
- A recent llama.cpp build with `-ncmoe`/`-cmoe` support
- An NVIDIA GPU with `nvidia-smi`
- python3 >= 3.10 (stdlib only — zero third-party dependencies)

## Installation

Run straight from the repo (no install needed):

```bash
./moe-pick --model model.gguf --ctx 32768
```

Or install the package (provides the `moe-pick` command everywhere).
On externally-managed systems (Arch, Debian, ... — PEP 668) use
`pipx` or a venv, not system pip:

```bash
pipx install .            # from a repo checkout (pipx manages a venv for you)
# or
python3 -m venv .venv && .venv/bin/pip install .
```

For development, an editable install tracks your working tree:

```bash
.venv/bin/pip install -e .
```

## Quick start

```bash
moe-pick --model model.gguf --ctx 32768 --engine-bin ~/llama.cpp/build/bin
# (or ./moe-pick from a repo checkout, without installing)
```

Only `--model` is required (`--ctx` can be derived from an llmp usage
summary, see below). VRAM cap, spec-decode grid, CPU-tensor offload and
RAM bandwidth are auto-detected; every auto-resolution is recorded in
the run header. Use `--fit-only` first to see the feasible frontier
without loading anything.

### Deriving ctx and objective from real usage (llmp)

If you record your actual workload with [llmp](https://github.com/rssndr/llmp)
(`llmp proxy` in front of your server, then `llmp usage-summary recording.jsonl
--json > summary.json`), the picker can derive its usage choices from
that recording instead of guessing:

```bash
moe-pick --model model.gguf --usage-summary summary.json
```

- `--ctx` ← `ctx_need_tokens` percentile (default p90; `--ctx-percentile
  p50|p90|p99|max`), rounded up to the next 1024 — prompt *plus*
  completion tokens, the context a request actually occupies.
- `--objective` ← `prefill_share` (share of wall time spent prefilling):
  ≤0.25 → decode, <0.5 → balanced, ≥0.5 → prefill. A derived `prefill`
  objective needs `--prefill-file` (prefill probes) — the picker says so
  instead of producing an empty report.
- `--np` ← `peak_concurrent_requests` (simultaneous in-flight
  requests; avoids queueing) by default, or `peak_parallel_conversations`
  with `--np-from conversations` (one slot per active conversation;
  keeps each conversation's prefix cached between requests, avoiding
  cross-conversation eviction — at the cost of more KV memory; llmp
  documents this number as an estimate). Each slot gets ctx/np tokens
  (engine-verified), so a derived `--ctx` is per-request need × np —
  and an explicit `--ctx` with derived np warns loudly when the
  per-slot context would truncate your workload.
- If the per-slot context exceeds the model's training context
  (`context_length`), the picker warns: this engine build caps slot
  context there, so requests would truncate (recorded as
  `slot_ctx_capped_at` in the header).
- Explicit `--ctx` / `--np` / `--objective` always win; every
  derivation is recorded in the run header (`ctx_source`, `np_source`,
  `objective_source`, `slot_ctx`, `usage_summary`). Without a summary
  everything works as before and the default objective stays labelled
  a guess.

## Usage

```bash
moe-pick --model MODEL.gguf [--ctx CTX] [--np N] \
  [--usage-summary FILE] [--usage-model NAME] [--ctx-percentile p90] \
  [--np-from requests|conversations] \
  [--engine-bin DIR_OR_BINARY] [--vram-cap MB] [--vram-reserve-mb 512] \
  [--ub "1024 2048 4096"] [--kv "q8_0 q4_0"] [--margin-mb 512] \
  [--spec-grid auto|"off mtp1cpu mtp3cpu mtp3gpu"] \
  [--runs 3] [--rounds 2] [--cooldown 20] [--warmup-runs 1] \
  [--n-predict 64] [--temperature 1.0] [--top-p 0.95] [--top-k 20] \
  [--seed 42] [--prompt-file FILE] \
  [--limit N] [--objective decode|balanced|prefill|load] \
  [--nkvo] [--kv-spill] [--no-cpu-tensors] [--cpu-tensor-min-mb 512] \
  [--prefill-file FILE] [--extra-flags "-fa on -b 4096"] \
  [--no-preflight] [--fit-only] [--no-warm] [--out-dir DIR] \
  [--bw-ram 18] [--bw-vram 300] [--ceiling-seq-len 128] \
  [--calibrate-bandwidth|--no-calibrate-bandwidth] \
  [--prune-by-ceiling] [--prune-margin 0.15] [--port PORT]
```

Run `moe-pick --help` for the full flag reference. Outputs (in
`--out-dir`, default `run-<timestamp>`): `results.jsonl` (machine-readable
run record), `report.md` (Pareto front + recommended command, also printed
to the terminal), `logs/` (per-candidate server stderr).

## What it does

`ingest → placement model → benchmark protocol → report`

1. **Ingest** — GGUF metadata + tensor inventory, multi-shard sha256
   identity, fail-loudly on unknown architectures/types/tensor patterns.
2. **Placement model** — analytic byte accounting (probe-verified against
   the engine's own memory breakdown); prunes the ncmoe × ub × KV × spec
   grid against the VRAM cap *before* any model is loaded.
3. **Benchmark protocol** — session page-cache warm, bandwidth
   calibration, pre-flight VRAM measurement, warmup discarded, N measured
   runs, cooldown, `nvidia-smi` clock/VRAM/throttle sampling, interleaved
   candidate ordering (thermal discipline).
4. **Report** — Pareto front per objective, dominated/excluded candidates
   with reasons, KV=q4_0 quality caveats, recommended command.

## Key behaviors

- **Auto VRAM cap** — nvidia-smi `memory.free` minus `--vram-reserve-mb`
  (default 512 MB): VRAM used by other processes is excluded from the cap,
  not just warned about (total/used/free all recorded in the header).
- **Pre-flight VRAM check** (default on, `--no-preflight` to skip) — the
  analytic budget folds compute buffers into `--margin-mb`, but they are
  large and grow with ctx/batch/ub. Before benchmarking, the picker loads
  the largest-ub, highest-need fitting candidate of each spec variant
  (max 2 per variant, 4 total), runs one warmup completion whose prompt
  fills the largest batch (sized in tokens via the server's /tokenize
  endpoint, so CUDA's large-batch working memory is actually allocated),
  measures the VRAM peak, demotes candidates that OOM at load, and
  adjusts the remaining fit decisions by the measured overhead. Adds one
  server load per variant to a run. At very large ctx the default margin
  can still be too small — raise `--margin-mb` if visits OOM.
- **Bandwidth ceiling** — with `--bw-ram`/`--bw-vram` (auto-calibrated by
  default), every candidate gets a predicted decode ceiling; the report
  shows a `vs ceiling` column. ≥90% of ceiling means bandwidth-bound:
  stop tuning flags. The model is additive (t = ram/BW_ram +
  vram/BW_vram) and calibration is three-probe (r23): both bandwidths
  are solved from measurements (median of 3 runs per probe) and the
  solve is verified by its residual — fit error >5% skips ceilings with
  a reason — so no `--bw-ram`/`--bw-vram` guessing is needed on default
  runs. **Validation scope: short sequences
  (<=32k context) on 35B-class hybrid MoE models** — k-sweep-verified
  on Sage and Qwen4 (r21/r22). At long sequence lengths attention
  compute adds an unmodeled term (measured: ~17% t/s drop at 60k
  context), so treat ceilings at long ctx as optimistic estimates.
  If calibration cannot measure both bandwidths (e.g. fit-only runs),
  ceilings are skipped with an explicit reason rather than guessed
  from peak bandwidth figures. `--prune-by-ceiling` (default off)
  skips visits of candidates far below the best measured t/s.
- **Auto `-ot` CPU tensors** (default on) — detects large always-resident
  global tensors (≥ `--cpu-tensor-min-mb`) and emits `-ot <stem>=CPU`
  variants with exact byte math. `token_embd.weight` is always CPU-resident
  in llama.cpp and is never counted against VRAM.
- **Spec-decode grid** (default `auto`) — `["off", "mtp3cpu"]` when the
  model has MTP layers and the engine advertises spec support. The draft
  context's KV cache type is set explicitly per candidate (`-ctkd/-ctvd`
  = the candidate's KV type) on engines that support those flags; on
  engines without them the engine's f16 default is assumed and sized
  accordingly (the draft default is f16 regardless of `--cache-type-k/v`).
- **Hybrid models** — KV cache bytes count attention layers only
  (derived from metadata + tensor inventory, probe-verified); recurrent
  (SSM) state is a fixed per-sequence allocation absorbed by the margin.
  Sliding-window-attention and MLA models fail loudly at ingest.
- **Port safety** — refuses to start on a busy port and verifies the
  responding server's identity (`/props` model path) after `/health`.
- **`-b`/`-ngl`** — `-b` defaults to max(ub grid) (llama.cpp caps ubatch
  at batch); `-ngl` is layers+1 per model. Explicit `-b` in
  `--extra-flags` wins.

## Scope and limits

- Supported: routed experts (`-ncmoe`/`-cmoe`) and shared experts, hybrid
  attention/recurrent layouts, KV quants, `-nkvo`, `--kv-spill` (opt-in;
  needs an engine with auto-KV-offload), spec-decode MTP variants, auto
  `-ot` CPU-tensor stems, bandwidth ceiling + calibration, pre-flight VRAM
  measurement.
- Fail loudly (by design): latent/MLA experts, dense models, SWA models,
  unknown architectures/ggml types, per-layer array attention metadata,
  head_dim metadata-vs-shape conflicts.
- Known limits: compute buffers at large ctx can exceed a flat
  `--margin-mb` (pre-flight measures them per spec variant; fit-only is
  analytic and optimistic at long ctx); the decode ceiling ignores
  attention compute at long sequence lengths; RAM capacity itself is not
  modeled. Benchmark sampling defaults to realistic settings
  (temp 1.0/top_p 0.95/top_k 20, `--temperature 0` restores the legacy
  protocol); runs before r20 used temperature 0, which inflated
  spec-decode speedups (draft acceptance is sampling-dependent — measured
  on Sage: +43% at temp 0 vs -3% at temp 1.0).
- Multi-request concurrency is not benchmarked (visits are single
  requests; `-np` sizes capacity, measured t/s is per request). See
  `docs/ARCHITECTURE.md` Phasing.

## Protocol honesty

Absolute t/s numbers are only comparable within the same protocol.
Generation length, loading strategy, `-fa`, `-b` and sampling settings all
change absolute numbers and are recorded in the run header
(`bench.n_predict`, `bench.extra_flags`, `bench.sampling`, …). To reproduce real-world
numbers, match your usual flags via `--extra-flags`. **Always benchmark
the binary you actually run** — a Debug build measured 4× slower than the
release build on identical flags.

## Development

```bash
python3 -m unittest discover -s tests -t .
```

Every run records model identity (multi-shard sha256), engine commit, and
a machine snapshot in `results.jsonl` — cross-run comparisons stay honest.
