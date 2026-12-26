# moe-picker

Recommend llama.cpp flags for an MoE GGUF under a VRAM cap. **v2 built and
verified on real hardware** (through r16). Design spec:
`docs/ARCHITECTURE.md` · why + validation log: `docs/NOTES.md` ·
module interfaces + revision history: `docs/SPEC.md`.

## Usage

```bash
./moe-pick --model MODEL.gguf --ctx 32764 \
  [--engine-bin ~/llama.cpp/build/bin] \
  [--ub "1024 2048 4096"] [--kv "q8_0 q4_0"] \
  [--runs 3] [--cooldown 20] [--rounds 2] [--nkvo] [--kv-spill] \
  [--warmup-runs 1] [--no-cpu-tensors] [--cpu-tensor-min-mb 512] \
  [--n-predict 256] [--extra-flags "-fa on -b 4096"] \
  [--objective decode|balanced|prefill|load] \
  [--prefill-file ~/projects/bench/engine-comparison/prefill.txt] \
  [--vram-cap 7750] [--vram-reserve-mb 512] \
  [--limit N] [--fit-only] [--no-warm] [--out-dir DIR] [--margin-mb 512] \
  [--bw-ram 18] [--bw-vram 300] [--ceiling-seq-len 128] \
  [--calibrate-bandwidth|--no-calibrate-bandwidth] \
  [--prune-by-ceiling] [--prune-margin 0.15] \
  [--spec-grid auto|"off mtp1cpu mtp3cpu mtp3gpu"]
```

Outputs (in `--out-dir`, default `run-<timestamp>`): `results.jsonl`
(machine-readable run record), `report.md` (Pareto front + pasteable
recommended command), `logs/` (per-candidate server stderr).

`--vram-cap` is optional: omitted, it auto-detects nvidia-smi
`memory.total` minus `--vram-reserve-mb` (default 512 MB) — note
nvidia-smi's total can exceed CUDA-usable VRAM by a few hundred MB
(driver-reserved; 8192 vs 7839 on this machine), which the reserve
covers. The resolved cap, source, total and reserve are recorded in the
run header and shown in the report. `--model` and `--ctx` remain
required (usage choices, not hardware facts).

`--fit-only` enumerates the feasible frontier and writes the report without
loading any model — useful for checking pruning before spending load time.

**Protocol honesty:** absolute t/s numbers are only comparable within the
same protocol. Tested on this machine (experiment A, one server load):
generation length 64→1024 tokens made **no measurable difference** to
sustained decode t/s — but `--n-predict` is still recorded
(`bench.n_predict`) so runs stay comparable. Loading strategy
(`--extra-flags "--load-mode none"` etc.), `-fa`, and `-b` also change
absolute numbers and are recorded (`bench.extra_flags`, `margin_mb`, …).
To reproduce real-world usage numbers, match your usual flags via
`--extra-flags`. **Always benchmark the binary you actually run** — a
Debug build with SIMD disabled measured 4× slower than the release build
on identical flags (found the hard way).

**Ceiling (v1):** with `--bw-ram`/`--bw-vram`, every candidate
gets a predicted decode ceiling (`ceiling_tps`, binding side); the report
shows a `vs ceiling` column and a verdict — ≥90% of ceiling means
bandwidth-bound ("stop tuning flags; levers: smaller quant, more VRAM,
lower ncmoe"). Validated on this machine: implied BW_eff is 17.7–19.0 GB/s
across the k-curve, so `--bw-ram 18` is a good default here.
`--calibrate-bandwidth` measures it actively (one extra server load,
experts on CPU; live value 20.1 GB/s) — since r15 this probe also runs
**automatically** when benchmarking with no known bandwidth source
(`--no-calibrate-bandwidth` disables; explicit `--bw-ram` wins over
auto, `--calibrate-bandwidth` forces over everything). A failed probe
degrades gracefully: the run continues without ceiling data. Since r16
the probe also carries the detected `-ot` CPU-tensor flags, switches to
`-nkvo` when its KV cache would exceed VRAM headroom, and is **skipped**
with an explicit message when model + probe KV would exceed 85% of RAM
(page-cache thrash guard — a thrashing probe reports bogus bandwidth
instead of failing). Opt-in `--prune-by-ceiling` skips
remaining visits of already-measured candidates whose ceiling is more than
`--prune-margin` (default 15%) below the best measured t/s — candidates
without ceiling data are never pruned. v1 complete: ceiling model
validated against the live k-curve and cross-checked against llama-bench
(server telemetry within ~6% — see docs/NOTES.md validation log).

**Auto -ot variants (v2.3, default ON since r15):** detects large
always-resident global tensors (>= `--cpu-tensor-min-mb`, default 512 MB)
and emits `-ot <stem>=CPU` variants with exact byte math — e.g. Qwen4's
10.73 GiB `per_layer_token_embd`, which no -ngl/-ncmoe flag moves
(0/126 -> 9/84 fitting candidates live; 48/504 with all auto-defaults).
`--no-cpu-tensors` disables. Per-token embedding row reads from RAM are
negligible next to expert streaming; RAM capacity itself is not modeled.
Combinations of multiple stems are not enumerated.

**Spec decode (v2 part 1, auto since r15):** `--spec-grid` defaults to
`auto` — `["off", "mtp3cpu"]` when the model has MTP
(`next_predict_count > 0`) AND the engine's `--help` advertises spec
support (probed, so incapable engines fall back to `["off"]` without
wasting visits); explicit grids override. The draft's own KV cache is
added to the VRAM budget. Live on Sage-A1.5: **off 36.7 t/s → mtp3cpu 48.3 t/s (+32%)**
at k=32 — spec candidates carry no ceiling annotation (a predictive
spec ceiling would require guessing cost ratios; the report instead
shows measured draft acceptance and realized speedups vs the same-config
off candidate). See results/spec-grid-demo/.

**Session warm:** before benchmarking, the picker reads every model shard
once (`bench.page_cache_warm_s` in the header) so measured runs don't
page-fault mid-generation — the first visits of a session otherwise run
~15% cold (found in the k-sweep: first visits depressed, warm repeats
fastest). Skip with `--no-warm`.

## Pipeline

`ingest → placement model → benchmark protocol → report`

1. **Ingest** — GGUF metadata + tensor inventory, multi-shard sha256
   identity, fail-loudly on unknown architectures/types/tensor patterns.
2. **Placement model** — analytic byte accounting; prunes the ncmoe × ub ×
   KV grid against the VRAM cap *before* any model is loaded.
3. **Benchmark protocol** — warmup discarded, N measured runs, cooldown,
   `nvidia-smi` clock/VRAM/throttle sampling, interleaved candidate
   ordering (thermal discipline), optional long-prompt prefill probe.
4. **Report** — Pareto front per objective, dominated/excluded candidates
   with reasons (feasible-but-unvisited candidates are labelled
   "not benchmarked (--limit N)"), KV=q4_0 quality caveats, recommended
   command — written to `report.md` **and printed to the terminal**.

## Scope

- Supported: routed experts (`-ncmoe`/`-cmoe`) **and shared experts**
  (`ffn_*_shexp` stay GPU-resident under `-ncmoe` — verified against
  `LLM_FFN_EXPS_REGEX`, `common/common.h:1330`; their bytes join the
  always-resident base), KV quants, `-nkvo`, `--kv-spill`, spec-decode
  variants, auto `-ot` CPU-tensor stems, bandwidth ceiling + calibration,
  head_dim cross-checked against tensor shapes.
- Fail loudly (by design): latent/MLA experts, dense models, unknown
  architectures/ggml types, head_dim metadata-vs-shape conflicts.
- Not yet: llmp-derived objectives (v3, deferred). See
  `docs/ARCHITECTURE.md` Phasing.

## Development

python3 stdlib only. Tests:

```bash
python3 -m unittest discover -s tests -t .
```

## Notes

- Run from a normal shell. If launched from an app that injects its own
  `LD_LIBRARY_PATH` (e.g. Vibe Desktop's agent environment), strip it or
  the engine binary may fail to start:
  `env -u LD_LIBRARY_PATH ./moe-pick ...`
- Every run records model identity (multi-shard sha256), engine commit, and
  a machine snapshot in `results.jsonl` — cross-run comparisons stay honest.
