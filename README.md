# moe-picker

Recommend llama.cpp flags for an MoE GGUF under a VRAM cap. **v0.1 built and
verified on real hardware.** Spec: `ARCHITECTURE.md` · why: `NOTES.md` ·
module interfaces: `V0-BUILD.md`.

## Usage

```bash
./moe-pick --model MODEL.gguf --vram-cap 7750 --ctx 32764 \
  [--engine-bin ~/projects/llama.cpp/build/bin] \
  [--ub "1024 2048 4096"] [--kv "q8_0 q4_0"] \
  [--runs 3] [--cooldown 20] [--rounds 2] [--nkvo] \
  [--n-predict 256] [--extra-flags "-fa on -b 4096"] \
  [--objective decode|balanced|prefill|load] \
  [--prefill-file ~/projects/bench/engine-comparison/prefill.txt] \
  [--limit N] [--fit-only] [--out-dir DIR] [--margin-mb 512]
```

Outputs (in `--out-dir`, default `run-<timestamp>`): `results.jsonl`
(machine-readable run record), `report.md` (Pareto front + pasteable
recommended command), `logs/` (per-candidate server stderr).

`--fit-only` enumerates the feasible frontier and writes the report without
loading any model — useful for checking pruning before spending load time.

**Protocol honesty:** absolute t/s numbers are only comparable within the
same protocol. Generation length (`--n-predict`, default 64) matters a lot —
short generations understate sustained speed because per-run fixed overheads
(CUDA graph capture, request setup) don't amortize. Loading strategy
(`--extra-flags "--load-mode none"` etc.), `-fa`, and `-b` also change
absolute numbers. The run header records all of these (`bench.n_predict`,
`bench.extra_flags`, `margin_mb`, …) so runs stay comparable and
honest. To reproduce real-world usage numbers, match your usual flags via
`--extra-flags` and use a realistic `--n-predict`.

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
   with reasons, KV=q4_0 quality caveats, recommended command.

## Scope (v0.1)

- Supported: routed experts (`-ncmoe`/`-cmoe`) **and shared experts**
  (`ffn_*_shexp` stay GPU-resident under `-ncmoe` — verified against
  `LLM_FFN_EXPS_REGEX`, `common/common.h:1330`; their bytes join the
  always-resident base), KV quants, `-nkvo`, head_dim cross-checked against
  tensor shapes.
- Fail loudly (by design): latent/MLA experts, dense models, unknown
  architectures/ggml types, head_dim metadata-vs-shape conflicts.
- Not yet: bandwidth ceiling model + calibration (v1), spec-decode (v2),
  llmp-derived objectives (v3). See `ARCHITECTURE.md` Phasing.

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
