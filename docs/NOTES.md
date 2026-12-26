# MoE flag picker — notes

Design notes for the planned picker: given a MoE GGUF + VRAM cap + context
goal, recommend the best llama.cpp flags. **Discussion stage, nothing
built.** Detailed design: `ARCHITECTURE.md` (this folder).

## The question

For an MoE model on a VRAM-constrained machine (target: 8 GB VRAM laptop +
32 GB RAM), which llama.cpp flags give the best *sustained* speed?
Placement (`-ncmoe`/`-cmoe`/`-ngl`/`-ot`), batch (`-b`/`-ub`), KV quant,
context, spec-decode.

## Does anything like it exist?

- *In the bench collection:* closest is `ctx256k-sweep.sh` — its fit stage
  explores NCMOE under a VRAM cap and picks a winner with a single score
  (`max(decode_tps + prefill_tps/100)`) plus "lowest fitting ncmoe". A
  seed, not a picker: single objective, no run metadata, no thermal
  discipline, Qwen4-flavored defaults. `engine-comparison` deliberately
  avoids tuning flags ("let it place tensors").
- *Upstream:* nothing. llama.cpp's `tools/tuning` is now a Metal *kernel*
  tuner; the old serving-flag tuner is gone. No maintained community tool
  known (not exhaustively verified).

## Feasible? Very — arguably the highest-value gap for this machine.

1. Search space is small and structured: tens-to-hundreds of configs,
   mostly ordinal.
2. Most candidates are prunable analytically before benchmarking: GGUF
   metadata (`expert_count`, `expert_feed_forward_length`, `block_count`,
   …) → resident/active bytes per placement → filter by VRAM cap + KV
   headroom.
3. The bandwidth-ceiling insight is the differentiator: experts in RAM ⇒
   decode is RAM-bandwidth-bound, ceiling ≈ effective bandwidth ÷ active
   bytes/token. Near the ceiling ⇒ "stop tuning, this is the wall".
   (`hwprobe` reports bandwidth — but as a vendor/spec *estimate*; calibrate
   if precision matters.)
4. ~60% of the fit→bench→report loop already exists in ctx256k-sweep.

## Honest difficulties

- **Laptop thermals** — the big one. Burst vs sustained: cold-run benches
  overfit to boost clocks; the "winner" becomes whichever config throttles
  least. Needs multi-run medians, cooldown gaps, clock sampling, and
  interleaved candidate ordering (A-B-A-B) — in the protocol since v0,
  because retrofitting ordering later invalidates comparability.
- **Objective ambiguity** — interactive decode ≠ agent prefill-heavy ≠
  long-context batch. Without a stated goal the picker optimizes the wrong
  thing. (Interface fix below.)
- **`-ot` regex space is large** — restrict to known patterns (experts→CPU,
  first-k/last-k layers), don't explore blindly.
- **Flag churn** — `-cmoe`/`-ncmoe`/`--spec-draft-cpu-moe` are recent
  additions; keep the probe thin, results as data.
- **KV quant is not quality-neutral** — q4_0 KV changes output quality;
  the report must state that, not hide it behind a speed number.
- **Server telemetry vs raw ceiling** — llama-server t/s includes
  HTTP/scheduling overhead; comparing it to a raw bandwidth ceiling
  conflates protocol overhead with model efficiency. v1 cross-checks with
  `llama-bench` pure decode before trusting "vs ceiling" ratios.
- **Split GGUFs** — file identity must hash all shards in order; the
  collection's own default model is 2-shard, so single-file sha256 is
  ambiguous.
- **KV offload (`-nkvo`)** — keeping the KV cache on CPU changes both the
  VRAM budget and the RAM-bandwidth ceiling; v0 fixes one setting
  (default off) and records it rather than adding it to the grid.
  Pre-v0 correction, verified in llama.cpp `common/arg.cpp`: `--cache-ram N`
  is the server *prompt* cache, not KV spill; the KV-to-CPU lever is
  `-nkvo`/`--no-kv-offload`.
- **Shared experts** — every MoE model in the collection has them
  (qwen35moe/qwen4exp, shared_ffn=512), so v0's fail-loudly rejected all
  real models. Verified in llama.cpp source: the -ncmoe/-cmoe override
  regex matches routed `*_exps` only, so shared experts stay on GPU —
  v0.1 adds their bytes to the always-resident base. Latent (MLA) experts
  still fail loudly.
- **Spec-decode multiplies the space** (draft placement too) — phase 2,
  off by default.

## Verdict

A focused tool, not a research project: "given GGUF + VRAM cap + context
goal → Pareto-optimal llama-server commands with measured medians and a
bandwidth explanation." Weeks, not months. The modeling is arithmetic; the
loop exists; the hard part (thermally honest measurement) is a discipline
problem, already half-solved by separating fit from bench in the sweep.
Pre-v0 review pass: interleaved ordering, multi-shard identity, and the
server-overhead caveat moved into the v0 spec — cheap now, invalidating
later. Build-time correction (Task B subagent, verified against source):
`--cache-ram` is the prompt cache, `-nkvo` is the KV-offload lever, and
the Stage 2 resident formula had k / L−k swapped.

## Interface (contract with llmp)

llmp (`~/projects/llmp`) is the *passive observation* project; this picker
is the *active probing* side of the bench collection. Planned hand-offs
(not built; llmp's side is in `~/projects/llmp/docs/deepening.md`):

1. **Objective inputs (v3).** llmp's real context-length distribution and
   prefill/decode balance become the picker's `--ctx` target and objective
   weights. llmp says *what to optimize for*; the picker optimizes.
2. **Shared record format (candidate).** llmp's JSONL as the collection-wide
   results format, so passive sessions and active benches live in one
   history.

The picker consumes llmp data if present; it must work without it — v0–v2
run on a default objective (decode-dominant), labelled in the report as a
guess.

## Validation log (v1)

- **Engine-binary incident (resolved):** early benchmarks used
  `~/projects/llama.cpp/build/bin` (Debug, no SIMD) instead of the distro
  `/usr/sbin/llama-server` — 8 vs 34 t/s on identical input. Run headers now
  record engine bin+commit+version; always check `bench.engine` first.
- **Ceiling model vs live k-curve:** implied BW_eff 17.7–19.0 GB/s across
  k=33..39 (±4%) → decode is RAM-bandwidth-bound. `--calibrate-bandwidth`
  probe (experts-on-CPU regime) measures 20.1 GB/s, consistent.
- **Server telemetry vs llama-bench** (`results/llama-bench-crosscheck/`):
  back-to-back, same configs (Tiel, ub 2048, q8_0 KV, -t 12 pinned both
  sides), distro binaries. Server `/completion` `predicted_per_second` vs
  llama-bench `tg256`: k=34 → 36.93 vs 39.15 t/s (94%), k=36 → 35.96 vs
  36.74 (98%), k=38 → 34.90 vs 34.68 (101%). Telemetry is honest within
  ~6%; the small low-k deficit is server/scheduling overhead. Note:
  llama-bench has no `-c` (KV sized from benchmark lengths) — fine for
  decode comparison since attention reads only the used sequence.
- **Ambient load moves absolute numbers ~20% between sessions**; the run
  header records `machine.loadavg` for exactly this reason. Compare
  candidates within a run, not across runs.
- **v2 scout — MTP spec decoding on the RELEASE binary** (`results/spec-scout-v2/`):
  all earlier spec tests ran on the Debug projects build and concluded
  "no speedup" — that conclusion was an artifact of the broken build.
  On `/usr/sbin/llama-server` (distro, 10015) with Sage-A1.5 (MTP,
  next_predict_count=1), `-c 32768`, user's sage() flags otherwise:
  baseline 33.2 t/s (steady state) → **spec draft-mtp n-max 3 draft-on-CPU:
  44.1 t/s (+33%)**, acceptance 83–87%; n-max 1: 38.7 t/s, acceptance
  94–95% (higher acceptance but fewer tokens per verify → slower overall).
  Draft on GPU ≈ draft on CPU (43.5 vs 44.1). Spec at `-c 262144` OOMs
  (1846 MiB compute buffer) on the 8 GB card — large-ctx + spec needs
  smaller ctx or draft-KV offload flags.
- **Auto KV offload — refined with controlled experiments:** on the
  distro build (10015), KV cache goes to RAM when it does not fit VRAM
  headroom. Proof: at `-c 262144` (KV 10.6–10.9 GiB) VRAM stays **flat**
  during a 2048-token generation (6866 MB throughout — 2048 tokens of KV
  writes would add ~89 MB if KV were in VRAM). Load-time VRAM need is
  **resident + compute buffers, not KV**: observed 6852 MB at `-cmoe`
  (resident 2550 MB → ~4.3 GB compute buffers at `-b 4096 -fa on
  -c 262144`); Tiel at k=36 (resident 4.37 GiB) OOMs on the 1812 MiB pp
  compute buffer while k=39/40 load fine. Consequence: `--margin-mb`
  must cover compute buffers, which scale with ctx/batch/fa (~4.3 GB at
  262k/4096/fa; ~1.8 GB pp buffer alone at 262k/2048/no-fa). Delivered
  as opt-in `--kv-spill` (v2.2): KV-overflow candidates fit iff
  resident + margin <= cap, marked kv_location="ram-spill" with a ⚠
  report label; live-validated (Tiel k=39 at 262k: 33.6 t/s, VRAM peak
  7364 MB = resident + compute, KV in RAM — results/spill-demo/).
- **Auto defaults (r15):** --cpu-tensors on by default; --spec-grid auto
  (MTP metadata + engine --help probe, fail-soft); bandwidth calibration
  auto when no source is known (tri-state flag, graceful failure).
  --kv-spill deliberately remains opt-in: auto-KV-offload is behavior,
  not a flag, so it cannot be probed via --help — auto-on would guess
  engine capability and spend visits on OOMing loads. Bare command on
  Qwen4 now finds 48/504 fitting candidates (was 0/126 before
  --cpu-tensors existed).
- **Auto VRAM cap (r14) + the nvidia-smi/CUDA discrepancy:** omitting
  --vram-cap now auto-detects nvidia-smi memory.total minus
  --vram-reserve-mb (default 512). Measured on this machine: nvidia-smi
  reports 8192 MB total but CUDA can allocate only 7839 MB (driver-
  reserved ~353 MB, visible in llama-server's CUDA init log) — the
  reserve covers the gap; the header records total/reserve/source so
  the derivation is always auditable. --model and --ctx stay required:
  usage choices, not hardware facts.
- **Auto -ot discovery (v2.3):** the user's hand-written qwen4() command
  uses `-ot per_layer_token_embd=CPU` + a background `cat shard2 >
  /dev/null` page-cache warm. Tensor data confirmed shard 2 is 100%
  that 10.73 GiB table (random-access embedding lookups; the cat pins
  it in RAM so lookups never page-fault to SSD). The picker now detects
  such stems automatically (`--cpu-tensors`) and emits -ot variants with
  exact byte math — on Qwen4 it goes from 0/126 to 9/84 fitting
  candidates. Their engine is a third binary (~/llama.cpp/build,
  1.1.1-dev) — engine headers matter. Their targeted warm (shard 2
  only, since 29.8 GiB model ~ 31.7 GB RAM) vs the picker's warm-all
  remains a possible `--warm-shards` refinement.
- **Spec ceiling: measurement over prediction (v2.2):** a predictive
  spec ceiling would need the draft/verify cost ratios; the naive
  bandwidth-amortization bound (x(1+alpha*d) ~= x3.5 at alpha=0.85,
  d=3) overpredicts the measured +32% speedup by ~2.7x, so any
  predictive model would be guessing. Instead the picker records
  realized draft acceptance (draft_n/draft_n_accepted from server
  timings) on every run record and the report shows the measured
  acceptance label plus realized speedups vs the same-k/ub/kv off
  candidate. Spec candidates keep basis="spec-not-modeled" for the
  ceiling column.
- **Warmup A/B — cold run-1 NOT reproducible** (`results/warmup-ab/`):
  the v2 scout saw run 1 ~20% slow (26.0 → 31.2 → 33.2 t/s), which
  motivated a warmup fix. A controlled A/B on one Sage config (k=32,
  back-to-back loads) with warmup regimes 1×8 tokens / 1×256 / 2×256
  showed **no cold run-1 in any regime** (spreads ≤1.3 t/s; run 1 was
  if anything slightly *faster*). The picker's single full-length
  warmup already produces tight runs (demo: 36.7/36.8/36.7). The
  scout's cold run-1 remains unexplained (possibly ambient load ramping
  during that session). Conclusion: no default change; a `--warmup-runs`
  knob (default 1) was added for sessions where cold runs do appear.
  Live smoke of the knob (Sage, --warmup-runs 2) did capture the cold
  start directly: first request after load 22.2 t/s vs 36.4 t/s steady
  (~40% cold) — absorbed by the default full-length warmup, which is
  why measured runs stay tight.
- **Calibration probe hardening (r16, post user-run review)** — the user's
  262k `--kv-spill` Qwen4 run exposed a chain of probe failures, each
  found live and fixed in turn: (1) the probe lacked the detected `-ot`
  stem flags → KV alloc OOM ("failed to allocate buffer for kv cache");
  (2) with `-ot` added, the probe's KV (5.8 GiB q4_0 @262k) exceeded VRAM
  headroom → probe switched to `-nkvo`; (3) the `-nkvo` probe *loaded*
  but calibrated a bogus **1.8 GB/s (probe 3.2 t/s)** — page-cache thrash
  (model 29.8 GiB mmap + 5.8 GiB KV vs 31.0 GiB RAM) instead of failing.
  Final guard: skip calibration when `model.size_bytes + probe_kv >
  0.85 × RAM` (RAM from /proc/meminfo; unknown → skip, fail safe).
  Live regression of the user's exact failing scenario now prints
  "bandwidth calibration skipped (probe KV 5.8 GiB in RAM would thrash
  (model 29.8 GiB + KV vs RAM 31.0 GiB))", benchmarks the visits, and
  prints the recommended command on the terminal: k=38 with
  `-ot per_layer_token_embd=CPU` — the user's own qwen4() config class
  (measured 29.6 t/s, VRAM peak 7648 MB). Same round: report labels
  feasible-but-unvisited candidates "not benchmarked (--limit N)"
  instead of "no successful runs", and the recommended command is
  printed to stdout (previously only in report.md).
