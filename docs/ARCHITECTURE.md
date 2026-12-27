# MoE flag picker — architecture

Design spec, kept in sync with the implementation (currently through r20;
per-revision contract log in `SPEC.md`, same folder). Companion to
`NOTES.md` (same folder) for the why and the validation log.

## Problem

For an MoE GGUF model on a VRAM-constrained machine (target: laptop, e.g.
8 GB VRAM + 32 GB RAM), which llama.cpp flags give the best *sustained*
speed? The decision space:

| Knob | Flags | Nature |
|---|---|---|
| Expert placement | `-ncmoe N` (first N layers' MoE weights on CPU), `-cmoe` (all), `-ngl`, `-ot '<pattern>=CPU/GPU'` | ordinal / pattern |
| Batch | `-b`, `-ub` | small grid |
| KV | `--cache-type-k`, `--cache-type-v` (q8_0/q4_0) | small grid, **not quality-neutral** |
| KV offload | `-nkvo` / `--no-kv-offload` (KV cache kept on CPU, all-or-nothing); `--kv-spill` models engines that auto-offload KV to RAM when it doesn't fit VRAM (r11) | changes VRAM budget **and** RAM-bandwidth ceiling; fixed one setting per run, recorded |
| Context | `-c` | input, not free knob |
| Loading | `--no-mmap`, `--mlock`, load-mode flags | affects load time, not decode |
| Spec-decode | `--spec-type draft-mtp`, `--spec-draft-cpu-moe`, `--spec-draft-n-cpu-moe` | v2 (delivered r9–r12) — multiplies the space |

## Non-goals

- Not a general hyperparameter optimizer (no Bayesian/ML search; the space
  is small enough for frontier enumeration).
- No quality measurement — speed only. Quality belongs to
  `reasoning-overhead/` and the aios quality review. Exception: KV-quant
  candidates must be *labelled* as quality-affecting in the report.
- Model-specific anything — collection convention (model = argument).

## Positioning among existing pieces

- `ctx256k-sweep.sh` — the seed: fit→bench→report loop, NCMOE exploration
  under VRAM cap. v0 of the picker is essentially this generalized: drop the
  Qwen4 defaults, add Pareto + run metadata + thermal discipline.
- `hwprobe` (`~/projects/hwprobe`) — machine facts: RAM, VRAM, memory kind,
  `bandwidth_gb_s`. **Caveat:** hwprobe's bandwidth is a vendor/spec
  *estimate* (bus width × clock). The ceiling model needs effective
  bandwidth; optionally calibrate with a simple stream/memcpy test before
  trusting ceilings quantitatively.
- `llmp` (`~/projects/llmp`) — input since r24: `llmp usage-summary --json`
  (`--usage-summary`) derives --ctx and --objective
  (ctx percentiles → `--ctx` target, prefill/decode share → objective
  weights, peak parallel conversations → slot count). Not a v0 dependency.
- `engine-comparison/bench.py` — telemetry-parsing prior art (llama-server
  timings, OpenAI usage shapes); reuse its parsing approach, not its code.

## Pipeline

```
ingest → placement model → ceiling prediction → benchmark protocol → analysis/report
 (1)         (2)                (3)                   (4)                 (5)
```

### Stage 1 — Ingest

- GGUF path → metadata. Relevant keys (verified present in llama.cpp src):
  `block_count`, `expert_count`, `expert_feed_forward_length`,
  `expert_shared_feed_forward_length`, `expert_latent_length` (MLA-style
  models), `context_length`, attention head counts, `next_predict_count`
  (MTP). Tooling: `examples/gguf/gguf.cpp` (dump tool, buildable) or a small
  python gguf parser; llama-server's load log also dumps metadata.
- **File identity:** sha256 of the GGUF (cached next to the file, e.g.
  `<name>.gguf.sha256`). **Split models:** hash every shard in order
  (`-0000N-of-M` naming); identity = shard list + per-shard hashes +
  combined hash. GGUFs get re-uploaded/re-quantized under the same
  name; without this, cross-run comparisons are dishonest.
- Engine identity: binary path + git commit of the llama.cpp build.
- Machine: hwprobe output snapshot (RAM/VRAM/bandwidth estimate).
- **Fail loudly on unknown architectures** (no expert_latent_length, shared
  experts, unusual layer mixes) rather than guessing byte math.

### Stage 2 — Placement model (analytic, no execution)

Per-layer byte accounting from metadata × quant size:

- `attn_bytes(L)` — attention + norms + embeddings for one layer
- `expert_bytes(L)` — all expert weights for one layer
  (active portion = top-k experts; resident portion = all of them)

Candidate parameterization (restricted, not blind `-ot` exploration):

- `ncmoe = k` for k ∈ {0, …, L} — the primary axis
- `-ot` variants: experts→CPU with ngl full / ngl partial (equivalent views;
  normalize to one canonical form to avoid duplicate candidates)
- cross product with `ub` grid and KV grid

Budget check per candidate (`-ncmoe k` keeps the **first k** layers'
experts on CPU, so GPU-resident expert bytes *shrink* as k grows —
verified against llama.cpp `common/arg.cpp:2803`):

```
GPU_resident(k) = (L−k)·expert_bytes + attn_all_layers + embd + vocab
                  + shared_expert_bytes   (always GPU, any k — see note)
KV_bytes(ctx, kv_type) = f(heads_kv, head_dim, ATTENTION layers, ctx, quant)
fits(k) ⟺ GPU_resident(k) + KV_vram + compute_buf + margin ≤ VRAM_cap
   KV_vram = KV_bytes, or 0 under -nkvo (KV kept on CPU)
```

**Placement math corrections (r17, probe-verified against the engine's own
`llama_get_memory_breakdown` — see NOTES.md):** KV_bytes counts **trunk
attention layers only** (`attention_layers()`, derived from metadata +
tensor inventory) — hybrid models in the collection have attention on
~1/4 of layers, so block_count overestimated KV ~3.7x. QSA models add an
indexer cache (`indexer_bytes()`, follows -nkvo). `token_embd.weight` is
always CPU-resident in the engine and is excluded from GPU resident.
MTP-layer weights are excluded when spec is off (engine ignores them).
SWA/MLA/per-layer-array metadata fail loudly at ingest; the recurrent
(SSM) state is a fixed per-sequence allocation absorbed by margin_mb.

**Shared experts (v0.1):** `ffn_*_shexp` tensors are *not* covered by the
`-ncmoe`/`-cmoe` CPU override — `LLM_FFN_EXPS_REGEX` matches routed `*_exps`
only (verified: llama.cpp `common/common.h:1330`) — so shared experts stay
GPU-resident for every k and their bytes join the always-resident base.
They are also always *active* (relevant to the v1 ceiling, not the v0
budget). Latent/MLA experts (`expert_latent_length`) still fail loudly.

`-nkvo` (no KV offload) keeps the entire KV cache on CPU: the VRAM budget
drops by the full KV_bytes, but RAM-resident KV is read every token →
counts against the RAM-bandwidth ceiling (stage 3) and system RAM. v0 fixes
one nkvo setting per run (default off) and records it in the run metadata
rather than adding it to the grid. **Correction (pre-v0, verified in
llama.cpp `common/arg.cpp`): `--cache-ram N` is the server *prompt* cache,
not KV spill — the KV-to-CPU lever is `-nkvo`.**

Grid extensions added after v0:

- **Spec variants (r9, v2):** `--spec-grid` crosses the frontier with
  spec-decode variants (`off`, `mtp1cpu`, `mtp3cpu`, `mtp3gpu`); the
  draft's own KV cache is added to the VRAM budget. Draft cache type
  (r19/r20): the engine default is F16 regardless of `--cache-type-k/v`
  (live-verified: sizing at the candidate's type underestimated the
  draft cache ~1.9–3.6x and marked OOM-at-load candidates as fitting);
  engines WITH `-ctkd/-ctvd` get the draft type set explicitly to the
  candidate's KV type (flags emitted, cache sized accordingly); engines
  without them keep the f16 assumption. Default `auto` (r15):
  `["off", "mtp3cpu"]` when the model has MTP AND the engine's `--help`
  advertises spec support (probed, fail-soft). **Measurement caveat
  (r19, measured):** spec speedups are bench-protocol numbers
  (temperature 0) — at realistic sampling (temp 1.0/top_p 0.95/top_k 20)
  draft acceptance on Sage dropped from 88.5% to ~51% and the +43%
  temp-0 speedup evaporated (−3%, within noise). See NOTES.md.
- **KV spill (r11):** `--kv-spill` sets `KV_vram = 0` in the budget for
  engines that auto-offload KV to RAM when it exceeds VRAM headroom
  (verified live on the distro build; NOT probed automatically —
  auto-on would guess engine capability and waste OOM visits, so it
  stays opt-in). Candidates record `kv_location: "ram"`.
- **Auto `-ot` stems (r13, default ON since r15):** `find_cpu_tensor_stems`
  detects large always-resident global tensors (≥ `--cpu-tensor-min-mb`,
  default 512 MB) that no `-ngl`/`-ncmoe` flag moves — e.g. Qwen4's
  10.73 GiB `per_layer_token_embd` — and emits `-ot <stem>=CPU` variants
  with exact byte math (0/126 → 9/84 fitting candidates live on Qwen4).
  `--no-cpu-tensors` disables.

Output: feasible frontier `k ∈ [0..L]` (plus ub/KV cross products that fit).
This prunes most of the grid *before* any model is loaded — the expensive
part of benchmarking is load time, so pruning is where the value is.

### Stage 3 — Ceiling prediction (bandwidth model)

For each feasible candidate, predict the decode ceiling:

- **Experts in RAM:** `ceiling ≈ BW_ram_effective / active_bytes_per_token`
  where active_bytes = top-k experts × expert size + attention bytes touched.
  Decode is RAM-bandwidth-bound; this is a hard wall.
- **Experts in VRAM:** ceiling ≈ min(VRAM-bandwidth bound, compute bound at
  small batch) — usually not binding at batch 1; the wall is elsewhere
  (capacity → more CPU experts → back to case 1).
- Mixed placements interpolate.

**Model (r21, k-sweep-verified):** additive — each decode token reads
BOTH sides' active bytes, so the times add: t = ram/BW_ram +
vram/BW_vram, ceiling = 1/t. The previous min(BW/bytes) model ignored
the non-binding side and measured too optimistic at low ncmoe (external
review point 5; k-sweep on Sage @32k, k in {30,34,38,41}, two pass
orders: min RMS rel err 5.4% vs additive 1.6%; implied_BW = ram × tps
rises 18.1 -> 21.3 GB/s from k=30 to -cmoe in both orders, so it is a
config effect, not page-cache warming). BW_vram is an EFFECTIVE
bandwidth (absorbs GPU-side compute; fitted ~140 GB/s vs ~300 peak) —
pass `--bw-vram` explicitly for accurate low-ncmoe ceilings. The
calibration probe's implied BW_ram is corrected to true BW_ram via
1/BW_ram = 1/implied − (vram/ram)/BW_vram (live: implied 21.7 ->
corrected 29.6 GB/s, within 4% of the k-sweep fit 28.5).

**Calibration (r23, three-probe verified):** probe A (-cmoe, RAM-side
dominant) plus up to two extra probes (low + middle fitting k,
VRAM-side dominant), each the MEDIAN of 3 measured runs, solve BOTH
bandwidths from measurements by least squares over t = ram/BW_ram +
vram/BW_vram — no guessed defaults — and the leftover residual
VERIFIES the solve (fit_error_pct; live: Sage BW_ram 30.6 / BW_vram
129 GB/s, fit error 1.11%, matching the independent k-sweep fit;
the median rejected a cold first run of 14.9 vs 34.5 t/s). A 2-probe
exact solve fits noise exactly, so it is recorded as unverified and
not trusted; fit error >5% or implausible ranges fall back to the
single-probe r21 path. An explicit --bw-vram keeps the single-probe
additive correction. When BW_vram would come only from the hwprobe
PEAK estimate, or BW_ram is uncorrected implied / an unverified solve,
ceilings are SKIPPED with an explicit reason rather than guessed. Validation scope: short
sequences (<=32k) on 35B-class hybrid MoE — k-sweep-verified on Sage
AND Qwen4 (additive RMS 1.6% / 1.25% vs min 5.4% / 2.4%); fitted
constants differ per model (BW_ram 28.5 vs 17.5, BW_vram 140 vs 380),
which is why measurement beats defaults.

**Known limit (r19, measured, unchanged by r21):** the ceiling is a
short-sequence memory-bandwidth bound. At long sequence lengths decode
slows beyond the model's prediction — measured on Sage k=38 @262k:
33.85 t/s short prompt vs 28.25 t/s at 60k context (ratio 0.834). The
dominant missing term is attention **compute** over the cache, which
scales with seq_len (fitting the drop with memory terms alone implies
an implausible BW_vram ≈ 74 GB/s). Treat ceilings at long ctx as
optimistic.

**Calibration** (`--calibrate-bandwidth`, v1): prefer a *weight-streaming*
calibration — time a full pass over the model's weights (e.g. a
CPU-resident load or one-token decode) and derive effective bandwidth from
bytes moved / time — over a synthetic stream/memcpy test. mmap page-fault
access patterns and hybrid P/E-core scheduling make synthetic bandwidth
unrepresentative of real expert-weight reads. The implemented probe is an
experts-on-CPU one-token decode (`-ngl 99 -cmoe`); an all-CPU probe
(`-ngl 0`) was tried and rejected — CPU compute bottlenecks it (7.4 vs
18 GB/s curve-implied).

Probe hardening (r15–r16, from live failures): the probe runs
**automatically** when benchmarking with no known bandwidth source
(tri-state flag: auto / force / off; explicit `--bw-ram` wins over auto);
it carries the detected `-ot` stem flags (without them it OOMed on KV
alloc for models needing the override); it switches to `-nkvo` when its
KV cache would exceed VRAM headroom; and it is **skipped with an
explicit message** when model + probe KV would exceed 85% of system RAM
— a thrashing probe reports bogus bandwidth instead of failing (live:
Qwen4 29.8 GiB + 5.8 GiB KV vs 31 GiB RAM calibrated a bogus 1.8 GB/s).
A failed or skipped probe degrades gracefully: the run continues without
ceiling data, and the header records `bw_ram_source`.

Uses:

1. **Prune** (v1, **opt-in** via `--prune-by-ceiling`, default off):
   candidates whose ceiling can't beat the best *measured* value by a
   margin never get benched. Opt-in until calibration establishes the
   model's error bars — an optimistic ceiling must never silently prune
   the actual winner.
2. **Explain**: every measured number gets a "vs ceiling: 92% — bandwidth-
   bound" annotation.
3. **The verdict that matters**: when the best config sits near its ceiling,
   the tool says *"stop tuning — this is the wall; the only lever left is a
   smaller quant or more VRAM."* A pure bench loop can never say this.

### Stage 4 — Benchmark protocol (the hard part)

Run-level, before the plan:

- **Pre-flight VRAM check** (r18, default on, `--no-preflight` to skip;
  per spec variant since r19, largest-ub + post-warmup since r20): the
  analytic budget folds compute buffers into `--margin-mb`, but they are
  large (1.7–3.5 GB measured at b=2048–4096) and grow with ctx/batch/ub
  — a flat margin marks configs as fitting that OOM at load (live repro:
  Sage k=29 @32k loaded at 7784 MB vs a 7680 MB cap). The picker loads
  the largest-ub, highest-need fitting candidate of each spec variant
  (max 2 per variant, 4 total; largest ub first because compute buffers
  grow with ub — r20 review fix), runs one warmup completion whose
  prompt fills the largest batch (prefill file text when given, else
  the bench prompt extended to >= max(ub) TOKENS via the server's
  /tokenize endpoint — r23 review fix; the r22 char-count guess could
  fall short of max(ub), and a short prompt never triggers CUDA's
  large-batch working memory),
  measures the VRAM peak over 3 samples (VRAM grows during inference,
  not just at load — r20 review fix), demotes candidates that OOM at
  load, and
  adjusts the remaining fit decisions by the measured overhead. The
  draft context's own compute buffer (~1846 MiB at 262k) is why the
  measurement is per variant. When all probes fail, un-probed candidates
  keep analytic fits with an explicit warning (raise `--margin-mb`); the
  bench records any OOM honestly per candidate. Fit-only runs are
  analytic only and optimistic at long ctx.

- **Sampling protocol** (r20/r22, review points 6 + round-3 item 3):
  one protocol for all candidates in a run — `--temperature` (default
  1.0), `--top-p` (0.95), `--top-k` (20), `--seed` (default 42, fixed
  so sampled runs are deterministic — measured: t/s spread 1.43 with
  seed vs 4.32 without, acceptance identical vs varying 0.449-0.534),
  all recorded in `bench.sampling`. `--prompt-file` replaces the bench
  prompt (recorded in `bench.prompt_file`) so benchmarks can match
  actual usage — draft acceptance is content-dependent (measured:
  0.505 prose vs 0.595 code). The default changed from temperature 0
  (r20) because draft acceptance is sampling-dependent: measured on
  Sage, the mtp3cpu speedup was +43% at temp 0 (88.5% acceptance) but
  -3% at temp 1.0/top_p 0.95/top_k 20 (~51% acceptance).
  `--temperature 0` restores the legacy protocol; runs before r20 used
  it.

Per candidate:

- **Candidate ordering** — interleaved or randomized (A-B-A-B), never
  all-A-then-all-B: thermal drift over a long session otherwise confounds
  every comparison. Non-optional since v0; retrofitting it later would
  invalidate comparability with earlier runs.
- **Session page-cache warm** (v0.2, from live k-sweep data): read every
  shard once before the plan (`--no-warm` to skip; duration recorded as
  `bench.page_cache_warm_s`). Without it the first visits of a session run
  cold — each visit's short warmup touches only a fraction of the experts,
  and the sweep showed first visits ~15% slower than warm repeats of the
  same candidate, which can wrongly dominate them out of the Pareto front.
- **Warm-up run discarded** (page cache, JIT/compile, clock ramp).
  `--warmup-runs` (r10, default 1) controls the count. A controlled A/B
  (regimes 1×8 / 1×256 / 2×256 tokens) **disproved** the hypothesized
  cold run-1 — spreads ≤1.3 t/s in all regimes — so the default stays 1;
  the knob exists for sessions where cold runs do appear.
- **N measured runs, take median** (default N=3–5).
- **Thermal discipline** — laptop-specific, non-optional:
  - cooldown gap between runs (configurable, default ~20 s) or
  - sample clocks/power during runs (`nvidia-smi dmon`/`nvidia-smi -q -d
    CLOCK,PERFORMANCE`) and record `throttle: bool`, `clock_avg_mhz`;
  - report *sustained* figures, flag burst-only wins.
  Without this, the "winner" is whichever config throttles least.
- Fixed prompt set: decode = short prompt × long generation; prefill = large
  text (the `engine-comparison/prefill.txt` pattern, ~15k tokens).
- **Generation length** — tested live (experiment A, one server load,
  64→1024 tokens): **no measurable effect** on sustained decode t/s.
  `--n-predict` exists and is recorded (`bench.n_predict`) for
  comparability, not because it changes the number. Loading strategy and
  `-fa`/`-b` are passed through `--extra-flags` and recorded
  (`bench.extra_flags`). **Engine binary matters enormously**: a Debug
  build with SIMD disabled measured 4× slower than the release build on
  identical flags — always benchmark the binary you actually run, and
  check `engine.version` in the run header.
- Telemetry from llama-server (`timings.*` in response / `/props`), parsed
  like `engine-comparison/bench.py` does. **Caveat (v1):** server t/s
  includes HTTP/scheduling overhead, so "measured vs ceiling" conflates
  protocol overhead with model efficiency — cross-check against
  `llama-bench` pure decode during v1 calibration before trusting the ratio
  (done: within ~6%). **Spec telemetry (r12):** measure records carry
  `draft_n` / `draft_n_accepted` / `accept_rate` for spec candidates;
  the report labels them ⚡ with acceptance and shows realized speedups
  vs the same-config off candidate (a predictive spec ceiling would
  require guessing cost ratios — measurement over prediction).
- **Load time measured separately** from decode (page-cache state makes load
  cost bimodal; cold-start fans care about it, sustained-decode fans don't —
  report both, don't mix).
- Kill/relaunch server per candidate (state hygiene); fixed port; log server
  stderr per candidate (OOMs and placement warnings land there).

### Stage 5 — Analysis & report

- **Pareto front** over: decode t/s × peak VRAM × TTFT (× load time).
  Report the front, not a single winner; let the user pick by stated
  objective (`--objective decode|balanced|prefill|load`).
- **Bandwidth-bound verdict** per Pareto point (measured vs predicted
  ceiling, stage 3).
- **KV-quant honesty:** every q4_0-KV candidate carries a quality caveat in
  the report.
- **Run metadata header** in every output (see data model) → future
  `diff runA runB` across builds/models/flags becomes possible (the
  collection-wide gap: no run metadata today).
- Output: `report.md` (human) + `results.jsonl` (machine) + the recommended
  llama-server command line, pasteable — written to the report **and
  printed to the terminal** (r16). Exclusion reasons distinguish
  dominated / no successful runs / pruned infeasible / missing metrics /
  no prefill probe / **not benchmarked (`--limit N`)** (r16: feasible but
  unvisited candidates are labelled as such, not as failures). Under the
  prefill objective, prefill t/s is sourced from the long-prompt probe
  records when present (labelled), else the run-record median.

## CLI (current — see README for the full list)

```
moe-pick --model FILE.gguf --ctx 32764 \
         [--engine-bin DIR|BIN] [--vram-cap MB] [--vram-reserve-mb 512] \
         [--ub "1024 2048 4096"] [--kv "q8_0 q4_0"] [--margin-mb 512] \
         [--runs 3] [--rounds 2] [--cooldown 20] [--warmup-runs 1] \
         [--n-predict 256] [--extra-flags "..."] [--limit N] [--fit-only] \
         [--nkvo] [--kv-spill] [--no-warm] \
         [--cpu-tensors|--no-cpu-tensors] [--cpu-tensor-min-mb 512] \
         [--spec-grid auto|"off mtp1cpu mtp3cpu mtp3gpu"] \
         [--objective decode|balanced|prefill|load] [--prefill-file TXT] \
         [--bw-ram GB/s] [--bw-vram GB/s] [--ceiling-seq-len 128] \
         [--calibrate-bandwidth|--no-calibrate-bandwidth] \
         [--prune-by-ceiling] [--prune-margin 0.15] [--out-dir DIR]
```

Defaults (r14–r15): `--vram-cap` auto-detects (nvidia-smi total minus
reserve, recorded as `vram_cap_source`; `--model` and `--ctx` stay
required — usage choices, not hardware facts); `--cpu-tensors` ON;
`--spec-grid auto` (engine-probed); calibration auto when no bandwidth
source is known. `--kv-spill` deliberately stays opt-in (engine
auto-KV-offload cannot be probed via `--help`).

## Data model (results.jsonl sketch)

```jsonc
{"kind":"run","ts":"...","model":{"path":"...","sha256":"...","shards":[...],"name":"..."},
 "engine":{"bin":"...","commit":"..."},"machine":{"hwprobe_snapshot":{...}},
 "objective":"decode","ctx":32764,"vram_cap_mb":7750,"nkvo":false}
{"kind":"candidate","ncmoe":24,"ot":null,"ngl":99,"ub":2048,"kv":"q8_0","ctx":32764,
 "fits":true,"resident_mb":7100,"ceiling_tps":31.2,"ceiling_basis":"ram-bandwidth"}
{"kind":"measure","candidate_id":1,"order":3,"phase":"load|warmup|run|prefill","run":2,
 "ttft_ms":840,"decode_tps":28.9,"prefill_tps":410,"load_s":41.2,
 "vram_peak_mb":7412,"clock_avg_mhz":1305,"throttle":false,
 "draft_n":3,"draft_n_accepted":2}  // spec candidates only (r12)
```

Since the sketch was written, the run header also records every
auto-resolution source (`vram_cap_source`, `spec_grid_source`,
`bw_ram_source`, …) plus `margin_mb`, `limit`, `rounds`, `order`,
`bench{n_predict, extra_flags, warmup_runs, page_cache_warm_s}` — the
never-guess rule: every default the tool chose on your behalf is
recorded. Candidate records gain `kv_location`, spec variant and `-ot`
stems; spec candidates carry no `ceiling_tps` (unknown acceptance).

## Risks / open questions

1. **Thermal noise** — biggest measurement threat; protocol above is the
   mitigation (medians, cooldown, clock sampling, interleaved ordering),
   but on a 3070 Ti laptop in a thin chassis even medians can drift over a
   long session. Interleaved candidate ordering is in the v0 protocol for
   exactly this reason.
2. **Flag churn** — -cmoe/-ncmoe/-cmoed/-ncmoed are recent additions; the
   tool will rot against llama.cpp releases. Keep the probe layer thin,
   results as data, version-pin knowledge in the run record.
3. **Shared/latent experts** — shared experts handled since v0.1 (stay
   GPU-resident under -ncmoe; bytes in the always-resident base, verified
   against `LLM_FFN_EXPS_REGEX`). Latent/MLA experts
   (`expert_latent_length`) still change the byte math fundamentally —
   fail loudly (stage 1).
4. **mmap/mlock effects** — placement interacts with loading strategy; v0
   fixes one loading strategy (default), notes it in the run record.
   Post-live-bench update: loading strategy is exposed via `--extra-flags`
   and recorded (`bench.extra_flags`); on the target machine the user
   reports `--no-mmap` ≈ neutral for decode (load/prefill differences
   only), so it is a passthrough knob rather than a benched dimension —
   revisit if measurements say otherwise.
5. **Objective ambiguity** — v0 default (decode-dominant) is a guess; v3
   replaces it with llmp-derived weights from real usage.
6. **Multi-GPU / unified memory** — out of scope for v0; the byte math
   assumes one CUDA device + system RAM. hwprobe detects unified memory;
   fail loudly there too rather than model it wrong.

## Phasing

- **v0** — generalize ctx256k-sweep: ncmoe × ub × KV frontier enumeration,
  Pareto report, run metadata (multi-shard sha256/commit/machine), thermal
  protocol **with interleaved candidate ordering**. No ceiling model yet.
- **v0.1** — shared-expert support: `ffn_*_shexp` bytes always GPU-resident
  under -ncmoe/-cmoe (override regex covers routed experts only), added to
  the resident base; unblocks the collection's qwen35moe/qwen4exp models.
- **v1** — bandwidth ceiling model + weight-streaming calibration test +
  bandwidth-bound verdicts + **opt-in** candidate pruning by ceiling
  (`--prune-by-ceiling`) + llama-bench cross-check of server telemetry.
  **Delivered (r7–r8):** ceiling prediction + `vs ceiling` column +
  verdict section + `--bw-ram`/`--bw-vram`/`--ceiling-seq-len`;
  `--calibrate-bandwidth` active probe (experts-on-CPU regime; live
  20.1 GB/s vs 17.7–19.0 curve-implied); `--prune-by-ceiling` with
  `phase="pruned"` records and report footnote. Validated against the
  live k-curve (implied BW_eff 17.7–19.0 GB/s, ±4%) and cross-checked
  against llama-bench tg (server telemetry within ~6%, see NOTES.md
  validation log). **v1 complete.**
- **v2** — spec-decode interaction (draft placement: -cmoed/-ncmoed, MTP
  `next_predict_count` aware). **Scout done (see NOTES.md validation
  log):** on the release binary MTP spec decode gives +33% decode t/s
  (33 → 44.1, n-max 3, draft on CPU, 83–87% acceptance) — the earlier
  "no speedup" conclusion was a Debug-build artifact. **Part 1 delivered
  (r9):** `--spec-grid` adds spec variants to the candidate grid with
  draft-KV-aware feasibility; live-validated through the picker itself
  (off 36.7 → mtp3cpu 48.3 t/s, +32%, results/spec-grid-demo/). Spec
  candidates get no ceiling annotation (acceptance rate unknown).
  **Parts 2–3 delivered (r10–r16), v2 complete:** `--warmup-runs` knob
  (r10; cold-run-1 A/B disproved, default 1); `--kv-spill` (r11; live:
  Tiel k=39 @262k = 33.6 t/s with 10.6 GiB KV in RAM); spec telemetry —
  draft/acceptance fields, ⚡ labels, measured-speedup footnote (r12);
  auto `-ot <stem>=CPU` variants (r13; Qwen4 0/126 → 9/84 fit); auto
  `--vram-cap` (r14); auto defaults — cpu-tensors ON, spec-grid auto
  with engine probe, calibration tri-state (r15); probe hardening +
  "not benchmarked" label + terminal command print (r16, see stages
  3/5 above).
- **v3** — llmp-driven objective: consumes `llmp usage-summary --json`
  (ctx percentiles → ctx target; prefill/decode share → objective
  weights; peak concurrent requests → slot count). No shared record
  format — envelope conventions only (see NOTES.md, Interface section).
  **Part 1 delivered (r24):** `--usage-summary` derives `--ctx`
  (ctx_need_tokens percentile) and `--objective` (prefill_share bands)
  when not explicit; recorded in the header; fallback intact.
  **Part 2 delivered (r25):** `--np` from `peak_concurrent_requests`;
  engine `-c`/`-np` semantics verified against the source and live
  (per-slot = pad256(floor(pad256(ctx)/np)), KV scales np ×
  bytes(slot_ctx), draft context inherits); derived ctx = per-slot
  need × np; truncation warning for explicit ctx + np. v3 complete.
  **r26 refinements (review):** `--np-from requests|conversations`
  (queueing vs cache-eviction avoidance; conversations is llmp's
  estimate, recorded) and a training-context warning when per-slot ctx
  exceeds the model's context_length (the engine caps slot context
  there).
