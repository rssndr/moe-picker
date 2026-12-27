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
is the *active probing* side of the bench collection. Hand-offs:

1. **Objective inputs (v3) — a derived artifact, not report parsing.**
   `llmp usage-summary --json` → versioned
   `{model, ctx_percentiles {p50,p90,p99,max}, prefill_share,
   decode_share, peak_parallel_conversations}`. The picker consumes three
   numbers: ctx target, objective weights, slot count. llmp says *what to
   optimize for*; the picker optimizes.
   **Part 1 delivered (r24):** `--usage-summary FILE` derives `--ctx`
   (ctx_need_tokens percentile, default p90) and `--objective`
   (prefill_share bands) when not given explicitly; see the v3 log below.
   **Part 2 delivered (r25):** `--np` from `peak_concurrent_requests`;
   see the v3 part 2 log below.
2. **Shared conventions, not a shared format.** Full recordings contain
   user content; bench results do not — different privacy profiles, so
   no unified record format. Adopt the envelope conventions from llmp's
   `format.md` (versioned JSONL, `{value, source}` measured values,
   null-means-not-measured, canonical hashing); optionally a common
   `kind` discriminator if one history file is ever wanted.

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

## External review round (r17–r19) — validation log

An external review of the public repo produced 9 points; all were
investigated with live experiments on the real models. Points 1, 2, 7, 8
were confirmed and fixed in r18; points 3, 4 confirmed and fixed in r17;
point 9 (README style) fixed in r19 docs. Points 5 and 6 were tested with
dedicated live experiments (below) — point 6 confirmed, point 5 refuted
in its proposed form. One NEW bug was found during point-6 testing and
fixed in r19 (draft KV always f16).

### r17 — probe-verified placement math (points 3+4)

Method: a C++ probe (`/tmp/memprobe/probe`, source `probe.cpp`) linked
against the user's engine build, calling `llama_get_memory_breakdown`
(src/llama-ext.h) — the engine's OWN buffer accounting, all-CPU load, per
buffer (model/context/compute). Ground truth, not nvidia-smi slopes
(ctx-linear compute buffers pollute those).

- Main-context KV = **trunk attention layers only** (engine filter
  `il < n_layer() && !is_recr(il)`). Qwen4/Sage/Tiel are all hybrids with
  attention on ~1/4 of layers: **10 trunk KV layers each**, not
  block_count 40-41 (~3.7x overestimate before). Derived in
  `attention_layers()` from metadata (`attention.recurrent_layers` /
  `full_attention_interval`) with tensor-inventory cross-check — only
  separate `attn_k.weight`/`attn_v.weight` count; fused `attn_qkv.weight`
  on qwen35moe recurrent layers is the gated-delta-net projection.
- Measured context slopes (all-CPU probe): Sage **5760 B/token** at q4_0
  (10 layers × 576 B) + fixed recurrent state 68,648,960 B (65.5 MiB);
  Qwen4 **7200 B/token** = 5760 KV + 1440 indexer (QSA indexer cache:
  2 matrices × `attention.indexer.key_length` 128 per trunk attention
  layer, at KV type, follows -nkvo); Qwen4 q8_0 slope 13600 = 10880 +
  2720. Formula matches exactly.
- `token_embd.weight` is ALWAYS CPU-resident in the engine
  (llama-model.cpp:1943) — excluded from GPU resident and from -ot stems.
  Qwen4 k=38 resident: modeled 2847.5 MiB vs probe 2848.0 MiB.
- GPU context @262k q4_0 (Qwen4): probe 1,959,004,672 B vs formula
  1,959,002,112 B (0.0001% off). Under -nkvo GPU context = 0.
- MTP-layer weights are ignored by the engine when spec is off ("model
  has unused tensor blk.40.*") — excluded from resident for off variants.
- Live consequence: the user's actual `qwen4()` config (k=38, -ot,
  q4_0 @262k) loads at **7600 MB** VRAM; the old math predicted 9656 MB
  (impossible on an 8 GB card) — proving the old KV math wrong. The new
  math marks it fitting.
- Fail-loudly additions: SWA (`attention.sliding_window`), MLA
  (`attention.kv_lora_rank`/`q_lora_rank`), per-layer array attention
  metadata → ModelError at ingest; `attn_kv_a_mqa` no longer
  false-matches the head_dim cross-check; `value_length` sizes V rows
  separately.

### r18 — quick fixes (points 1, 2, 7, 8) + pre-flight VRAM check

- Point 2's margin half reproduced live first: Sage k=29 @32k loaded at
  **7784 MB against a 7680 MB cap** and OOMed on the 2nd request — the
  ctx-linear compute buffer (measured 1.7–3.5 GB at b=2048–4096) is not
  covered by a flat 512 MB margin. Fix: pre-flight VRAM check (default
  on, `--no-preflight` to skip) — loads the highest-need fitting
  candidates, demotes OOM-at-load ones, adjusts remaining fits by the
  measured overhead. Live: "pre-flight measured 908 MB VRAM overhead >
  margin 512 MB — adjusting fit decisions", 26→24 fitting, visits ran
  clean.
- Point 1 (port race), 7 (VRAM-used warning), 8 (-ngl = L+1) confirmed
  by code reading; fixed with tests.

### r19 — NEW bug found during point-6 testing: draft KV is always f16

The picker marked mtp3cpu k=38 @262k q8_0 as fitting; the engine OOMed
loading it. The failed alloc was **exactly 512 MiB** =
1 draft layer × 2(K+V) × 2(hkv) × 256(hd) × **2 B (f16)** × 262144 ctx —
not the 285 MiB q8_0 would give. Source-verified root cause:
`common_params_speculative_draft.cache_type_k/v` default to
GGML_TYPE_F16 (common.h:365,617), no CLI flag overrides them, and
`common_base_params_to_speculative` copies them into the draft context
params (common/speculative.cpp:3189-3190, called from
server-context.cpp:1375). The picker sized the draft cache at the
candidate's KV type (underestimate ~1.9x at q8_0, ~3.6x at q4_0). Fixed
in placement + per-variant pre-flight (the draft context also adds its
own compute buffer, ~1846 MiB measured at 262k on Sage, which an
off-variant overhead would not cover). Live verification run at 262k
q8_0: per-variant probes demoted mtp3cpu k=35/36 and off k=34/35 (all
OOM at load — at 262k even off candidates need >margin compute
buffers); visits on k≥36 ran clean, front [75] (k=37 off). Existing
spec tests all used `kv_grid=["f16"]`, which is why the bug was
invisible to the suite; a regression test with quantized KV grids was
added.

### Point 5 experiment — ceiling min vs additive (review's proposed fix refuted)

Sage k=38 @262k q8_0, b=2048 ub=2048 fa on, engine 1.1.1-dev:
- Short prompt (29 tokens): 34.13 / 33.72 / 33.85 t/s (median 33.85).
- Long prompt (60,491 tokens, cache_prompt reuse): 28.28 / 28.22 t/s
  (first uncached 26.75). **Ratio 0.834 — a 16.5% drop.**
- Active bytes (picker's own model): seq_len=128 → ram 550 / vram 1147
  MiB; seq_len=100k → ram 550 / vram 2183 MiB.
- Min model (BW_ram 18, BW_vram 300): ceiling = min(32.7, 261) = 32.7
  t/s in BOTH regimes (RAM-bound) → predicts ratio 1.0. **Misses the
  drop entirely.**
- Additive memory model (t = ram/BW_ram + vram/BW_vram): predicts
  29.1 → 27.4 t/s (ratio 0.94) — right direction, wrong magnitude.
  Fitting the measured ratio with memory-only terms implies
  BW_vram ≈ 74 GB/s — implausible for this GPU. **The dominant missing
  term at long sequence length is attention COMPUTE** (QK/AV over the
  cache, scales with seq_len), not memory bandwidth.
- Verdict: keep the min model — it is accurate in its validated regime
  (short-seq, RAM-dominant: measured 33.85 vs ceiling 32.7 = 103%).
  The review's additive-memory fix would make ceilings ~12% pessimistic
  there and still miss the long-seq drop. Documented as a known limit
  (README + code docs): the ceiling is a short-sequence
  memory-bandwidth bound; at long ctx it is optimistic. The low-k
  VRAM-dominant regime (where min vs additive diverge most) is
  unreachable on 8 GB VRAM with 35B-class models — untestable here.
- Bonus measurement: 60,491-token prefill at **829.6 t/s** (matches the
  user's ~1000 t/s prefill logs).

### Point 6 experiment — MTP speedup does not carry over to sampled generation (CONFIRMED)

Sage k=32 @32k q8_0, off vs mtp3cpu, n_predict 256:
- Temp 0 (bench protocol, short prompt): off 35.58/38.64 t/s; mtp3cpu
  52.71/53.52 t/s with draft acceptance 185/209 = **88.5%** → **+43%**.
- Realistic sampling (temp 1.0, top_p 0.95, top_k 20, min_p 0.0,
  repeat_penalty 1.0, 53-token technical prompt): off
  40.70/40.04/40.85 t/s; mtp3cpu 38.21/43.42/39.62 t/s with acceptance
  152/303, 163/273, 154/300 ≈ **51%** → speedup **evaporates** (−3%,
  within noise).
- Verdict: the review's caveat is confirmed strongly. Greedy temp-0
  decoding produces predictable text the draft accepts ~88% of the
  time; at temp 1.0 acceptance roughly halves and the realized speedup
  vanishes on this model/config. The bench protocol stays temp 0 (for
  comparability) but the limitation is now documented in README scope /
  limits. Changing the bench sampling protocol (e.g. a
  `--temperature` flag) is an open decision — it would break
  comparability with all historical runs.

## External review round 2 (r20–r21) — validation log

The reviewer pushed back on four points; all claims were verified
against code and engine source before changing anything.

### r20 fixes (review points 6, 3, 4, 7)

- **Point 6 (sampling)**: confirmed and fixed in code — bench sampling
  is now `--temperature` (default 1.0) / `--top-p` (0.95) / `--top-k`
  (20), applied to ALL candidates in a run (one protocol keeps
  off-vs-spec comparisons valid), recorded in `bench.sampling`.
- **Point 3a (pre-flight ub)**: confirmed — the need-only sort probed
  the smallest ub on ties. Now probes the largest-ub candidate per
  variant (sort key `(-ub, -need)`); the largest-ub overhead applied
  to all is conservative in the safe direction.
- **Point 3b (pre-flight timing)**: confirmed — VRAM was read 1 s
  after /health. Now measured after one warmup completion, peak of 3
  samples (CUDA working memory grows during inference).
- **Point 4a (draft KV flags)**: confirmed live — the user's 1.1.1-dev
  engine DOES support `-ctkd/-ctvd` (common/arg.cpp:4173-4182 maps them
  to `params.speculative.draft.cache_type_k/v`). The tool now detects
  them (`_engine_supports_draft_cache_type`) and sets the draft KV
  type explicitly per candidate (sized at the candidate's KV type);
  engines without the flags keep the r19 f16 assumption. Live smoke:
  spec candidates emit `-ctkd q8_0 -ctvd q8_0`.
- **Point 7 (free-based cap)**: implemented — auto cap = nvidia-smi
  `memory.free` − reserve (live: 7309 MB from free 7821, vs the old
  7680 from total 8192; free also excludes ~350 MB driver-reserved).
- Smaller: `attention_layers` documents the qwen35moe-specific
  interval rule + cross-check safety; stale "-ngl 99" strings fixed.

### Point 5 re-test — the k-sweep (reviewer's requested experiment)

Sage @32k q8_0, short prompt, temp 0, b=2048 ub=2048 fa on, k in
{30, 34, 38, 41(-cmoe)}, 5 runs each, TWO passes in opposite orders
to separate config effects from page-cache warming:

| k | pass 1 (asc) t/s | pass 2 (desc) t/s | ram MiB | vram MiB | implied_BW p1/p2 |
|---|---|---|---|---|---|
| 30 | 40.09 | 39.85 | 432 | 1265 | 18.15 / 18.04 |
| 34 | 37.22 | 35.82 | 488 | 1209 | 19.04 / 18.32 |
| 38 | 33.82 | 35.08 | 550 | 1147 | 19.51 / 20.24 |
| 41 | 33.63 | 34.29 | 597 | 1100 | 21.05 / 21.46 |

- implied_BW = ram × tps rises ~16% from k=30 to -cmoe **in both pass
  orders** — k=30 measured 18.15 running first (cold cache) and 18.04
  running last (fully warm). Order/page-cache effect ≈ 0.6%; the
  k-dependence is a real config effect. The reviewer's claim is
  confirmed: min() is too optimistic at low ncmoe.
- Least-squares fit (2 free params each) on the 8 points: **min model
  RMS rel err 5.4%** (best at BW_ram=20, BW_vram=50 — grid edge,
  residuals alternating ±6%) vs **additive 1.6%** (BW_ram=28.5,
  BW_vram=140, residuals within ±2.5%). Additive + fixed overhead:
  1.5% (not worth the extra parameter).
- The fit also confirms the calibration half of the review: true
  BW_ram ≈ 28.5 GB/s vs probe-implied ≈ 20.7 — the probe divides RAM
  bytes by total token time, which includes the VRAM-side term.

### r21 — additive ceiling + calibration correction, live-validated

- `ceiling_tps` is now additive: t = ram/BW_ram + vram/BW_vram.
- `calibrate_bw_ram` corrects implied → true BW_ram via
  1/BW_ram = 1/implied − (vram/ram)/BW_vram (guard keeps implied when
  inapplicable; both values recorded in the header).
- Live run (Sage @32k, --bw-vram 150, auto-calibration, temp 0,
  k=31..36 visited): "calibrated BW_ram = 29.6 GB/s (probe 34.66 t/s,
  implied 21.69 GB/s, additive)" — the correction lands within 4% of
  the k-sweep fit (28.5). Report vs-ceiling annotations: **95–97%
  across the whole k range** (the min model produced alternating
  ±6% errors); k=34 measured 36.99 t/s live vs 36.52 in the k-sweep.
- `--prune-by-ceiling` stays default OFF pending wider validation
  (the reviewer's caution); the additive model makes pruning safer
  but one machine's k-sweep is not enough to turn it on.
- Known remaining gap (unchanged): at long sequence lengths attention
  COMPUTE adds an unmodeled term (the r19 short-vs-long-prompt
  experiment: −16.5% at 60k context) — the additive memory model does
  not capture it; ceilings at long ctx remain optimistic.
- Future refinement (not implemented): two-probe calibration (the
  reviewer's original suggestion) would measure BW_vram directly
  instead of relying on the --bw-vram setting; ill-conditioned when
  the fitting k-range is narrow (long ctx), so it needs care.

## External review round 3 (r22) — validation log

Four open items from the round-2 review; item 1 (default-flags ceiling
miscalibration) fixed first as requested.

### Item 1 — two-probe calibration + ceiling skip rule

The reviewer's preferred option implemented: probe A (-cmoe, RAM-side
dominant) + probe B (lowest fitting k values, tried in order until one
loads, VRAM-side dominant) solve BOTH bandwidths from the 2x2 system
t = ram/BW_ram + vram/BW_vram, with conditioning/positivity/range
guards and single-probe fallback. Live on Sage @32k with DEFAULT flags
(no --bw-ram/--bw-vram): solved BW_ram = 28.2 GB/s, measured
BW_vram = 165 GB/s — both within ~10% of the independent 4-point
k-sweep fit (28.5 / ~140-150); vs-ceiling annotations 93-96% across
k=31-34. Skip rule: when BW_vram would come only from the hwprobe PEAK
estimate, or BW_ram is the probe's uncorrected implied value, ceilings
are skipped with an explicit reason (stderr + header) instead of
showing misleading numbers. The reviewer's observation that "effective
BW_vram isn't really a bandwidth" (it absorbs GPU compute time and
varies per model/ctx) is answered by design: the two-probe measures it
per run for the actual model and context — the Qwen4 sweep below shows
the fitted constants differ substantially between models (BW_ram 17.5
vs Sage 28.5; BW_vram 380 vs 140), which is exactly why per-run
measurement beats any hardcoded default.

### Item 2 — pre-flight warmup fills the batch

The warmup completion now uses the prefill file's text when given,
otherwise the bench prompt repeated to >= max(ub) tokens, so CUDA's
large-batch working memory is allocated before the VRAM peak is
measured (a ~30-token prompt never fills ub=4096; a later long-prefill
probe could OOM after a passed pre-flight). Prefill file read moved
before the pre-flight block.

### Item 3 — fixed seed + prompt file, with measurements

--seed (default 42) in every payload, recorded in bench.sampling;
--prompt-file replaces the bench prompt (recorded, threaded through
run_candidate / calibration probes / pre-flight warmup). Measured on
Sage mtp3cpu @32k, temp 1.0/top_p 0.95/top_k 20, n_predict 256,
5 runs each:
- prose prompt, seed 42: t/s spread 1.43, acceptance identical 0.505
  across all runs (deterministic; spread is thermal-only, same as
  temp 0's ~1.3 t/s — default --runs 3 stays)
- prose prompt, seed -1 (random): spread 4.32, acceptance varying
  0.449-0.534 (3x noisier — the reviewer's concern confirmed)
- code prompt, seed 42: acceptance 0.595 vs prose 0.505 — content
  dependence confirmed; users should benchmark with --prompt-file
  matching their actual usage
- off k=32 reference, seed 42: spread 1.84

### Item 4 — Qwen4 k-sweep (generalization)

Qwen4-35B-A3B-UD-IQ4_XS (qwen4exp: indexer cache, MTP layer, IQ4_XS)
@32k q8_0, -ot per_layer_token_embd=CPU, short prompt, temp 0, k in
{30,34,38,41}, two passes in opposite orders (mirrors the Sage sweep):

| k | pass1 t/s | pass2 t/s | ram MiB | vram MiB | implied p1/p2 |
|---|---|---|---|---|---|
| 30 | 35.99 | 35.39 | 390 | 1653 | 14.72 / 14.47 |
| 34 | 32.49 | 33.17 | 442 | 1601 | 15.06 / 15.37 |
| 38 | 29.31 | 28.66 | 494 | 1549 | 15.18 / 14.85 |
| 41 | 27.67 | 27.88 | 536 | 1506 | 15.57 / 15.68 |

- k=30 has the lowest implied BW in BOTH passes (14.72 running first,
  14.47 running last) and k=41 the highest (15.57/15.68) — the
  additive signature reproduces on a second architecture with a
  different layout (indexer cache ~400 MiB larger vram side).
- Model fit on the 8 points: min RMS 2.4% vs additive 1.25% — additive
  wins on both models (Sage: 5.4% vs 1.6%).
- Fitted constants differ per model (Qwen4: BW_ram 17.5, BW_vram 380;
  Sage: 28.5, 140) — per-run two-probe measurement handles this; no
  hardcoded defaults needed.
- README now states the validation scope explicitly: short sequences
  (<=32k) on 35B-class hybrid MoE models; long-ctx ceilings remain
  optimistic estimates (attention compute unmodeled).

## External review round 4 (r23) — validation log

### Item 1 — three-probe verified calibration (noise sensitivity)

The reviewer simulated the r22 two-probe exact solve at 2% probe noise:
BW_ram landed 25–33.5 GB/s and BW_vram 104–211 GB/s (5th–95th
percentile) — an exact 2-point solve fits noise exactly and the
det/scale guard (0.05) never triggered (Sage k=41 vs k=30 gives ~23%).
Fixes implemented:

- Each probe is now the MEDIAN of 3 measured runs (warmup + 3),
  like the main benchmark. Live proof this matters: probe A's runs on
  Sage were [14.88, 34.55, 34.27] t/s — the first measured run after
  warmup was still cold (clocks ramping) at less than half speed; the
  median rejected it.
- Up to two extra probes (low + middle fitting k, then fallbacks)
  give >=3 equations for 2 unknowns: least squares solves BOTH
  bandwidths and the leftover residual VERIFIES the solve
  (fit_error_pct). >5% or implausible ranges -> recorded as
  unverified, single-probe r21 fallback, ceilings skipped with the
  reason. A 2-probe exact solve is recorded as
  "exact-2pt-unverified" and NOT trusted (it fits noise exactly).
- An explicit --bw-vram keeps the r21/r22 single-probe additive
  correction — extra probes only run in auto mode (their solve would
  otherwise override the correction the user asked for).
- Ceiling skip rules reordered: the calibration outcome (fit error /
  unverified solve) is a more relevant reason than the hwprobe-peak
  fallback, which now only fires when calibration did not resolve
  BW_vram at all.

Live validation (Sage @32k q8_0 ub=2048, default flags, limit 2):
probes -cmoe + k in [30, 35] -> BW_ram 30.6 GB/s, BW_vram 129.06 GB/s,
fit error 1.11% (<=5% -> solved, ceilings annotated on all 42 off
candidates). Consistent with the r22 two-probe live values (28.2 /
165) and the independent k-sweep fit (28.5 / 140) within noise.

### Item 2 — pre-flight warmup sized in tokens via /tokenize

The r22 char-count guess (max_ub // 40 + 2 copies of BENCH_PROMPT)
could fall short of max(ub) tokens (~3500 vs 4096 at 1.3 tokens/word),
so CUDA's large-batch working memory was never allocated. Fix:
`Server.tokenize` (POST /tokenize) + `_batch_filling_prompt` extends
the warmup base (prefill text or bench prompt) by doubling with a
tokenize check after each step, single-copy top-ups near the cap, so
the prompt reaches >= min(max ub, ctx-128) tokens without overflowing
the context (cap ctx-64). Any tokenize failure (old engine, odd
response, mid-growth error) falls back to a recorded char heuristic —
a tokenize failure must never demote a candidate. Live validation:
the header records source "tokenize", 3585 tokens >= 2048 min on Sage
@32k ub=2048; the mtp3cpu pre-flight candidates demoted honestly on a
real 644 MiB draft-compute-buffer OOM at load.

Test count: 295 (was 284 at r22).

### Follow-up — empty-prompt infinite loop (review)

An empty --prompt-file/--prefill-file tokenizes to 0 tokens; doubling
it never grows, so both _batch_filling_prompt loops (tokenize growth
and the char-heuristic fallback) would spin forever. Fixed: an empty
base falls back to BENCH_PROMPT for the pre-flight warmup (recorded as
empty_base_fallback; the bench itself still uses the user's prompt —
an empty warmup could never fill the batch anyway), and the growth
loop breaks when the token count stalls. Three regression tests; 298
tests total.

## v3 part 1 (r24) — llmp usage-summary inputs, validation log

llmp 0.2.0 (`usage-summary`) went live; the picker now consumes its
derived artifact. Design: new module `src/moe_pick/usage.py`; cli flags
`--usage-summary FILE`, `--usage-model NAME`, `--ctx-percentile`
(default p90); `--ctx` optional, `--objective` resolution
explicit > llmp-derived > default. Header records `ctx_source`,
`objective_source`, and a `usage_summary` block (model, requests,
window, ctx_need_tokens, prefill_share, peak_parallel_conversations,
peak_concurrent_requests, plus the derivations). Report labels derived
values as derived; the "guess" label now applies only to the underived
default objective.

Derivation rules: ctx = ctx_need_tokens[percentile] ceil to 1024,
floored at n_predict+1024 (the bench completion must fit); objective
bands: prefill_share <= 0.25 -> decode, < 0.5 -> balanced, >= 0.5 ->
prefill (judgement call, recorded in the header next to the share).
Guard: a derived prefill objective without --prefill-file fails loudly
(the prefill objective reads phase=="prefill" probes; without them
every candidate is excluded and the front would be empty). A
summary/--model name mismatch prints a note (alias vs path is
legitimate) — both names are in the header.

Live validation (real llmp fixtures, fit-only on Sage):
- soak fixture (real Sage-A1.5 35B MoE recording, 191 requests, three
  agents): p90 ctx_need 1473 -> ctx 2048; prefill_share 0.612 ->
  objective prefill -> guard fired without --prefill-file (clean error);
  with --prefill-file the run completed and the header/report record
  both derivations; explicit --objective decode overrode the derivation
  (objective_source "flag").
- parallel fixture (2 models): without --usage-model a clean error
  listing the available names; with --usage-model gemma: p90 763 ->
  ctx 1088 (the n_predict+1024 floor bound over the rounded 1024),
  prefill_share 0.056 -> decode.
- model-name mismatch note printed in both (fixture paths/aliases vs
  the local --model path).

Tests: 327 (was 298) — new tests/test_usage.py (20) + TestUsageSummary
cli interaction tests (9). peak_concurrent_requests is recorded in the
header but NOT yet applied to -np (part 2).

## v3 part 2 (r25) — -np from peak_concurrent_requests, validation log

Engine semantics verified BEFORE touching the math (never guess):
- Source: llama-context.cpp:394-411 — with explicit -np, kv_unified
  defaults to false (common/arg.cpp: "enabled if number of slots is
  auto"); -c is padded UP to 256, per-slot = pad256(floor(padded/np)),
  and the total KV pool becomes per-slot * np (can exceed -c).
  common/speculative.cpp: the MTP draft context sets
  cparams.n_ctx = llama_n_ctx(ctx_tgt) with n_seq_max = n_parallel —
  the draft cache scales the same way.
- Live (build a4e5552db): -c 4096 -np 3 -> "n_slots = 3, n_ctx_slot =
  1536"; -c 1000 -np 3 -> 512; -c 4096 -np 2 -> 2048. All match
  slot_ctx() exactly.

Implementation: placement.slot_ctx(ctx, np) mirrors the engine;
enumerate_candidates(np=) scales main KV + indexer and the MTP draft
caches as np * bytes(slot_ctx); candidates record np/slot_ctx. cli:
--np flag, resolution explicit > llmp > 1; derive_ctx gains np (the
-c total is per_slot * np — with np slots each slot gets ctx/np, so
deriving ctx without multiplying would truncate requests); explicit
ctx + np>1 warns when the per-slot context is below the workload's
percentile need; all server launches pass -np N; pre-flight warmup
bounds use the per-slot context. Header records np/np_source/slot_ctx.
The per-request decode ceiling is deliberately NOT np-scaled (one
request reads only its own slot's cache).

Bug found live during validation: the recommended command dropped
-np (always 1 before) AND -b (run-level since r18) — the pasted
command did not reproduce the benchmarked configuration. fmt_command
now emits -np (when != 1) and -b (bench.batch_size); verified by
regenerating the report from a live run: command now carries
"-c 4096 -np 2 -b 2048".

Live validation: soak summary (peak_concurrent_requests 2) -> -np 2,
ctx 4096 (2048/slot x 2); full bench run (limit 2) completed with all
server logs showing "n_slots = 2, n_ctx_slot = 2048" (engine agrees
with the picker's math); calibration solved (BW_ram 30.9, BW_vram
123.9, fit error 1.23%); candidate kv_bytes cross-checked by hand
(2 x 10880 B/token x 2048 = 44564480, exact).

Tests: 344 (was 327).

## r26 — review points 1+2 (np source switch + training-context check)

Point 1 (--np-from): derive_np(entry, source) — "requests" (default)
uses peak_concurrent_requests (avoids queueing), "conversations" uses
peak_parallel_conversations (one slot per active conversation; keeps
prefixes cached between requests, avoiding the cross-conversation
eviction loss llmp ranks high; costs more KV). The conversations
number is llmp's estimate (think-time-inclusive intervals) — recorded
as a caveat in the derivation info. --np-from without --usage-summary
prints a note. Fixed the derivation stderr message to name the field
actually used (it hardcoded peak_concurrent_requests).

Point 2 (training context): this engine build caps per-slot context
at the model's training context (server-context.cpp n_ctx_slot() =
min(n_ctx_seq, kv_unified_per_slot, n_ctx_train)) — so a per-slot ctx
above context_length means requests truncate there while KV is still
allocated for the larger value. The picker now warns loudly and
records slot_ctx_capped_at + model.context_length in the header, for
derived AND explicit ctx; never a silent cap. Your models carry
context_length 262144 (Sage/Tiel) / 1048576 (Qwen4), so it does not
bind on them today.

Live: crafted summary (conc 2 / conv 5) with --np-from conversations
-> -np 5, ctx 10240 (2048/slot x 5), message names the right field;
Sage --ctx 524288 -> training-context warning; --ctx 262144 -> none.
No llmp fixture has conv != conc, so the switch was validated with a
crafted summary + unit tests.

Tests: 353 (was 344).
