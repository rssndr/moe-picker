# MoE flag picker — architecture sketch

Draft design. **Nothing built yet.** Companion to `NOTES.md` (same folder).

## Problem

For an MoE GGUF model on a VRAM-constrained machine (target: laptop, e.g.
8 GB VRAM + 32 GB RAM), which llama.cpp flags give the best *sustained*
speed? The decision space:

| Knob | Flags | Nature |
|---|---|---|
| Expert placement | `-ncmoe N` (first N layers' MoE weights on CPU), `-cmoe` (all), `-ngl`, `-ot '<pattern>=CPU/GPU'` | ordinal / pattern |
| Batch | `-b`, `-ub` | small grid |
| KV | `--cache-type-k`, `--cache-type-v` (q8_0/q4_0) | small grid, **not quality-neutral** |
| KV offload | `-nkvo` / `--no-kv-offload` (KV cache kept on CPU, all-or-nothing) | changes VRAM budget **and** RAM-bandwidth ceiling; v0 fixes one setting, records it |
| Context | `-c` | input, not free knob |
| Loading | `--no-mmap`, `--mlock`, load-mode flags | affects load time, not decode |
| Spec-decode | `--spec-type draft-mtp`, `--spec-draft-cpu-moe`, `--spec-draft-n-cpu-moe` | **phase 2** — multiplies the space |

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
- `llmp` (`~/projects/llmp`) — future input: real context-length
  distribution → `--ctx` target; real prefill/decode balance → objective
  weights. Not a v0 dependency.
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
KV_bytes(ctx, kv_type) = f(heads_kv, head_dim, layers, ctx, quant)
fits(k) ⟺ GPU_resident(k) + KV_vram + compute_buf + margin ≤ VRAM_cap
   KV_vram = KV_bytes, or 0 under -nkvo (KV kept on CPU)
```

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

**Calibration** (`--calibrate-bandwidth`, v1): prefer a *weight-streaming*
calibration — time a full pass over the model's weights (e.g. a
CPU-resident load or one-token decode) and derive effective bandwidth from
bytes moved / time — over a synthetic stream/memcpy test. mmap page-fault
access patterns and hybrid P/E-core scheduling make synthetic bandwidth
unrepresentative of real expert-weight reads.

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
  `llama-bench` pure decode during v1 calibration before trusting the ratio.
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
  llama-server command line, pasteable.

## CLI sketch (draft — names will move)

```
moe-pick --model FILE.gguf --vram-cap 7750 --ctx 32764 \
         [--engine-bin ~/llama.cpp/build/bin] \
         [--ub "1024 2048 4096"] [--kv "q8_0 q4_0"] \
         [--runs 5] [--cooldown 20] [--nkvo] \
         [--objective decode|balanced|prefill|load] \
         [--no-spec] [--calibrate-bandwidth] [--prune-by-ceiling] [--json out.jsonl]
```

Defaults: objective=decode, no spec-decode (phase 2), KV=q8_0 only unless
asked (quality caveat), calibration off (hwprobe estimate used, labelled),
ceiling pruning off (opt-in, v1), nkvo off (KV on GPU).

## Data model (results.jsonl sketch)

```jsonc
{"kind":"run","ts":"...","model":{"path":"...","sha256":"...","shards":[...],"name":"..."},
 "engine":{"bin":"...","commit":"..."},"machine":{"hwprobe_snapshot":{...}},
 "objective":"decode","ctx":32764,"vram_cap_mb":7750,"nkvo":false}
{"kind":"candidate","ncmoe":24,"ot":null,"ngl":99,"ub":2048,"kv":"q8_0","ctx":32764,
 "fits":true,"resident_mb":7100,"ceiling_tps":31.2,"ceiling_basis":"ram-bandwidth"}
{"kind":"measure","candidate_id":1,"order":3,"phase":"load|warmup|run|prefill","run":2,
 "ttft_ms":840,"decode_tps":28.9,"prefill_tps":410,"load_s":41.2,
 "vram_peak_mb":7412,"clock_avg_mhz":1305,"throttle":false}
```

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
- **v3** — llmp-driven objective: real context distribution → ctx target;
  prefill/decode balance → objective weights; results.jsonl becomes the
  collection-wide record format (see NOTES.md, Interface section).
