# SPEC.md — module interfaces & build contract

Build contract, originally written for v0's four parallel coding tasks
(A–D); the revision history below tracks every contract change through
r19. Design spec: `ARCHITECTURE.md` (same folder, see Phasing).

Revision history:
- r26 (review points 1+2): `--np-from requests|conversations` —
  derive_np(entry, source) picks peak_concurrent_requests (default;
  avoids queueing) or peak_parallel_conversations (one slot per
  conversation, avoids cross-conversation cache eviction; llmp
  estimate caveat recorded). Without --usage-summary the flag prints
  a note. Training-context check: the engine caps per-slot context at
  the model's context_length (server-context.cpp n_ctx_slot()), so a
  per-slot ctx above it (derived OR explicit) now warns loudly and
  records slot_ctx_capped_at + model.context_length in the header —
  never a silent cap. Fixed the -np derivation stderr message to name
  the field actually used.
- r25 (v3 part 2 — -np from peak_concurrent_requests + recommended
  command fix): engine semantics verified first (llama-context.cpp:
  394-411 + live logs: explicit -np -> kv_unified=false; -c padded to
  256, per-slot = pad256(floor(padded/np)), total pool = per-slot*np;
  draft context inherits per-slot size, common/speculative.cpp).
  placement: new `slot_ctx(ctx, np)` mirroring the engine;
  enumerate_candidates gains np — main KV/indexer and MTP draft caches
  scale as np * bytes(slot_ctx); candidates record np/slot_ctx. cli:
  `--np N` flag; resolution explicit > llmp peak_concurrent_requests >
  1 (np_source); derived ctx = per_slot * np (derive_ctx gains np);
  explicit ctx + np>1 warns when per-slot context truncates the
  workload; all server launches (bench/preflight/calibration) pass
  -np N; warmup token bounds use the per-slot context; header records
  np/np_source/slot_ctx. report: fmt_command emits -np (when != 1)
  and -b (bench.batch_size) — fixes a pre-existing r18 gap where the
  recommended command dropped the run-level -b and did not reproduce
  the benchmarked configuration. The per-request decode ceiling is
  deliberately NOT np-scaled (one request reads only its own slot's
  cache).
- r24 (v3 part 1 — llmp usage-summary inputs): new module
  `src/moe_pick/usage.py` consumes `llmp usage-summary --json`
  (llmp design §13–14): `load_usage_summary` (versioned envelope, null
  = not-measured), `select_model` (single model auto; several require
  --usage-model, fail loudly), `derive_ctx` (ctx_need_tokens percentile
  -> --ctx, ceil to 1024, floored at n_predict+1024 so the bench
  completion fits), `derive_objective` (prefill_share bands: <=0.25
  decode, <0.5 balanced, >=0.5 prefill). cli: `--ctx` optional;
  `--usage-summary FILE`, `--usage-model NAME`, `--ctx-percentile`;
  `--objective` default None -> explicit > llmp-derived > "decode"
  default. Header records ctx_source / objective_source / usage_summary
  (incl. peak_concurrent_requests, recorded but NOT yet applied to
  -np — part 2). A derived prefill objective without --prefill-file
  fails loudly (all candidates would be excluded). report: the "guess"
  label applies only to the underived default objective; llmp-derived
  objectives and ctx are labelled as derived. A model-name mismatch
  between summary and --model prints a note (alias vs path is
  legitimate). Works without a summary — fallback unchanged.
- r23 (review round 4): (1) THREE-PROBE verified calibration — each
  probe is the MEDIAN of 3 measured runs (`_run_bw_probe` returns the
  runs list); `calibrate_bw_ram` runs up to two extra probes (low +
  middle fitting k, then fallbacks) and solves BOTH bandwidths by least
  squares over >=3 probes, VERIFIED by the residual (info records
  fit_error_pct; >5% or implausible ranges -> recorded as unverified
  and the single-probe r21 path is used). A 2-probe exact solve fits
  noise exactly, so it is recorded as "exact-2pt-unverified" and NOT
  trusted. An explicit --bw-vram keeps the single-probe additive
  correction (extra probes only run in auto mode). Ceiling skip rules
  reordered: calibration outcome (fit error / unverified solve) before
  the hwprobe-peak fallback. (2) Pre-flight warmup sized in TOKENS:
  `Server.tokenize` (POST /tokenize) + `_batch_filling_prompt` extends
  the warmup base (prefill text or bench prompt) to >= min_warmup_tokens
  (= min(max ub, ctx-128)) via /tokenize with doubling growth capped at
  max_warmup_tokens (ctx-64); char-heuristic fallback (recorded) when
  /tokenize is unavailable. `_preflight_vram` gains warmup_base /
  min_warmup_tokens / max_warmup_tokens (was warmup_prompt); the
  achieved count and source are recorded in the preflight header.
- r22 (review round 3): (1) TWO-PROBE calibration — `calibrate_bw_ram`
  gains `probe_b_ncmoe` (list of k values tried in order until one
  loads) and solves BOTH bandwidths from measurements via the 2x2
  system t = ram/BW_ram + vram/BW_vram (guards: conditioning,
  positivity, plausible ranges; single-probe r21 path kept as
  fallback and for explicit --bw-vram). Info records probe_a/probe_b/
  two_probe/bw_vram_gbs_measured. (2) Ceiling skip rule: when BW_vram
  would come only from the hwprobe PEAK estimate, or BW_ram is the
  probe's uncorrected implied value, ceiling annotations are skipped
  with an explicit reason (stderr + bench.ceiling_skip_reason,
  bw_vram_source="hwprobe-peak"). (3) Pre-flight warmup fills the
  batch: warmup_prompt = prefill file text when given, else the bench
  prompt repeated to >= max(ub) tokens (`_preflight_vram` gains
  warmup_prompt; the prefill file read moved before the pre-flight
  block). (4) `--seed` (default 42) in every completion payload,
  recorded in bench.sampling; `--prompt-file` replaces the bench
  prompt (bench.prompt_file), threaded through run_candidate (new
  prompt param), the calibration probes and the pre-flight warmup.
- r21 (additive ceiling model + calibration correction; review point 5
  confirmed by k-sweep): `ceiling_tps` is now additive —
  t = ram/BW_ram + vram/BW_vram, ceiling = 1/t, basis
  "additive-bandwidth", binding = larger time term (was min over
  bounds). K-sweep evidence (Sage @32k, k in {30,34,38,41}, two pass
  orders): min RMS rel err 5.4% vs additive 1.6%; implied_BW rises
  18.1 -> 21.3 GB/s k=30 -> -cmoe in both orders. `calibrate_bw_ram`
  gains `bw_vram_gbs` and corrects implied -> true BW_ram via
  1/BW_ram = 1/implied - (vram/ram)/BW_vram (info records
  bw_ram_implied_gbs / bw_ram_gbs / bw_correction; guard keeps implied
  when inapplicable); bw_vram resolution moved before calibration.
  Report renders basis via `_BASIS_DISPLAY`. `--prune-by-ceiling`
  stays default off.
- r20 (external review round 2 — sampling protocol, pre-flight holes,
  draft KV flags, free-based cap): (1) bench sampling is configurable
  (`--temperature` default 1.0, `--top-p` 0.95, `--top-k` 20) and
  applies to ALL candidates in a run; `Server` carries a `sampling`
  dict into every completion payload; run header records
  `bench.sampling`. Default changed from temperature 0 — measured on
  Sage: spec speedup +43% at temp 0 (88.5% draft acceptance) vs -3% at
  temp 1.0 (~51% acceptance). (2) Pre-flight probes the LARGEST-ub
  candidate of each spec variant (sort key `(-ub, -need)`; compute
  buffers grow with ub) and measures VRAM after one warmup completion
  as the peak of 3 samples (CUDA working memory grows during
  inference). (3) Engines with `-ctkd/-ctvd`
  (`_engine_supports_draft_cache_type`) get the draft KV type set
  explicitly per candidate — `enumerate_candidates` gains
  `draft_cache_type_flags`; draft cache sized at the candidate's KV
  type and `-ctkd/-ctvd` emitted; without the flags the f16 default
  (r19) is assumed. Header records `engine.draft_cache_type_flags`;
  candidates record `draft_kv_type`. (4) Auto VRAM cap is based on
  nvidia-smi `memory.free` minus reserve (was `memory.total`);
  `_detect_vram_mb` returns `(total, used, free)`; header records
  `vram_free_mb`; report renders the free-based cap. (5)
  `attention_layers` documents that the `full_attention_interval` rule
  is qwen35moe-derived and safe only via the tensor cross-check;
  stale "-ngl 99" strings in `calibrate_bw_ram` fixed.
- r19 (draft KV always f16 + per-variant pre-flight; found live during
  external-review point-6 testing): the MTP draft context's KV cache type
  is ALWAYS f16 regardless of --cache-type-k/v —
  `common_params_speculative_draft` defaults cache_type_k/v to
  GGML_TYPE_F16 (common.h:365,617), no CLI flag overrides them, and
  `common_base_params_to_speculative` copies them into the draft context
  params (common/speculative.cpp:3189-3190, called from
  server-context.cpp:1375). Live proof: the draft KV alloc that OOMed at
  Sage k=38 @262k q8_0 was exactly 512 MiB = 1 layer × f16 × 262k ctx.
  `enumerate_candidates` now sizes draft_kv_bytes/draft_indexer_bytes at
  f16 (was: candidate's kv_type, underestimating ~1.9x q8_0 / ~3.6x
  q4_0). The pre-flight VRAM check is now PER SPEC VARIANT (the draft
  context adds its own compute buffer, ~1846 MiB measured at 262k): max 2
  loads per variant, 4 total; sort key, `_preflight_vram` predicted bytes
  and the fit adjustment all include draft cache bytes; run header
  records `preflight.overhead_mb_by_variant` (was `overhead_mb`).
- r18 (external review points 1, 2, 7, 8 + pre-flight VRAM check):
  `-ngl` is L+1 per model (was hardcoded 99); `-b` defaults to max(ub
  grid) since llama.cpp caps n_ubatch at n_batch (explicit `-b` in
  --extra-flags wins; header records bench.batch_size/batch_source);
  `Server.start` refuses to spawn on a busy port (SO_REUSEADDR tolerates
  TIME_WAIT) and verifies server identity via /props model_path after
  /health; auto VRAM cap warns when VRAM is already in use (header
  records vram_used_mb); new pre-flight VRAM check (default on,
  `--no-preflight` to skip): loads the highest-need fitting candidates
  (max 3), demotes OOM-at-load candidates, and adjusts remaining fit
  decisions by the measured compute-buffer overhead (live repro that
  motivated it: Sage k=29 @32k loaded at 7784 MB vs 7680 cap).
- r17 (probe-verified placement math; external review points 3+4):
  main-context KV counts TRUNK ATTENTION LAYERS ONLY —
  `attention_layers()` derives them from metadata
  (attention.recurrent_layers / full_attention_interval) with a
  tensor-inventory cross-check (separate attn_k.weight/attn_v.weight
  only; fused attn_qkv.weight on recurrent layers is the gated-delta-net
  projection, NOT a cache) — block_count overestimated KV ~3.7x on the
  hybrid models in the collection. New `indexer_bytes()` for QSA indexer
  caches (attention.indexer.key_length, 2 matrices per trunk attention
  layer, follows -nkvo). `token_embd.weight` is always CPU-resident in
  the engine (llama-model.cpp:1943) — excluded from GPU resident and
  from -ot stems. MTP-layer weights excluded from resident when spec is
  off (engine ignores them); mtp*cpu variants keep draft experts on CPU.
  `value_length` sizes the V row separately; per-layer array attention
  metadata, sliding-window attention and MLA (kv_lora_rank/q_lora_rank)
  fail loudly at ingest; attn_kv_a_mqa no longer false-matches the
  head_dim cross-check; recurrent (SSM) state documented as a fixed
  per-sequence allocation absorbed by margin_mb. All verified EXACTLY
  against the engine via a C++ probe on `llama_get_memory_breakdown`
  (src/llama-ext.h) on all three real models — see docs/NOTES.md.
- r2 (post Task B review): `--cache-ram` corrected to `-nkvo` (KV-offload
  lever); Stage 2 resident formula fixed (k / L−k); exact ggml KV block sizes.
- r3 (post A–D first-delivery review): tensor records gain `dims`; run header
  gains `port`; measure phase enum gains `prefill` (long-prompt probe);
  `run_candidate` gains `prefill_prompt`; prefill objective sourced from
  probe records; head_dim cross-check + dense-model rejection added to Task B;
  `ignore_eos` added to Task C.
- r4 (v0.1, shared experts): shared-expert bytes are always GPU-resident
  under -ncmoe/-cmoe (the override regex covers routed `*_exps` only —
  verified `common/common.h:1330`); Task B includes them in the resident
  base instead of raising; latent experts still fail loudly.
- r5 (protocol flags, post live-bench review): cli gains `--n-predict`
  (generation length per measured run) and `--extra-flags` (raw passthrough:
  `-fa`, `-b`, `--load-mode`, …); run header now records `margin_mb`,
  `limit`, `rounds`, `order`, and `bench{n_predict, extra_flags}` so
  absolute numbers stay comparable across runs. (Experiment A later showed
  generation length 64→1024 has no measurable effect on sustained t/s —
  the flag is kept for comparability, not because it changes numbers.)
- r6 (session warm, post k-sweep): cli reads all shards once before
  benchmarking (`warm_page_cache`, `--no-warm` to skip, duration recorded
  as `bench.page_cache_warm_s`) — the sweep showed first visits of a
  session run ~15% cold because per-visit warmups only touch a fraction
  of the experts. Also: engine `version` string recorded in the run header
  (r5.1) after the Debug-build-vs-release-binary incident.

## v0 scope (from ARCHITECTURE.md phasing)

- ncmoe × ub × KV frontier enumeration (analytic pruning before any model load)
- benchmark protocol: warmup discarded, N runs, cooldown, clock sampling,
  **interleaved candidate ordering**, long-prompt prefill probe
- Pareto report + `results.jsonl` with run metadata (multi-shard sha256 /
  engine commit / machine snapshot)
- `-nkvo` (no KV offload) fixed to one setting per run (default off),
  recorded in run metadata
- NOT in v0: ceiling model (v1), spec-decode (v2), llmp integration (v3)

## Hard constraints

- python3 **stdlib only** (no pip installs; `unittest`, not pytest)
- collection convention: model, paths, engine bin are arguments/config,
  never hardcoded
- **fail loudly** on unknown architectures / ggml types / tensor patterns —
  raise, never guess byte math
- results as data: every run writes `results.jsonl` records per the schemas
  below

## Ground truth sources (read, don't guess)

- GGUF format, ggml type table (block sizes / bytes per type), metadata key
  names, tensor name patterns, server flag semantics: the local llama.cpp
  checkout at `/home/rssndr/projects/llama.cpp` (grep `src/`, `common/`,
  `ggml/include/`). Example:
  `grep -rn "LLM_KV_BLOCK_COUNT" ~/projects/llama.cpp/src | head`
- Bench prior art: `/home/rssndr/projects/bench/ctx256k-sweep.sh` (server
  lifecycle, health polling, bench loop) and
  `/home/rssndr/projects/bench/engine-comparison/bench.py` (telemetry
  parsing). Reuse their *approach*, not their code.
- Real GGUFs for testing (read-only):
  `/home/rssndr/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
  (2-shard MoE, **has shared experts → Task B must reject it**) and
  `/home/rssndr/models/*.gguf` (single-file models).
- **Verified pre-v0 (llama.cpp `common/arg.cpp`):** `--cache-ram N` is the
  server *prompt* cache, NOT KV spill; the KV-to-CPU lever is
  `-nkvo`/`--no-kv-offload` (bool, all-or-nothing). `-ncmoe N` keeps the
  first N layers' MoE weights on CPU (so GPU-resident expert bytes shrink
  as N grows). KV quant sizes use exact ggml block sizes incl. the fp16
  scale (q8_0 = 34 B / 32 elems, q4_0 = 18 B / 32 elems), not rounded
  bytes/elem.

- r7 (v1 ceiling, part 1): new `ceiling.py` (active bytes split RAM/VRAM,
  ceiling = min bandwidth bound; KV read per token = whole cache at
  seq_len — fixed after tests caught a per-token-storage bug); cli flags
  `--bw-ram`/`--bw-vram`/`--ceiling-seq-len`, candidates gain
  `ceiling_tps`/`ceiling_basis`/`ceiling_binding`/`active_*_bytes`; report
  gains a `vs ceiling` column and a `## Ceiling verdict` section
  (>=90% → "stop tuning" verdict; >100% → estimate too low). Still pending
  for full v1: `--calibrate-bandwidth` active probe and opt-in
  `--prune-by-ceiling`.
- r7.1 (v1 ceiling, part 2): `--calibrate-bandwidth` active probe —
  one extra server load with experts on CPU (`-ngl 99 -cmoe`, the
  weight-streaming regime; an all-CPU `-ngl 0` probe was tried and
  rejected: CPU compute becomes the bottleneck, 7.4 vs 18 GB/s implied),
  decode t/s × active RAM bytes = effective BW; recorded in
  `bench.calibration`, overrides `--bw-ram`. Live-validated: 20.1 GB/s,
  consistent with the 17.7–19.0 GB/s curve-implied range.
- r16 (probe hardening + report/terminal fixes, post user-run review):
  (1) the auto-calibration probe now passes the detected `-ot <stem>=CPU`
  flags (`ot_flags` param on `calibrate_bw_ram`) — without them the probe
  OOMed on KV alloc for models whose resident floor needs the CPU-tensor
  override (user's 262k Qwen4 run). (2) When the probe's KV cache exceeds
  VRAM headroom (`_probe_kv_overflows`: most-offloaded full-k candidate's
  resident + KV + margin > cap), the probe runs with `-nkvo` (`nkvo`
  param); but forcing a multi-GiB KV into RAM alongside a mmap'd model
  can thrash instead of failing — live-found: Qwen4 29.8 GiB + 5.8 GiB KV
  vs 31 GiB RAM calibrated a bogus 1.8 GB/s (probe 3.2 t/s). Guard:
  skip calibration when `model.size_bytes + probe_kv > 0.85 × RAM`
  (`_ram_total_bytes` reads /proc/meminfo; unknown RAM → skip, fail
  safe). (3) Report: feasible-but-unvisited candidates are labelled
  "not benchmarked (--limit N)" instead of "no successful runs"
  (`_exclusion_reason` limit param, `stats["n_measures"]`). (4) The
  recommended command is printed to stdout after the report
  (`write_report_and_recommend` returns `(front, recommended_cmd)`;
  `write_report` wrapper unchanged). Live-validated: the user's failing
  262k spill scenario now skips calibration with an explicit thrash
  message, benchmarks visits, and prints the k=38 `-ot
  per_layer_token_embd=CPU` command (the user's own qwen4() config
  class) on the terminal.
- r15 (auto defaults): `--cpu-tensors` default ON (BooleanOptionalAction;
  --no-cpu-tensors disables); `--spec-grid` default "auto" — ["off",
  "mtp3cpu"] when the model has MTP AND `llama-server --help` advertises
  --spec-type/draft-mtp (new _engine_supports_spec probe, fail-soft),
  else ["off"]; header gains spec_grid_source. `--calibrate-bandwidth`
  tri-state (True=force / False=off / None=auto): auto probes when
  benchmarking with no known bw source (explicit --bw-ram wins; forced
  probe overrides it); probe failure degrades gracefully (run continues
  without ceiling data). bw_ram_source gains "auto-calibration".
  --kv-spill deliberately stays opt-in: auto-KV-offload cannot be
  probed via --help, so auto-on would guess engine capability and waste
  OOM visits. Live-validated: bare command on Qwen4 -> 48/504 fit with
  auto cap + auto spec-grid (engine probe passed on 1.1.1-dev) + auto
  cpu-tensors; auto-calibration fired on a Tiel bench (15.2 GB/s).
- r14 (auto VRAM cap): `--vram-cap` is no longer required; omitted, the
  cli auto-detects nvidia-smi `memory.total` (GPU 0) minus
  `--vram-reserve-mb` (default 512 MB). Explicit flag wins; detection
  failure is a loud error asking for an explicit cap (never guess).
  Header gains vram_cap_source / vram_total_mb / vram_reserve_mb;
  report shows the auto derivation. Caveat documented: nvidia-smi total
  (8192 MB here) exceeds CUDA-usable VRAM (7839 MB) by driver-reserved
  memory — the reserve covers it; tune --vram-reserve-mb or pass an
  explicit cap. Live-validated: auto cap 7680 MB (8192 - 512).
- r13 (v2.3, auto -ot variants): `find_cpu_tensor_stems` detects large
  always-resident global tensors (embd/other groups, layer is None,
  grouped by name stem, >= cpu_tensor_min_bytes); `enumerate_candidates`
  gains `cpu_tensors`/`cpu_tensor_min_bytes` and emits one variant per
  stem with '-ot <stem>=CPU' flags (regex_search semantics verified at
  src/llama-model-loader.cpp:1393) and the stem's exact bytes subtracted
  from the resident base. cli gains `--cpu-tensors` /
  `--cpu-tensor-min-mb` (default 512 MB), recorded in the header.
  Live-validated on Qwen4-35B-A3B-UD-IQ4_XS (2-shard): 0/126 -> 9/84
  fitting candidates, all '-ot per_layer_token_embd=CPU' — the lever
  from the user's hand-written qwen4() command, now discovered
  automatically (results/qwen4-ot-demo/).
- r12 (v2.2, spec telemetry): measure records gain draft_n /
  draft_n_accepted / accept_rate (filled from server timings when
  present — spec candidates only); report shows a measured
  "⚡ draft acc NN%" label and a "Measured spec speedups" footnote
  pairing each spec candidate with the off candidate of the same
  k/ub/kv. A *predictive* spec ceiling is deliberately NOT modeled:
  it would need compute/draft cost ratios we will not guess (the naive
  x(1+alpha*d) bound overpredicts the measured +32% by ~2.7x) — the
  project's never-guess rule wins; realized numbers are reported
  instead.
- r11 (v2.2, KV spill): `enumerate_candidates` gains `kv_spill`
  (default False); candidates failing only on KV VRAM overflow emit
  fits=true with kv_location="ram-spill" + explanatory notes (engine
  auto-KV-offload verified on distro 10015 — VRAM flat during generation
  at -c 262144; load-time VRAM = resident + compute buffers, NOT KV).
  cli gains `--kv-spill` (header field kv_spill); ceiling annotation for
  spill candidates uses the RAM-side active-bytes path; report flags
  cell gains a "⚠ KV in RAM" label. Live-validated: Tiel k=39 at
  -c 262144 loads and measures 33.6 t/s with KV in RAM
  (results/spill-demo/).
- r10 (warmup knob): `run_candidate` gains `warmup_runs` (default 1 —
  behavior unchanged); cli gains `--warmup-runs`, recorded in
  `bench.warmup_runs`. Motivated by a scout observation of a ~20% cold
  run-1, but a controlled A/B (results/warmup-ab/) disproved the
  hypothesis: warmup count/length made no measurable difference
  (spreads <=1.3 t/s in all regimes). Knob added for tunability, not
  because the default needed fixing.
- r9 (v2 part 1, spec grid): `enumerate_candidates` gains `spec_grid`
  (default ["off"]); `SPEC_VARIANTS` = off / mtp1cpu / mtp3cpu / mtp3gpu
  (flags verified against the distro binary's --help). Spec variants
  require next_predict_count > 0 (PlacementError otherwise) and add the
  MTP draft's own KV cache (kv_bytes over next_predict_count layers,
  new `n_layers` param) to the VRAM budget; candidate records gain
  `spec` and `draft_kv_bytes`. cli gains `--spec-grid` (recorded in the
  run header). Ceiling annotation marks spec candidates
  basis="spec-not-modeled" (acceptance rate unknown — never guess).
  Live-validated on Sage-A1.5: off 36.7 t/s -> mtp3cpu 48.3 t/s (+32%)
  at k=32, consistent at k=33/34 (results/spec-grid-demo/).
- r8 (v1 ceiling, part 3): opt-in `--prune-by-ceiling` (+ `--prune-margin`,
  default 0.15) — during rounds ≥ 2 the cli skips remaining visits of
  already-measured candidates whose `ceiling_tps` < best measured decode
  t/s × (1 − margin); emits `phase="pruned"` measure records (Interface 3);
  report gains a distinct exclusion reason ("pruned by ceiling before any
  successful run") and a footnote listing pruned candidates (medians over
  fewer rounds). Candidates without ceiling data are never pruned;
  `ceiling.should_prune` is the pure gate, unit-tested.

## Repo layout & file ownership

```
moe-pick                 # entry script — integration agent
src/moe_pick/
  __init__.py            # shared
  gguf.py                # TASK A
  placement.py           # TASK B
  bench.py               # TASK C
  report.py              # TASK D
  cli.py                 # integration agent
tests/
  test_gguf.py           # TASK A
  test_placement.py      # TASK B
  test_bench.py          # TASK C
  test_report.py         # TASK D
```

Each task creates/modifies ONLY its own files. If you think an interface in
this doc must change, do not edit this doc — describe the needed change in
your final reply.

## Interface 1 — model.json (Task A produces; Task B consumes)

```json
{
  "path": "/abs/model.gguf",
  "shards": ["/abs/model-00001-of-00002.gguf", "/abs/model-00002-of-00002.gguf"],
  "identity": {"algo": "sha256", "shard_sha256": ["..."], "combined_sha256": "..."},
  "size_bytes": 12345,
  "architecture": "qwen3moe",
  "metadata": {"block_count": 40, "...": "raw kv pairs, arch prefix stripped"},
  "block_count": 40,
  "expert_count": 128,
  "expert_used_count": 8,
  "expert_feed_forward_length": 768,
  "expert_shared_feed_forward_length": 0,
  "expert_latent_length": null,
  "context_length": 262144,
  "embedding_length": 2048,
  "head_count": 32,
  "head_count_kv": 8,
  "head_dim": 128,
  "next_predict_count": 0,
  "tensors": [
    {"name": "blk.0.ffn_gate_exps.weight", "layer": 0, "group": "expert",
     "ggml_type": "iq4_xs", "ggml_type_id": 21, "dims": [512, 256, 128],
     "nelements": 123, "n_bytes": 456, "shard": 0}
  ]
}
```

- `group` ∈ `{"embd","attn","expert","shared_expert","other"}`; `layer` =
  block index or null.
- `dims` = the GGUF dimension array (ne[0] fastest-varying) — included so
  Task B can cross-check `head_dim` against attention tensor shapes.
- Missing optional keys (e.g. `expert_latent_length`) → null, not absent;
  absent count keys that semantically mean zero (`expert_count`,
  `expert_used_count`, `expert_shared_feed_forward_length`,
  `next_predict_count`) → 0.
- Unknown architecture / ggml type / unclassifiable tensor name →
  `ModelError`. Tensor names that look expert-ish (contain `exps`) but match
  no known expert pattern must raise, not fall through to `other`.
- `combined_sha256` = sha256 of the concatenated hex shard hashes (define
  exactly in the code docstring).

## Interface 2 — candidate record (Task B produces; Tasks C, D consume)

One JSON object per line (`candidates.jsonl`):

```json
{"id": 1, "ncmoe": 24, "ngl": 99, "ub": 2048, "kv": "q8_0", "ctx": 32764,
 "fits": true, "resident_bytes": 7000000000, "kv_bytes": 300000000,
 "total_bytes": 7300000000, "vram_cap_bytes": 8120000000,
 "flags": ["-ngl", "99", "-ncmoe", "24", "-ub", "2048",
           "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"],
 "notes": ""}
```

- `flags` = the exact placement/batch/KV llama-server args for this
  candidate, in canonical form (Task B). Base flags (`-m`, `--port`, `-c`,
  `-nkvo` when set…) are added by bench/cli.
- Canonical ncmoe mapping: k=0 → `-ngl 99` only; 0<k<L → `-ngl 99 -ncmoe k`;
  k=L → `-ngl 99 -cmoe`. Verified against llama.cpp source.
- Infeasible candidates are still emitted with `fits: false` and empty
  `flags` (the report shows what was pruned and why).
- `resident_bytes` = GPU-resident bytes = `(L−k)·expert_bytes + attn +
  embd + other + shared_expert` (first k layers' *routed* experts on CPU
  under `-ncmoe k`; shared experts stay on GPU for every k).

## Interface 3 — results.jsonl records (Task C writes; Task D reads)

Run header (written once by cli):

```json
{"kind": "run", "ts": "iso8601",
 "model": {"path": "...", "identity": {"...": "..."}, "architecture": "..."},
 "engine": {"bin": "...", "commit": "..."},
 "machine": {"hwprobe": {"...": "..."} },
 "objective": "decode", "ctx": 32764, "vram_cap_mb": 7750, "nkvo": false,
 "port": 8181, "runs": 3, "cooldown_s": 20,
 "ub_grid": [1024, 2048, 4096], "kv_grid": ["q8_0"]}
```

Candidate record: `{"kind": "candidate", ...same fields as Interface 2...}`. (r9: + `spec`, `draft_kv_bytes`.)

Measure record:

```json
{"kind": "measure", "candidate_id": 1, "order": 3,
 "phase": "load|warmup|run|prefill", "run": 2,
 "ttft_ms": 840.0, "decode_tps": 28.9, "prefill_tps": 410.0, "load_s": 41.2,
 "vram_peak_mb": 7412, "clock_avg_mhz": 1305.0, "throttle": false,
 "error": null}
```

- `phase "load"`: emitted once per candidate server start, carries `load_s`.
- `phase "prefill"`: emitted once per candidate when a prefill prompt is
  configured — a long-prompt probe (`n_predict=1`) carrying `prefill_tps`
  (server `prompt_per_second`) and `ttft_ms`. This is the spec's ~15k-token
  prefill measurement; the short-prompt `prefill_tps` on `run` records is
  NOT a substitute.
- `phase "pruned"` (r8, opt-in `--prune-by-ceiling`): emitted by the cli
  when a planned visit is skipped because the candidate was already
  measured and its `ceiling_tps` < best measured decode t/s ×
  (1 − `prune_margin`). Carries `ceiling_tps`, `best_measured_tps`,
  `prune_margin`, and a human-readable `note`; `error` stays null (a prune
  is not a failure). Candidates with no ceiling data are never pruned, and
  every candidate gets at least one full battery before any pruning.
- `order` = position in the executed plan (interleaving evidence); the cli
  fills it from the `make_order` plan.
- Nulls allowed when a metric couldn't be sampled; `error` set on failed runs.

## Module signatures (stubs exist in `src/moe_pick/`)

`gguf.py` (A):
- `class ModelError(Exception)`
- `file_identity(path: str) -> dict` — `{"shards", "shard_sha256", "combined_sha256"}`
- `load_model(path: str) -> dict` — model.json schema; raises `ModelError`

`placement.py` (B):
- `class PlacementError(Exception)`
- `kv_bytes(model: dict, ctx: int, kv_type: str) -> int`
- `enumerate_candidates(model: dict, *, vram_cap_mb: int, ctx: int, ub_grid: list[int], kv_grid: list[str], nkvo: bool = False, margin_mb: int = 512) -> list[dict]`
  — when `nkvo=True`, KV bytes are excluded from the VRAM budget (KV on CPU).

`bench.py` (C):
- `class BenchError(Exception)`
- `class Server` — `Server(engine_bin, model_path, port=8181, base_flags=None)`;
  `start(candidate_flags, log_path) -> float` (returns load_s; raises
  `BenchError` on failure/timeout); `stop()`; `props() -> dict`
- `class ClockSampler` — `start()` / `stop() -> dict` returning
  `{"clock_avg_mhz", "vram_peak_mb", "throttle", "samples"}`; polls
  `nvidia-smi`; degrades to nulls (recorded) if unavailable
- `parse_timings(completion_response: dict) -> dict`
- `make_order(candidate_ids: list[int], strategy="interleaved"|"sequential"|"random", rounds=2, seed=0) -> list[int]` — pure function
- `run_candidate(server: Server, candidate: dict, *, runs: int, cooldown_s: float, clock_sampler=None, prefill_prompt: str | None = None) -> list[dict]`
  — load + warmup + optional prefill probe + N run records. The cli calls
  this once per plan visit (a "battery": one server start, warmup, probe,
  N runs) and fills `order` from the plan.

`report.py` (D):
- `class ReportError(Exception)`
- `load_results(path: str) -> dict` — `{"run": header, "candidates": {id: rec}, "measures": [...]}`
- `pareto_front(candidates: dict, measures: list[dict], objective: str) -> list[int]`
- `fmt_command(candidate: dict, *, model_path: str, engine_bin: str, port: int, ctx: int, nkvo: bool = False) -> str`
- `write_report(results_path: str, out_md: str, objective: str) -> list[int]`
  — reads `port` and `nkvo` from the run header for the recommended command.

## Pareto objectives (Task D)

Per candidate, aggregate `phase=="run"` measures by **median** (decode_tps,
ttft_ms, prefill_tps, vram_peak_mb); `load_s` from the `phase=="load"`
record; probe `prefill_tps`/`ttft_ms` from `phase=="prefill"` records when
present. Metric directions per objective:

- `decode`: max decode_tps, min vram_peak_mb
- `balanced`: max decode_tps, min ttft_ms, min vram_peak_mb
- `prefill`: max prefill_tps **from the phase="prefill" probe records**
  (a candidate with no probe record is ineligible for this objective, reason
  "no prefill probe"), min ttft_ms, min vram_peak_mb
- `load`: min load_s, min vram_peak_mb, max decode_tps

Dominance: A dominates B iff no worse on every metric and strictly better on
≥1. Front = non-dominated candidates with ≥1 successful run; all others
listed with a reason (dominated / no successful runs / pruned infeasible /
missing metrics / no prefill probe). Null-metric policy: null samples are
skipped in medians; a candidate whose objective metric is null in every
successful run is ineligible ("missing metrics") — dominance cannot be
evaluated honestly. KV=q4_0 candidates carry a quality-caveat label in the
report. The default objective is labelled as a guess. The report's
prefill t/s column shows the probe value when present, else the run-record
median (labelled).

## GGUF format notes (Task A; verify against llama.cpp source)

- Header: magic uint32 LE = `"GGUF"` (0x46554747), version uint32 (2 or 3),
  tensor_count uint64, metadata_kv_count uint64.
- String: uint64 length + UTF-8 bytes. KV: key string, value_type uint32,
  value.
- Value types: 0 uint8, 1 int8, 2 uint16, 3 int16, 4 uint32, 5 int32,
  6 float32, 7 bool, 8 string, 9 array, 10 uint64, 11 int64, 12 float64.
  Array: elem_type uint32, count uint64, then elements (no per-element tag).
- Tensor info: name string, n_dimensions uint32, dimensions uint64[]
  (ne[0] = fastest-varying), ggml_type uint32, offset uint64 (from data
  start; data start aligned to `general.alignment`, default 32).
- `n_bytes = ceil(nelements / type_block_size) * type_size` — type table
  from the ggml source (`ggml/include/ggml.h` enum + type traits), NOT from
  memory.
- Metadata keys are prefixed: `general.architecture`,
  `<arch>.block_count`, `<arch>.expert_count`, … Strip the arch prefix into
  `metadata`; also populate the typed top-level fields.
- Split files: `-0000N-of-0000M.gguf` naming; each shard has its own header;
  metadata kv typically in shard 1; tensor infos distributed across shards.
  Merge all shards' tensor lists; `shard` field = shard index.

## Tasks

### Task A — GGUF ingest (`gguf.py` + `tests/test_gguf.py`)

Implement Interface 1 + signatures. Tests: synthetic in-memory GGUF fixture
builder (valid bytes per the format notes) covering happy path, multi-shard,
unknown arch → `ModelError`, unknown ggml type → `ModelError`, truncated
file → `ModelError`. Also run `load_model` on ≥1 real GGUF from `~/models`
(report which + key metadata). Done: `python3 -m unittest tests.test_gguf -v`
passes from the repo root.

### Task B — placement model (`placement.py` + `tests/test_placement.py`)

Code against the model.json schema (Task A runs concurrently; do not wait
for it). Byte accounting from `tensors` (sum `n_bytes` by group/layer);
GPU-resident = `(L−k)·expert_bytes + attn + embd + other` (first k layers'
experts on CPU under `-ncmoe k`). KV bytes from head_count_kv, head_dim,
block_count, ctx, and the **exact ggml block sizes** for kv_type (from
ggml source, e.g. q8_0 = 34 B / 32 elems, q4_0 = 18 B / 32 elems incl. the
fp16 scale — NOT rounded 1 / 0.5 B/elem). Budget: GPU_resident + KV_vram +
margin ≤ VRAM cap, where KV_vram = KV_bytes, or 0 when `nkvo=True` (KV on
CPU; note it in the candidate record). **Cross-check `head_dim` against the
attention tensor shapes** (e.g. attn_k output dim / head_count_kv) using the
`dims` field — on mismatch raise `PlacementError` (fail loudly; a real
gemma4 file was observed with key_length=512 vs shapes implying 256).
**Dense models** (`expert_count` == 0 or no expert-group tensors) →
`PlacementError` ("not an MoE model"). Document assumptions: KV rows
assumed block-aligned (n_embd_k_gqa % blck == 0), single sequence
(`-np 1`), compute buffer folded into the margin. Shared experts (v0.1): do
NOT raise — `ffn_*_shexp` tensors are not covered by the -ncmoe/-cmoe
override (`LLM_FFN_EXPS_REGEX` matches routed `*_exps` only, verified
`common/common.h:1330`), so add shared_expert-group bytes to the
always-GPU-resident base for every k. Latent experts
(`expert_latent_length` not null) still raise `PlacementError`. Verify flag
semantics
against the llama.cpp source. Tests: synthetic model dicts; frontier
monotonicity; KV bytes sanity vs hand computation; nkvo excludes KV from
the VRAM budget; head_dim mismatch → PlacementError; dense → PlacementError;
margin handling; canonical flags. Done: unittest passes.

### Task C — bench protocol (`bench.py` + `tests/test_bench.py`)

Read the prior art first (paths above). Server lifecycle via subprocess
(health poll `/health`, fixed port, per-candidate stderr log file, kill on
stop, timeout → `BenchError`). Warmup discarded; N measured runs; cooldown
between requests; `ClockSampler` thread polling `nvidia-smi` (clocks.sm +
memory.used + `nvidia-smi -q -d PERFORMANCE` clock-event-reasons for
throttle) during each run. `parse_timings` from the llama-server completion
response `timings` (verify the shape in engine-comparison/bench.py or the
llama.cpp server source). Completion payload includes `"ignore_eos": true`
(uniform generation length across candidates — prior art does this).
`make_order`: pure function, strategies interleaved (A-B-A-B…) / sequential /
random(seed). **Prefill probe**: when `prefill_prompt` is passed to
`run_candidate`, after the warmup issue one long-prompt request
(`n_predict=1`) and emit a `phase="prefill"` record with `prefill_tps`
(server `prompt_per_second`) and `ttft_ms`. Tests: mocked subprocess +
urllib (monkeypatch stdlib); `parse_timings` fixture shaped like a real
response; `make_order` properties; cooldown honored with mocked clock;
server-start failure → `BenchError`; prefill probe record emitted when
`prefill_prompt` is set (and not when None); `ignore_eos` present in the
payload. No real server needed for unit tests. Done: unittest passes.

### Task D — report (`report.py` + `tests/test_report.py`)

Per Interface 3 + signatures + Pareto objectives above. `fmt_command`
produces a pasteable llama-server command line from the candidate's flags
plus base flags (`-m`, `--port`, `-c`, `-nkvo` when set). `write_report`
reads `port` and `nkvo` from the run header (default port 8181) for the
recommended command. `report.md` must contain: run metadata header (model
identity, engine commit, machine, objective labelled as a guess when
default, ctx, VRAM cap, nkvo, port), Pareto front table (prefill column =
probe value when present), dominated/excluded candidates with reasons
(including "no prefill probe" for the prefill objective), KV q4_0
quality-caveat labels, and the recommended pasteable llama-server command.
Tests: synthetic results.jsonl; dominance edge cases (ties, missing runs,
nulls, no-probe candidates under the prefill objective); report section
presence. Done: unittest passes.

## Integration (main agent, after A–D)

`cli.py` + `moe-pick` entry: argparse per the ARCHITECTURE CLI sketch
(plus `--prefill-file` for the long-prompt probe text, `--port`) →
`load_model` → `enumerate_candidates` → write run header (incl. port, nkvo,
engine commit via `git -C <llama.cpp> rev-parse HEAD`, machine snapshot via
hwprobe if available) → `make_order` → execute the plan as **battery
visits**: each plan entry is one `run_candidate` call (one server start,
warmup, optional prefill probe, N runs); the cli fills `order` on each
emitted record from the plan position → `write_report`. Then an end-to-end
smoke test.
