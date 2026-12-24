# V0-BUILD.md — v0 build plan & module interfaces

Build contract for v0. Spec: `ARCHITECTURE.md` (see Phasing). This doc defines
the interfaces that four parallel coding tasks (A–D) implement against; the
integrating agent writes `cli.py` afterwards.

## v0 scope (from ARCHITECTURE.md phasing)

- ncmoe × ub × KV frontier enumeration (analytic pruning before any model load)
- benchmark protocol: warmup discarded, N runs, cooldown, clock sampling,
  **interleaved candidate ordering**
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
  (2-shard MoE) and `/home/rssndr/models/*.gguf` (single-file models).
- **Verified pre-v0 (llama.cpp `common/arg.cpp`):** `--cache-ram N` is the
  server *prompt* cache, NOT KV spill; the KV-to-CPU lever is
  `-nkvo`/`--no-kv-offload` (bool, all-or-nothing). `-ncmoe N` keeps the
  first N layers' MoE weights on CPU (so GPU-resident expert bytes shrink
  as N grows). KV quant sizes use exact ggml block sizes incl. the fp16
  scale (q8_0 = 34 B / 32 elems, q4_0 = 18 B / 32 elems), not rounded
  bytes/elem.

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
     "ggml_type": "iq4_xs", "ggml_type_id": 21, "nelements": 123,
     "n_bytes": 456, "shard": 0}
  ]
}
```

- `group` ∈ `{"embd","attn","expert","shared_expert","other"}`; `layer` =
  block index or null.
- Missing optional keys (e.g. `expert_latent_length`) → null, not absent.
- Unknown architecture / ggml type / unclassifiable tensor name →
  `ModelError`.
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
  embd + other` (first k layers' experts on CPU under `-ncmoe k`).

## Interface 3 — results.jsonl records (Task C writes; Task D reads)

Run header (written once by cli):

```json
{"kind": "run", "ts": "iso8601",
 "model": {"path": "...", "identity": {"...": "..."}, "architecture": "..."},
 "engine": {"bin": "...", "commit": "..."},
 "machine": {"hwprobe": {"...": "..."} },
 "objective": "decode", "ctx": 32764, "vram_cap_mb": 7750, "nkvo": false,
 "runs": 3, "cooldown_s": 20, "ub_grid": [1024, 2048, 4096], "kv_grid": ["q8_0"]}
```

Candidate record: `{"kind": "candidate", ...same fields as Interface 2...}`.

Measure record:

```json
{"kind": "measure", "candidate_id": 1, "order": 3,
 "phase": "load|warmup|run", "run": 2,
 "ttft_ms": 840.0, "decode_tps": 28.9, "prefill_tps": 410.0, "load_s": 41.2,
 "vram_peak_mb": 7412, "clock_avg_mhz": 1305.0, "throttle": false,
 "error": null}
```

- `phase "load"`: emitted once per candidate server start, carries `load_s`.
- `order` = position in the executed plan (interleaving evidence).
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
- `run_candidate(server: Server, candidate: dict, *, runs: int, cooldown_s: float, clock_sampler=None) -> list[dict]` — load + warmup + N run records

`report.py` (D):
- `class ReportError(Exception)`
- `load_results(path: str) -> dict` — `{"run": header, "candidates": {id: rec}, "measures": [...]}`
- `pareto_front(candidates: dict, measures: list[dict], objective: str) -> list[int]`
- `fmt_command(candidate: dict, *, model_path: str, engine_bin: str, port: int, ctx: int, nkvo: bool = False) -> str`
- `write_report(results_path: str, out_md: str, objective: str) -> list[int]`

## Pareto objectives (Task D)

Per candidate, aggregate `phase=="run"` measures by **median** (decode_tps,
ttft_ms, prefill_tps, vram_peak_mb); `load_s` from the `phase=="load"`
record. Metric directions per objective:

- `decode`: max decode_tps, min vram_peak_mb
- `balanced`: max decode_tps, min ttft_ms, min vram_peak_mb
- `prefill`: max prefill_tps, min ttft_ms, min vram_peak_mb
- `load`: min load_s, min vram_peak_mb, max decode_tps

Dominance: A dominates B iff no worse on every metric and strictly better on
≥1. Front = non-dominated candidates with ≥1 successful run; all others
listed with a reason (dominated / no successful runs / pruned infeasible).
KV=q4_0 candidates carry a quality-caveat label in the report. The default
objective is labelled as a guess.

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
- `n_bytes = ceil(nelements / type_block_size) * type_bytes` — type table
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
CPU). v0: raise `PlacementError` on shared experts
(`expert_shared_feed_forward_length` > 0) or latent experts
(`expert_latent_length` not null) — fail loudly per spec. Verify flag
semantics against the llama.cpp source. Tests: synthetic model dicts;
frontier monotonicity (GPU-resident bytes non-increasing as ncmoe k grows;
if k fits then k+1 fits); KV bytes sanity vs hand computation; nkvo
excludes KV from the VRAM budget; margin handling; canonical flags. Done:
unittest passes.

### Task C — bench protocol (`bench.py` + `tests/test_bench.py`)

Read the prior art first (paths above). Server lifecycle via subprocess
(health poll `/health`, fixed port, per-candidate stderr log file, kill on
stop, timeout → `BenchError`). Warmup discarded; N measured runs; cooldown
between runs; `ClockSampler` thread polling `nvidia-smi` (clocks.sm +
memory.used + `nvidia-smi -q -d PERFORMANCE` clock-event-reasons for
throttle) during each run. `parse_timings` from the llama-server completion
response `timings` (verify the shape in engine-comparison/bench.py or the
llama.cpp server source). `make_order`: pure function, strategies
interleaved (A-B-A-B…) / sequential / random(seed). Tests: mocked
subprocess + urllib (monkeypatch stdlib); `parse_timings` fixture shaped
like a real response; `make_order` properties (each id appears exactly
`rounds` times; interleaved minimizes adjacent repeats); cooldown honored
with mocked clock; server-start failure → `BenchError`. No real server
needed for unit tests. Done: unittest passes.

### Task D — report (`report.py` + `tests/test_report.py`)

Per Interface 3 + signatures + Pareto objectives above. `fmt_command`
produces a pasteable llama-server command line from the candidate's flags
plus base flags (`-m`, `--port`, `-c`, `-nkvo` when set). `report.md` must
contain: run metadata header (model identity, engine commit, machine,
objective labelled as a guess when default), Pareto front table, dominated/
excluded candidates with reasons, KV q4_0 quality-caveat labels, and the
recommended pasteable llama-server command. Tests: synthetic
results.jsonl; dominance edge cases (ties, missing runs, nulls); report
section presence. Done: unittest passes.

## Integration (main agent, after A–D)

`cli.py` + `moe-pick` entry: argparse per the ARCHITECTURE CLI sketch →
`load_model` → `enumerate_candidates` → write run header → `make_order` →
execute plan (`Server` + `run_candidate` per step, cooldown) →
`write_report`. Then an end-to-end smoke test.
