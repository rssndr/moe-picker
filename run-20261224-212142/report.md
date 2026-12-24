# moe-picker report

## Run metadata

- Model: `/home/rssndr/models/Tiel-Coder-35B-A3B-UD-Q4_K_XL.gguf` (architecture: `qwen35moe`)
- Model identity: `{"algo": "sha256", "shard_sha256": ["9286a94c453c6a40ad51982c3dc88df4bba32fee9efad06e4588c83c059cf17c"], "combined_sha256": "9ff8aaacab35ca71fe7262cafe4c55e3f91e95075574a6ca803ade9dff5d7f2b"}`
- Engine: `/home/rssndr/projects/llama.cpp/build/bin/llama-server` (commit `80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7`)
- Machine: `{"hwprobe": {"ram_mb": 31775, "ram_kind": null, "gpus": [{"vendor": "Nvidia", "model": "NVIDIA GeForce RTX 3070 Ti Laptop GPU", "vram_mb": 8192, "shared": false, "state": "Ok", "primary": true}, {"vendor": "Intel", "model": "Intel Corporation Alder Lake-P GT2 [Iris Xe Graphics]", "vram_mb": null, "shared": true, "state": "Ok", "primary": false}], "unified_memory": false, "metal_max_working_set_mb": null}}`
- Objective: decode (default — **guess**: v0 default, not derived from real usage)
- Context (-c): 32764
- VRAM cap: 7750 MB
- KV offload (-nkvo): false
- Port: 8181
- Runs: 3, cooldown: 10.0 s
- Timestamp: 2026-12-24T21:21:57+0100

## Pareto front

Medians over phase="run" measures (warmup discarded, errored runs excluded); load_s from the phase="load" record; prefill t/s from the phase="prefill" long-prompt probe when present (labelled), else the run-record median.

| id | flags | decode t/s | ttft ms | prefill t/s | vram peak MB | load s | throttle |
|---|---|---|---|---|---|---|---|
| 35 | `-ngl 99 -ncmoe 34 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | 9.77015 | 2769.4 | 10.7009 (run median) | 6789 | 14.0526 | no |
| 37 | `-ngl 99 -ncmoe 36 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | 9.41173 | 2873.77 | 10.351 (run median) | 5861 | 14.5519 | no |
| 38 | `-ngl 99 -ncmoe 37 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | 9.24126 | 2917.57 | 10.2807 (run median) | 5397 | 11.0434 | no |
| 40 | `-ngl 99 -ncmoe 39 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | 8.56946 | 3053.24 | 9.58251 (run median) | 4437 | 11.5511 | no |

⚠ KV=q4_0 candidates carry a quality caveat: KV-cache quantization is not quality-neutral and may degrade output quality.

## Dominated / excluded candidates

| id | flags | reason |
|---|---|---|
| 1 | (no flags) | pruned infeasible (fits=false) |
| 2 | (no flags) | pruned infeasible (fits=false) |
| 3 | (no flags) | pruned infeasible (fits=false) |
| 4 | (no flags) | pruned infeasible (fits=false) |
| 5 | (no flags) | pruned infeasible (fits=false) |
| 6 | (no flags) | pruned infeasible (fits=false) |
| 7 | (no flags) | pruned infeasible (fits=false) |
| 8 | (no flags) | pruned infeasible (fits=false) |
| 9 | (no flags) | pruned infeasible (fits=false) |
| 10 | (no flags) | pruned infeasible (fits=false) |
| 11 | (no flags) | pruned infeasible (fits=false) |
| 12 | (no flags) | pruned infeasible (fits=false) |
| 13 | (no flags) | pruned infeasible (fits=false) |
| 14 | (no flags) | pruned infeasible (fits=false) |
| 15 | (no flags) | pruned infeasible (fits=false) |
| 16 | (no flags) | pruned infeasible (fits=false) |
| 17 | (no flags) | pruned infeasible (fits=false) |
| 18 | (no flags) | pruned infeasible (fits=false) |
| 19 | (no flags) | pruned infeasible (fits=false) |
| 20 | (no flags) | pruned infeasible (fits=false) |
| 21 | (no flags) | pruned infeasible (fits=false) |
| 22 | (no flags) | pruned infeasible (fits=false) |
| 23 | (no flags) | pruned infeasible (fits=false) |
| 24 | (no flags) | pruned infeasible (fits=false) |
| 25 | (no flags) | pruned infeasible (fits=false) |
| 26 | (no flags) | pruned infeasible (fits=false) |
| 27 | (no flags) | pruned infeasible (fits=false) |
| 28 | (no flags) | pruned infeasible (fits=false) |
| 29 | (no flags) | pruned infeasible (fits=false) |
| 30 | (no flags) | pruned infeasible (fits=false) |
| 31 | (no flags) | pruned infeasible (fits=false) |
| 32 | (no flags) | pruned infeasible (fits=false) |
| 33 | (no flags) | pruned infeasible (fits=false) |
| 34 | `-ngl 99 -ncmoe 33 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | dominated by id 35 |
| 36 | `-ngl 99 -ncmoe 35 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | dominated by id 37, 38 |
| 39 | `-ngl 99 -ncmoe 38 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | dominated by id 40 |
| 41 | `-ngl 99 -cmoe -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |


## Recommended command

Candidate 35 — best on objective `decode` among the Pareto front (port 8181).

```bash
/home/rssndr/projects/llama.cpp/build/bin/llama-server -m /home/rssndr/models/Tiel-Coder-35B-A3B-UD-Q4_K_XL.gguf --port 8181 -c 32764 -ngl 99 -ncmoe 34 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0
```


