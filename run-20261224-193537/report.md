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
- Timestamp: 2026-12-24T19:35:54+0100

## Pareto front

Medians over phase="run" measures (warmup discarded, errored runs excluded); load_s from the phase="load" record; prefill t/s from the phase="prefill" long-prompt probe when present (labelled), else the run-record median.

| id | flags | decode t/s | ttft ms | prefill t/s | vram peak MB | load s | throttle |
|---|---|---|---|---|---|---|---|
| 103 | `-ngl 99 -ncmoe 34 -ub 1024 --cache-type-k q8_0 --cache-type-v q8_0` | 10.1005 | 2676.51 | 10.9226 (run median) | 6685 | 19.6088 | no |
| 104 | `-ngl 99 -ncmoe 34 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | 10.3671 | 2694.97 | 10.939 (run median) | 6789 | 25.631 | no |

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
| 34 | (no flags) | pruned infeasible (fits=false) |
| 35 | (no flags) | pruned infeasible (fits=false) |
| 36 | (no flags) | pruned infeasible (fits=false) |
| 37 | (no flags) | pruned infeasible (fits=false) |
| 38 | (no flags) | pruned infeasible (fits=false) |
| 39 | (no flags) | pruned infeasible (fits=false) |
| 40 | (no flags) | pruned infeasible (fits=false) |
| 41 | (no flags) | pruned infeasible (fits=false) |
| 42 | (no flags) | pruned infeasible (fits=false) |
| 43 | (no flags) | pruned infeasible (fits=false) |
| 44 | (no flags) | pruned infeasible (fits=false) |
| 45 | (no flags) | pruned infeasible (fits=false) |
| 46 | (no flags) | pruned infeasible (fits=false) |
| 47 | (no flags) | pruned infeasible (fits=false) |
| 48 | (no flags) | pruned infeasible (fits=false) |
| 49 | (no flags) | pruned infeasible (fits=false) |
| 50 | (no flags) | pruned infeasible (fits=false) |
| 51 | (no flags) | pruned infeasible (fits=false) |
| 52 | (no flags) | pruned infeasible (fits=false) |
| 53 | (no flags) | pruned infeasible (fits=false) |
| 54 | (no flags) | pruned infeasible (fits=false) |
| 55 | (no flags) | pruned infeasible (fits=false) |
| 56 | (no flags) | pruned infeasible (fits=false) |
| 57 | (no flags) | pruned infeasible (fits=false) |
| 58 | (no flags) | pruned infeasible (fits=false) |
| 59 | (no flags) | pruned infeasible (fits=false) |
| 60 | (no flags) | pruned infeasible (fits=false) |
| 61 | (no flags) | pruned infeasible (fits=false) |
| 62 | (no flags) | pruned infeasible (fits=false) |
| 63 | (no flags) | pruned infeasible (fits=false) |
| 64 | (no flags) | pruned infeasible (fits=false) |
| 65 | (no flags) | pruned infeasible (fits=false) |
| 66 | (no flags) | pruned infeasible (fits=false) |
| 67 | (no flags) | pruned infeasible (fits=false) |
| 68 | (no flags) | pruned infeasible (fits=false) |
| 69 | (no flags) | pruned infeasible (fits=false) |
| 70 | (no flags) | pruned infeasible (fits=false) |
| 71 | (no flags) | pruned infeasible (fits=false) |
| 72 | (no flags) | pruned infeasible (fits=false) |
| 73 | (no flags) | pruned infeasible (fits=false) |
| 74 | (no flags) | pruned infeasible (fits=false) |
| 75 | (no flags) | pruned infeasible (fits=false) |
| 76 | (no flags) | pruned infeasible (fits=false) |
| 77 | (no flags) | pruned infeasible (fits=false) |
| 78 | (no flags) | pruned infeasible (fits=false) |
| 79 | (no flags) | pruned infeasible (fits=false) |
| 80 | (no flags) | pruned infeasible (fits=false) |
| 81 | (no flags) | pruned infeasible (fits=false) |
| 82 | (no flags) | pruned infeasible (fits=false) |
| 83 | (no flags) | pruned infeasible (fits=false) |
| 84 | (no flags) | pruned infeasible (fits=false) |
| 85 | (no flags) | pruned infeasible (fits=false) |
| 86 | (no flags) | pruned infeasible (fits=false) |
| 87 | (no flags) | pruned infeasible (fits=false) |
| 88 | (no flags) | pruned infeasible (fits=false) |
| 89 | (no flags) | pruned infeasible (fits=false) |
| 90 | (no flags) | pruned infeasible (fits=false) |
| 91 | (no flags) | pruned infeasible (fits=false) |
| 92 | (no flags) | pruned infeasible (fits=false) |
| 93 | (no flags) | pruned infeasible (fits=false) |
| 94 | (no flags) | pruned infeasible (fits=false) |
| 95 | (no flags) | pruned infeasible (fits=false) |
| 96 | (no flags) | pruned infeasible (fits=false) |
| 97 | (no flags) | pruned infeasible (fits=false) |
| 98 | (no flags) | pruned infeasible (fits=false) |
| 99 | (no flags) | pruned infeasible (fits=false) |
| 100 | (no flags) | pruned infeasible (fits=false) |
| 101 | (no flags) | pruned infeasible (fits=false) |
| 102 | (no flags) | pruned infeasible (fits=false) |
| 105 | `-ngl 99 -ncmoe 34 -ub 4096 --cache-type-k q8_0 --cache-type-v q8_0` | dominated by id 104 |
| 106 | `-ngl 99 -ncmoe 35 -ub 1024 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 107 | `-ngl 99 -ncmoe 35 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 108 | `-ngl 99 -ncmoe 35 -ub 4096 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 109 | `-ngl 99 -ncmoe 36 -ub 1024 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 110 | `-ngl 99 -ncmoe 36 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 111 | `-ngl 99 -ncmoe 36 -ub 4096 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 112 | `-ngl 99 -ncmoe 37 -ub 1024 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 113 | `-ngl 99 -ncmoe 37 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 114 | `-ngl 99 -ncmoe 37 -ub 4096 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 115 | `-ngl 99 -ncmoe 38 -ub 1024 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 116 | `-ngl 99 -ncmoe 38 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 117 | `-ngl 99 -ncmoe 38 -ub 4096 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 118 | `-ngl 99 -ncmoe 39 -ub 1024 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 119 | `-ngl 99 -ncmoe 39 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 120 | `-ngl 99 -ncmoe 39 -ub 4096 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 121 | `-ngl 99 -cmoe -ub 1024 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 122 | `-ngl 99 -cmoe -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 123 | `-ngl 99 -cmoe -ub 4096 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |


## Recommended command

Candidate 104 — best on objective `decode` among the Pareto front (port 8181).

```bash
/home/rssndr/projects/llama.cpp/build/bin/llama-server -m /home/rssndr/models/Tiel-Coder-35B-A3B-UD-Q4_K_XL.gguf --port 8181 -c 32764 -ngl 99 -ncmoe 34 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0
```


