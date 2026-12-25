# moe-picker report

## Run metadata

- Model: `/home/rssndr/models/Sage-A1.5-Q4_K_M.gguf` (architecture: `qwen35moe`)
- Model identity: `{"algo": "sha256", "shard_sha256": ["a64fe0bbf936db3eb54f66f142c2b2eee569ade83673649f549a21daef8ca395"], "combined_sha256": "9f470340516f10623dd97dee29c908b177935dc611595adef6cc2e0200ce3550"}`
- Engine: `/usr/sbin/llama-server` (commit `None`)
- Machine: `{"loadavg": [1.67, 1.65, 1.29], "hwprobe": {"ram_mb": 31775, "ram_kind": null, "gpus": [{"vendor": "Nvidia", "model": "NVIDIA GeForce RTX 3070 Ti Laptop GPU", "vram_mb": 8192, "shared": false, "state": "Ok", "primary": true}, {"vendor": "Intel", "model": "Intel Corporation Alder Lake-P GT2 [Iris Xe Graphics]", "vram_mb": null, "shared": true, "state": "Ok", "primary": false}], "unified_memory": false, "metal_max_working_set_mb": null}}`
- Objective: decode (default — **guess**: v0 default, not derived from real usage)
- Context (-c): 32768
- VRAM cap: 7750 MB
- KV offload (-nkvo): false
- Port: 8181
- Runs: 3, cooldown: 5.0 s
- Timestamp: 2026-12-25T15:43:37+0100

## Pareto front

Medians over phase="run" measures (warmup discarded, errored runs excluded); load_s from the phase="load" record; prefill t/s from the phase="prefill" long-prompt probe when present (labelled), else the run-record median.

| id | flags | decode t/s | vs ceiling | ttft ms | prefill t/s | vram peak MB | load s | throttle |
|---|---|---|---|---|---|---|---|---|
| 65 | `-ngl 99 -ncmoe 32 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | 41.1206 | — | 328.922 | 94.9378 (run median) | 6928 | 19.5854 | no |
| 66 | `-ngl 99 -ncmoe 32 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-cpu-moe` ⚡ draft acc 87% (measured) | 49.4797 | — | 355.081 | 88.9991 (run median) | 7532 | 15.0539 | no |
| 67 | `-ngl 99 -ncmoe 33 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | 39.973 | — | 345.853 | 90.1209 (run median) | 6496 | 8.0285 | no |
| 68 | `-ngl 99 -ncmoe 33 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-cpu-moe` ⚡ draft acc 87% (measured) | 49.3649 | — | 349.853 | 89.8773 (run median) | 7100 | 3.56197 | no |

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
| 69 | `-ngl 99 -ncmoe 34 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 70 | `-ngl 99 -ncmoe 34 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-cpu-moe` | no successful runs |
| 71 | `-ngl 99 -ncmoe 35 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 72 | `-ngl 99 -ncmoe 35 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-cpu-moe` | no successful runs |
| 73 | `-ngl 99 -ncmoe 36 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 74 | `-ngl 99 -ncmoe 36 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-cpu-moe` | no successful runs |
| 75 | `-ngl 99 -ncmoe 37 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 76 | `-ngl 99 -ncmoe 37 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-cpu-moe` | no successful runs |
| 77 | `-ngl 99 -ncmoe 38 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 78 | `-ngl 99 -ncmoe 38 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-cpu-moe` | no successful runs |
| 79 | `-ngl 99 -ncmoe 39 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 80 | `-ngl 99 -ncmoe 39 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-cpu-moe` | no successful runs |
| 81 | `-ngl 99 -ncmoe 40 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 82 | `-ngl 99 -ncmoe 40 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-cpu-moe` | no successful runs |
| 83 | `-ngl 99 -cmoe -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0` | no successful runs |
| 84 | `-ngl 99 -cmoe -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-cpu-moe` | no successful runs |


Measured spec speedups (same k/ub/kv pairs; a predictive spec ceiling is deliberately not modeled — see NOTES.md):
- candidate 66 (mtp3cpu) vs 65 (off, same k/ub/kv): +20% decode t/s (measured)
- candidate 68 (mtp3cpu) vs 67 (off, same k/ub/kv): +23% decode t/s (measured)

## Recommended command

Candidate 66 — best on objective `decode` among the Pareto front (port 8181).

```bash
/usr/sbin/llama-server -m /home/rssndr/models/Sage-A1.5-Q4_K_M.gguf --port 8181 -c 32768 -ngl 99 -ncmoe 32 -ub 2048 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-cpu-moe
```


## Ceiling verdict

No ceiling data for the recommended candidate — pass `--bw-ram`/`--bw-vram` (hwprobe reports no RAM bandwidth on this machine) or `--calibrate-bandwidth`.

