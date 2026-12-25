#!/usr/bin/env python3
"""v2 scout: MTP spec decoding on the RELEASE (distro) binary with Sage.

All prior spec tests ran on the Debug projects build (7-9 t/s regime) —
this re-tests on /usr/sbin/llama-server (the user's real driver, ~33 t/s).

Configs:
  U* = user's exact sage() flags (-c 262144, --no-mmap) — does it even
       load on this binary, and where does KV land?
  C* = same at -c 32768 (VRAM-safe).
Each with baseline / spec draft-mtp n-max 3 (cpu-moe) / n-max 1 (cpu-moe) /
n-max 3 (draft on GPU).
"""
import json
import os
import sys
import time

# strip Vibe Desktop's bundled libs so the distro binary links correctly
for var in ("LD_LIBRARY_PATH", "LD_PRELOAD"):
    os.environ.pop(var, None)

sys.path.insert(0, "/home/rssndr/projects/bench/moe-picker/src")
from moe_pick.bench import Server, parse_timings, BenchError, BENCH_PROMPT

ENGINE = "/usr/sbin"  # dir -> /usr/sbin/llama-server
SAGE = "/home/rssndr/models/Sage-A1.5-Q4_K_M.gguf"
PORT = 8196
N_PREDICT = 256
RUNS = 3

USER_BASE = ["-ngl", "999", "-ncmoe", "38", "--no-mmap", "-np", "1",
             "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "-b", "4096",
             "-ub", "2048"]
SPEC3_CPU = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
             "--spec-draft-cpu-moe"]
SPEC1_CPU = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1",
             "--spec-draft-cpu-moe"]
SPEC3_GPU = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]

VARIANTS = [
    ("U0-user-c262k-baseline", USER_BASE + ["-c", "262144"]),
    ("U1-user-c262k-spec3cpu", USER_BASE + ["-c", "262144"] + SPEC3_CPU),
    ("U2-user-c262k-spec3gpu", USER_BASE + ["-c", "262144"] + SPEC3_GPU),
    ("C0-c32k-baseline", USER_BASE + ["-c", "32768"]),
    ("C1-c32k-spec3cpu", USER_BASE + ["-c", "32768"] + SPEC3_CPU),
    ("C2-c32k-spec1cpu", USER_BASE + ["-c", "32768"] + SPEC1_CPU),
    ("C3-c32k-spec3gpu", USER_BASE + ["-c", "32768"] + SPEC3_GPU),
]


def log(**fields):
    print(json.dumps({"ts": time.strftime("%H:%M:%S"), **fields}), flush=True)


def main():
    os.makedirs("/tmp/moe-spec2", exist_ok=True)
    for name, flags in VARIANTS:
        server = Server(ENGINE, SAGE, port=PORT, base_flags=[])
        try:
            load_s = server.start(flags, f"/tmp/moe-spec2/{name}.log")
            log(exp=name, event="loaded", load_s=round(load_s, 1))
            server.complete(BENCH_PROMPT, n_predict=8, timeout_s=120)  # warmup
            for i in range(RUNS):
                if i:
                    time.sleep(5)
                t0 = time.monotonic()
                resp = server.complete(BENCH_PROMPT, n_predict=N_PREDICT,
                                       timeout_s=600)
                wall = time.monotonic() - t0
                t = parse_timings(resp)
                dn, da = t.get("draft_n"), t.get("draft_n_accepted")
                log(exp=name, run=i + 1,
                    decode_tps=round(t["predicted_per_second"], 2),
                    predicted_n=t.get("predicted_n"),
                    draft_n=dn, draft_accepted=da,
                    accept_rate=(round(da / dn, 3) if dn else None),
                    prompt_n=t.get("prompt_n"),
                    wall_s=round(wall, 1))
        except BenchError as e:
            log(exp=name, event="FAILED", error=str(e)[:300])
        except Exception as e:
            log(exp=name, event="ERROR", error=f"{type(e).__name__}: {e}"[:300])
        finally:
            server.stop()
            time.sleep(3)


if __name__ == "__main__":
    main()