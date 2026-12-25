#!/usr/bin/env python3
"""Warmup A/B: does warmup LENGTH matter for run-1 coldness?

Same Sage config (k=32, mirrors the picker demo), three regimes:
  W8     = 1 warmup x 8 tokens    (what the v2 scout used -> cold run1)
  W256   = 1 warmup x 256 tokens  (what the picker does -> tight runs?)
  W2x256 = 2 warmups x 256 tokens
3 measured runs each, n_predict=256, cooldown 5s.
"""
import json
import os
import sys
import time

for var in ("LD_LIBRARY_PATH", "LD_PRELOAD"):
    os.environ.pop(var, None)

sys.path.insert(0, "/home/rssndr/projects/bench/moe-picker/src")
from moe_pick.bench import Server, parse_timings, BENCH_PROMPT

SAGE = "/home/rssndr/models/Sage-A1.5-Q4_K_M.gguf"
PORT = 8195
FLAGS = ["-ngl", "99", "-ncmoe", "32", "-ub", "2048", "-ctk", "q8_0",
         "-ctv", "q8_0", "-fa", "on", "-b", "4096", "--no-mmap",
         "-c", "32768", "-np", "1"]
REGIMES = [("W8", [8]), ("W256", [256]), ("W2x256", [256, 256])]


def log(**f):
    print(json.dumps({"ts": time.strftime("%H:%M:%S"), **f}), flush=True)


def main():
    for name, warmups in REGIMES:
        server = Server("/usr/sbin", SAGE, port=PORT, base_flags=[])
        try:
            load_s = server.start(FLAGS, f"/tmp/warmup-ab-{name}.log")
            log(regime=name, event="loaded", load_s=round(load_s, 1))
            for w in warmups:
                server.complete(BENCH_PROMPT, n_predict=w, timeout_s=300)
                time.sleep(5)
            runs = []
            for i in range(3):
                if i:
                    time.sleep(5)
                resp = server.complete(BENCH_PROMPT, n_predict=256, timeout_s=300)
                t = parse_timings(resp)
                runs.append(round(t["predicted_per_second"], 2))
            log(regime=name, runs=runs,
                spread=round(max(runs) - min(runs), 2),
                run1_vs_run3=round(100 * (runs[2] - runs[0]) / runs[2], 1))
        except Exception as e:
            log(regime=name, event="ERROR", error=str(e)[:200])
        finally:
            server.stop()
            time.sleep(3)


if __name__ == "__main__":
    main()