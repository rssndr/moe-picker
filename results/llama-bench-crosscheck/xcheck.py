#!/usr/bin/env python3
"""Cross-check: server /completion timings vs llama-bench tg, same configs.

For k in {34, 36, 38} (Tiel-Coder-35B-A3B, ub 2048, ctx 32764, q8_0 KV,
-t 12 pinned on both sides):
  1. start distro llama-server, measure decode t/s via /completion
     (timings.predicted_per_second — exactly what moe-picker records),
  2. run distro llama-bench with -p <prompt_n> -n 256 -r 3, parse tg t/s.
Back-to-back so ambient load affects both equally.
"""
import json
import subprocess
import time
import urllib.request

MODEL = "/home/rssndr/models/Tiel-Coder-35B-A3B-UD-Q4_K_XL.gguf"
SERVER = "/usr/sbin/llama-server"
BENCH = "/usr/sbin/llama-bench"
PORT = 8191
CTX = 32764
N_PREDICT = 256
THREADS = "12"
KS = [34, 36, 38]
PROMPT = ("The quick brown fox jumps over the lazy dog. " * 3 +
          "Explain MoE offloading in one paragraph.")


def sh(args):
    return subprocess.run(["env", "-u", "LD_LIBRARY_PATH", "-u", "LD_PRELOAD"] + args,
                          capture_output=True, text=True, timeout=600)


def wait_health(timeout_s=120):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def complete(n_predict):
    body = json.dumps({"prompt": PROMPT, "n_predict": n_predict,
                       "cache_prompt": False, "temperature": 0,
                       "ignore_eos": True}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def server_measure(k):
    flags = ["-ngl", "99", "-ncmoe", str(k), "-ub", "2048", "-b", "2048",
             "-ctk", "q8_0", "-ctv", "q8_0", "-t", THREADS]
    log = open(f"/tmp/xcheck-server-k{k}.log", "w")
    proc = subprocess.Popen(["env", "-u", "LD_LIBRARY_PATH", "-u", "LD_PRELOAD",
                             SERVER, "-m", MODEL, "--port", str(PORT),
                             "-c", str(CTX), "-np", "1"] + flags,
                            stdout=log, stderr=subprocess.STDOUT)
    try:
        if not wait_health():
            return {"k": k, "error": "server did not become healthy"}
        complete(8)  # warmup
        runs = []
        prompt_n = None
        for _ in range(3):
            resp = complete(N_PREDICT)
            t = resp["timings"]
            runs.append(t["predicted_per_second"])
            prompt_n = t["prompt_n"]
            time.sleep(2)
        runs.sort()
        return {"k": k, "server_decode_tps_median": runs[1], "runs": runs,
                "prompt_n": prompt_n}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        time.sleep(2)


def bench_measure(k, prompt_n):
    flags = ["-ngl", "99", "-ncmoe", str(k), "-ub", "2048", "-b", "2048",
             "-ctk", "q8_0", "-ctv", "q8_0", "-t", THREADS,
             "-p", str(prompt_n), "-n", str(N_PREDICT), "-r", "3"]
    r = sh([BENCH, "-m", MODEL] + flags)
    out = r.stdout + r.stderr
    with open(f"/tmp/xcheck-bench-k{k}.log", "w") as f:
        f.write(out)
    tg = None
    for line in out.splitlines():
        if f"tg{N_PREDICT}" in line and "|" in line:
            cells = [c.strip() for c in line.split("|") if c.strip()]
            try:
                tg = float(cells[-1].replace(",", "").split()[0])
            except (ValueError, IndexError):
                pass
    return {"k": k, "bench_tg_tps": tg}


def main():
    results = []
    for k in KS:
        s = server_measure(k)
        print(f"[server] k={k}: {s}", flush=True)
        if "error" in s:
            results.append(s)
            continue
        b = bench_measure(k, s["prompt_n"])
        print(f"[bench ] k={k}: {b}", flush=True)
        results.append({**s, **b})
    with open("/tmp/xcheck-results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n=== SUMMARY ===")
    for r in results:
        if "bench_tg_tps" in r and r.get("bench_tg_tps"):
            ratio = r["server_decode_tps_median"] / r["bench_tg_tps"]
            print(f"k={r['k']}: server {r['server_decode_tps_median']:.2f} t/s vs "
                  f"llama-bench tg {r['bench_tg_tps']:.2f} t/s "
                  f"(server/bench = {ratio:.3f})")
        else:
            print(f"k={r.get('k')}: {r}")


if __name__ == "__main__":
    main()