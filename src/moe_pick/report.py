"""Analysis: Pareto front, report.md, recommended command. Task D — see V0-BUILD.md."""

import json
import shlex
import statistics

DEFAULT_OBJECTIVE = "decode"
DEFAULT_PORT = 8181  # matches bench.Server's default port

# Metric directions per objective (V0-BUILD.md "Pareto objectives").
# Each entry is (stat name, "max" | "min").
OBJECTIVES = {
    "decode": [("decode_tps", "max"), ("vram_peak_mb", "min")],
    "balanced": [("decode_tps", "max"), ("ttft_ms", "min"), ("vram_peak_mb", "min")],
    "prefill": [("prefill_tps", "max"), ("ttft_ms", "min"), ("vram_peak_mb", "min")],
    "load": [("load_s", "min"), ("vram_peak_mb", "min"), ("decode_tps", "max")],
}

# Metrics aggregated as medians over phase=="run" measures (V0-BUILD.md).
MEDIAN_METRICS = ("decode_tps", "ttft_ms", "prefill_tps", "vram_peak_mb")


class ReportError(Exception):
    """Raised on malformed results files."""


def load_results(path: str) -> dict:
    """Parse results.jsonl into {"run": header, "candidates": {id: rec}, "measures": [...]}.

    Raises ReportError on an unreadable file, a malformed JSON line, a record
    that is not a JSON object, an unknown record kind, a missing or duplicated
    run header, a candidate record without 'id' / with a duplicate id, or a
    measure record without 'candidate_id' / 'phase'. Blank lines are skipped.
    """
    run = None
    candidates = {}
    measures = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
    except OSError as exc:
        raise ReportError(f"cannot read results file {path!r}: {exc}") from exc
    for lineno, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReportError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(rec, dict):
            raise ReportError(
                f"{path}:{lineno}: record must be a JSON object, got {type(rec).__name__}")
        kind = rec.get("kind")
        if kind == "run":
            if run is not None:
                raise ReportError(f"{path}:{lineno}: duplicate run header (kind='run')")
            run = rec
        elif kind == "candidate":
            if "id" not in rec:
                raise ReportError(f"{path}:{lineno}: candidate record missing 'id'")
            cid = rec["id"]
            if cid in candidates:
                raise ReportError(f"{path}:{lineno}: duplicate candidate id {cid!r}")
            candidates[cid] = rec
        elif kind == "measure":
            if "candidate_id" not in rec:
                raise ReportError(f"{path}:{lineno}: measure record missing 'candidate_id'")
            if "phase" not in rec:
                raise ReportError(f"{path}:{lineno}: measure record missing 'phase'")
            measures.append(rec)
        else:
            raise ReportError(f"{path}:{lineno}: unknown record kind {kind!r}")
    if run is None:
        raise ReportError(f"{path}: no run header record (kind='run') found")
    return {"run": run, "candidates": candidates, "measures": measures}


def _median(values):
    """Median of the non-null values; None when every sample is null."""
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None


def _candidate_stats(cid, measures):
    """Aggregate one candidate's measures per V0-BUILD.md.

    Medians over phase=="run" measures without error (null samples skipped,
    warmup discarded); load_s from the first phase=="load" record without
    error. Also reports whether any successful run throttled and how many
    successful runs there were.
    """
    runs = [m for m in measures
            if m.get("candidate_id") == cid and m.get("phase") == "run" and not m.get("error")]
    loads = [m for m in measures
             if m.get("candidate_id") == cid and m.get("phase") == "load" and not m.get("error")]
    stats = {name: _median([m.get(name) for m in runs]) for name in MEDIAN_METRICS}
    stats["load_s"] = loads[0].get("load_s") if loads else None
    stats["throttle"] = any(m.get("throttle") for m in runs)
    stats["n_runs"] = len(runs)
    return stats


def _dominates(a, b, metrics):
    """True iff a is no worse than b on every metric and strictly better on >=1."""
    strictly_better = False
    for name, direction in metrics:
        av, bv = a[name], b[name]
        if direction == "max":
            if av < bv:
                return False
            if av > bv:
                strictly_better = True
        else:  # "min"
            if av > bv:
                return False
            if av < bv:
                strictly_better = True
    return strictly_better


def _eligible_ids(candidates, stats, metrics):
    """Candidates that can appear on the front.

    Requires fits=true, >=1 successful run, and every objective metric
    non-null after median aggregation (a metric that is null in every
    successful run makes the candidate ineligible — reported as
    "missing metrics", since dominance cannot be evaluated honestly).
    """
    return [cid for cid, cand in candidates.items()
            if cand.get("fits") and stats[cid]["n_runs"] > 0
            and all(stats[cid][name] is not None for name, _ in metrics)]


def _compute_front(stats, eligible, metrics):
    return sorted(cid for cid in eligible
                  if not any(o != cid and _dominates(stats[o], stats[cid], metrics)
                             for o in eligible))


def pareto_front(candidates: dict, measures: list[dict], objective: str) -> list[int]:
    """Non-dominated candidate ids per the objective definitions in V0-BUILD.md.

    Per candidate: medians over phase=="run" measures without error, load_s
    from the phase=="load" record. Front = eligible candidates (fits=true,
    >=1 successful run, all objective metrics non-null) not dominated by any
    other eligible candidate. Returns sorted ids. Raises ReportError on an
    unknown objective.
    """
    if objective not in OBJECTIVES:
        raise ReportError(f"unknown objective {objective!r}; expected one of {sorted(OBJECTIVES)}")
    metrics = OBJECTIVES[objective]
    stats = {cid: _candidate_stats(cid, measures) for cid in candidates}
    return _compute_front(stats, _eligible_ids(candidates, stats, metrics), metrics)


def fmt_command(candidate: dict, *, model_path: str, engine_bin: str,
                port: int, ctx: int, cache_ram_mb: int = 0) -> str:
    """Pasteable llama-server command line for a candidate.

    Base flags (-m, --port, -c, --cache-ram when >0) plus the candidate's own
    flags; arguments are shell-quoted via shlex so the result can be pasted
    into a shell as-is.
    """
    argv = [engine_bin, "-m", model_path, "--port", str(port), "-c", str(ctx)]
    argv.extend(candidate.get("flags") or [])
    if cache_ram_mb and cache_ram_mb > 0:
        argv.extend(["--cache-ram", str(cache_ram_mb)])
    return shlex.join(argv)


def _fmt_num(value):
    return "—" if value is None else f"{value:g}"


def _flags_cell(candidate):
    flags = [str(f) for f in (candidate.get("flags") or [])]
    cell = f"`{' '.join(flags)}`" if flags else "(no flags)"
    if candidate.get("kv") == "q4_0":
        cell += " ⚠ KV=q4_0 quality caveat"
    return cell


def _objective_label(objective):
    if objective == DEFAULT_OBJECTIVE:
        return f"{objective} (default — **guess**: v0 default, not derived from real usage)"
    return objective


def _exclusion_reason(cid, candidates, stats, eligible, metrics):
    cand = candidates[cid]
    s = stats[cid]
    if not cand.get("fits"):
        return "pruned infeasible (fits=false)"
    if s["n_runs"] == 0:
        return "no successful runs"
    missing = [name for name, _ in metrics if s[name] is None]
    if missing:
        return f"missing metrics (null): {', '.join(missing)}"
    dominators = [str(o) for o in eligible if o != cid and _dominates(stats[o], s, metrics)]
    return f"dominated by id {', '.join(dominators)}"


def _recommendation_key(s, metrics):
    """Sort key: best (lowest) first, following the objective's metric order."""
    return tuple(-s[name] if direction == "max" else s[name] for name, direction in metrics)


def write_report(results_path: str, out_md: str, objective: str) -> list[int]:
    """Write report.md; return the Pareto front candidate ids.

    Report sections: run metadata header (model identity incl. shards, engine
    bin+commit, machine snapshot, objective labelled as a guess when it is the
    default decode objective, ctx, VRAM cap, cache_ram), Pareto front table,
    dominated/excluded candidates with reasons, KV=q4_0 quality-caveat labels,
    and the recommended pasteable llama-server command.
    """
    data = load_results(results_path)
    run, candidates, measures = data["run"], data["candidates"], data["measures"]
    front = pareto_front(candidates, measures, objective)
    metrics = OBJECTIVES[objective]
    stats = {cid: _candidate_stats(cid, measures) for cid in candidates}
    eligible = _eligible_ids(candidates, stats, metrics)

    model = run.get("model") or {}
    engine = run.get("engine") or {}
    identity = model.get("identity") or {}

    L = ["# moe-picker report", "", "## Run metadata", ""]
    L.append(f"- Model: `{model.get('path')}` (architecture: `{model.get('architecture')}`)")
    shards = model.get("shards") or identity.get("shards")
    if shards:
        L.append(f"- Shards: `{json.dumps(shards)}`")
    if identity:
        L.append(f"- Model identity: `{json.dumps(identity)}`")
    L.append(f"- Engine: `{engine.get('bin')}` (commit `{engine.get('commit')}`)")
    L.append(f"- Machine: `{json.dumps(run.get('machine') or {})}`")
    L.append(f"- Objective: {_objective_label(objective)}")
    L.append(f"- Context (-c): {run.get('ctx')}")
    L.append(f"- VRAM cap: {run.get('vram_cap_mb')} MB")
    L.append(f"- Cache RAM (--cache-ram): {run.get('cache_ram_mb', 0)} MB")
    L.append(f"- Runs: {run.get('runs')}, cooldown: {run.get('cooldown_s')} s")
    L.append(f"- Timestamp: {run.get('ts')}")
    L.append("")

    L += ["## Pareto front", ""]
    L.append('Medians over phase="run" measures (warmup discarded, errored runs excluded); '
             'load_s from the phase="load" record.')
    L.append("")
    if front:
        L.append("| id | flags | decode t/s | ttft ms | prefill t/s | vram peak MB | load s | throttle |")
        L.append("|---|---|---|---|---|---|---|---|")
        for cid in front:
            cand, s = candidates[cid], stats[cid]
            L.append(f"| {cid} | {_flags_cell(cand)} | {_fmt_num(s['decode_tps'])}"
                     f" | {_fmt_num(s['ttft_ms'])} | {_fmt_num(s['prefill_tps'])}"
                     f" | {_fmt_num(s['vram_peak_mb'])} | {_fmt_num(s['load_s'])}"
                     f" | {'yes' if s['throttle'] else 'no'} |")
        L.append("")
        L.append("⚠ KV=q4_0 candidates carry a quality caveat: KV-cache quantization is not "
                 "quality-neutral and may degrade output quality.")
    else:
        L.append("No candidate on the front (all pruned infeasible, without successful runs, "
                 "or missing metrics).")
    L.append("")

    L += ["## Dominated / excluded candidates", ""]
    excluded = [cid for cid in sorted(candidates) if cid not in front]
    if excluded:
        L.append("| id | flags | reason |")
        L.append("|---|---|---|")
        for cid in excluded:
            L.append(f"| {cid} | {_flags_cell(candidates[cid])} | "
                     f"{_exclusion_reason(cid, candidates, stats, eligible, metrics)} |")
        L.append("")
    else:
        L.append("None — every candidate is on the Pareto front.")
    L.append("")

    L += ["## Recommended command", ""]
    if front:
        rec_id = min(front, key=lambda cid: (_recommendation_key(stats[cid], metrics), cid))
        rec = candidates[rec_id]
        L.append(f"Candidate {rec_id} — best on objective `{objective}` among the Pareto front "
                 f"(port {DEFAULT_PORT}).")
        L.append("")
        L.append("```bash")
        L.append(fmt_command(rec, model_path=str(model.get("path") or ""),
                             engine_bin=str(engine.get("bin") or "llama-server"),
                             port=DEFAULT_PORT, ctx=int(run.get("ctx") or 0),
                             cache_ram_mb=int(run.get("cache_ram_mb") or 0)))
        L.append("```")
        L.append("")
        if rec.get("kv") == "q4_0":
            L.append("⚠ This candidate uses KV=q4_0 — quality caveat: output quality may degrade.")
            L.append("")
    else:
        L.append("No Pareto front — no command recommended.")
    L.append("")

    try:
        with open(out_md, "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")
    except OSError as exc:
        raise ReportError(f"cannot write report {out_md!r}: {exc}") from exc
    return front
