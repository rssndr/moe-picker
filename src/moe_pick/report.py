"""Analysis: Pareto front, report.md, recommended command. Task D — see SPEC.md (r3)."""

import json
import shlex
import statistics

DEFAULT_OBJECTIVE = "decode"
DEFAULT_PORT = 8181  # fallback when the run header carries no "port" (bench.Server default)

# Metric directions per objective (SPEC.md "Pareto objectives", r3).
# Each entry is (stat name, "max" | "min").
OBJECTIVES = {
    "decode": [("decode_tps", "max"), ("vram_peak_mb", "min")],
    "balanced": [("decode_tps", "max"), ("ttft_ms", "min"), ("vram_peak_mb", "min")],
    # For "prefill", prefill_tps is sourced from phase=="prefill" probe
    # records, not from the run records (see _objective_vector).
    "prefill": [("prefill_tps", "max"), ("ttft_ms", "min"), ("vram_peak_mb", "min")],
    "load": [("load_s", "min"), ("vram_peak_mb", "min"), ("decode_tps", "max")],
}

# Metrics aggregated as medians over phase=="run" measures (SPEC.md).
MEDIAN_METRICS = ("decode_tps", "ttft_ms", "prefill_tps", "vram_peak_mb")


class ReportError(Exception):
    """Raised on malformed results files."""


# Display labels for ceiling_basis values in verdict prose (r21: the
# additive model's basis reads awkwardly raw).
_BASIS_DISPLAY = {
    "additive-bandwidth": "additive ram+vram bandwidth",
    "ram-bandwidth": "ram-bandwidth",
    "vram-bandwidth": "vram-bandwidth",
}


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
    """Aggregate one candidate's measures per SPEC.md (r3).

    Medians over phase=="run" measures without error (null samples skipped,
    warmup discarded); load_s from the first phase=="load" record without
    error; prefill_tps median over phase=="prefill" long-prompt probe records
    (the spec's ~15k-token prefill measurement). Also reports probe/run
    counts and whether any successful run throttled.
    """
    runs = [m for m in measures
            if m.get("candidate_id") == cid and m.get("phase") == "run" and not m.get("error")]
    loads = [m for m in measures
             if m.get("candidate_id") == cid and m.get("phase") == "load" and not m.get("error")]
    probes = [m for m in measures
              if m.get("candidate_id") == cid and m.get("phase") == "prefill" and not m.get("error")]
    pruned = [m for m in measures
              if m.get("candidate_id") == cid and m.get("phase") == "pruned"]
    stats = {name: _median([m.get(name) for m in runs]) for name in MEDIAN_METRICS}
    stats["load_s"] = loads[0].get("load_s") if loads else None
    stats["n_probes"] = len(probes)
    stats["probe_prefill_tps"] = _median([m.get("prefill_tps") for m in probes])
    stats["throttle"] = any(m.get("throttle") for m in runs)
    stats["n_runs"] = len(runs)
    stats["n_measures"] = len([m for m in measures
                               if m.get("candidate_id") == cid])
    stats["n_pruned"] = len(pruned)
    stats["prune_note"] = pruned[0].get("note") if pruned else None
    # Realized spec-draft acceptance (v2.2): median over run records that
    # carry draft telemetry (spec candidates only; None otherwise).
    stats["accept_rate"] = _median([m.get("accept_rate") for m in runs
                                    if m.get("draft_n")])
    return stats


def _objective_vector(s, metrics, objective):
    """Objective metric values for one candidate's aggregated stats.

    For objective "prefill", prefill_tps comes from the phase=="prefill"
    probe records (SPEC.md r3); every other metric comes from the
    run-record medians.
    """
    vec = {}
    for name, _ in metrics:
        if objective == "prefill" and name == "prefill_tps":
            vec[name] = s["probe_prefill_tps"]
        else:
            vec[name] = s[name]
    return vec


def _dominates(a, b, metrics):
    """True iff metric vector a is no worse than b on every metric and
    strictly better on >=1."""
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


def _eligible_ids(candidates, stats, vectors, objective):
    """Candidates that can appear on the front.

    Requires fits=true, >=1 successful run, a prefill probe record when the
    objective is "prefill" (reason "no prefill probe" otherwise), and every
    objective metric non-null after aggregation (a metric that is null in
    every sample makes the candidate ineligible — reported as "missing
    metrics", since dominance cannot be evaluated honestly).
    """
    return [cid for cid, cand in candidates.items()
            if cand.get("fits") and stats[cid]["n_runs"] > 0
            and (objective != "prefill" or stats[cid]["n_probes"] > 0)
            and all(v is not None for v in vectors[cid].values())]


def _compute_front(vectors, eligible, metrics):
    return sorted(cid for cid in eligible
                  if not any(o != cid and _dominates(vectors[o], vectors[cid], metrics)
                             for o in eligible))


def _metrics_for(objective):
    if objective not in OBJECTIVES:
        raise ReportError(f"unknown objective {objective!r}; expected one of {sorted(OBJECTIVES)}")
    return OBJECTIVES[objective]


def _analyze(candidates, measures, objective):
    """Aggregate stats, objective metric vectors, eligibility and front."""
    metrics = _metrics_for(objective)
    stats = {cid: _candidate_stats(cid, measures) for cid in candidates}
    vectors = {cid: _objective_vector(stats[cid], metrics, objective) for cid in candidates}
    eligible = _eligible_ids(candidates, stats, vectors, objective)
    front = _compute_front(vectors, eligible, metrics)
    return metrics, stats, vectors, eligible, front


def pareto_front(candidates: dict, measures: list[dict], objective: str) -> list[int]:
    """Non-dominated candidate ids per the objective definitions in SPEC.md (r3).

    Per candidate: medians over phase=="run" measures without error, load_s
    from the phase=="load" record; for objective "prefill", prefill_tps from
    the phase=="prefill" probe records (a candidate with no probe record is
    ineligible, reason "no prefill probe"). Front = eligible candidates
    (fits=true, >=1 successful run, all objective metrics non-null) not
    dominated by any other eligible candidate. Returns sorted ids. Raises
    ReportError on an unknown objective.
    """
    return _analyze(candidates, measures, objective)[4]


def fmt_command(candidate: dict, *, model_path: str, engine_bin: str,
                port: int, ctx: int, np: int = 1,
                batch_size: int | None = None, nkvo: bool = False) -> str:
    """Pasteable llama-server command line for a candidate.

    Base flags (-m, --port, -c, -np when != 1, -b when the run used an
    explicit batch size, -nkvo when True) plus the candidate's own flags;
    arguments are shell-quoted via shlex so the result can be pasted into
    a shell as-is. r25: -np and -b are emitted so the command reproduces
    the benchmarked configuration (previously -np was always 1 and -b —
    run-level since r18 — was silently dropped, so the pasted command
    did not match what was measured). Note: -nkvo is the KV-offload
    lever (KV on CPU); --cache-ram is the server prompt cache and is
    NOT emitted here.
    """
    argv = [engine_bin, "-m", model_path, "--port", str(port), "-c", str(ctx)]
    if np != 1:
        argv += ["-np", str(np)]
    if batch_size is not None:
        argv += ["-b", str(batch_size)]
    argv.extend(candidate.get("flags") or [])
    if nkvo:
        argv.append("-nkvo")
    return shlex.join(argv)


def _fmt_num(value):
    return "—" if value is None else f"{value:g}"


def _ceiling_cell(candidate, stats):
    """Measured decode t/s as % of the predicted ceiling, with binding side."""
    ceil = candidate.get("ceiling_tps")
    meas = stats.get("decode_tps")
    if not ceil or meas is None:
        return "—"
    pct = 100.0 * meas / ceil
    binding = candidate.get("ceiling_binding") or "?"
    return f"{pct:.0f}% ({binding})"


def _prefill_cell(s):
    """Prefill t/s column: the probe value when present, else the run-record
    median — each labelled with its source."""
    if s["probe_prefill_tps"] is not None:
        return f"{_fmt_num(s['probe_prefill_tps'])} (probe)"
    if s["prefill_tps"] is not None:
        return f"{_fmt_num(s['prefill_tps'])} (run median)"
    return "—"


def _flags_cell(candidate, stats=None):
    flags = [str(f) for f in (candidate.get("flags") or [])]
    cell = f"`{' '.join(flags)}`" if flags else "(no flags)"
    if candidate.get("kv") == "q4_0":
        cell += " ⚠ KV=q4_0 quality caveat"
    if candidate.get("kv_location") == "ram-spill":
        cell += " ⚠ KV in RAM (engine auto-KV-offload required)"
    if stats and stats.get("accept_rate") is not None:
        cell += f" ⚡ draft acc {100 * stats['accept_rate']:.0f}% (measured)"
    return cell


def _objective_label(objective, source=None):
    # r24: the guess label applies only to the underived default — an
    # objective derived from an llmp usage summary (or chosen explicitly)
    # is not a guess even when it is "decode".
    if objective == DEFAULT_OBJECTIVE and source in (None, "default"):
        return f"{objective} (default — **guess**: v0 default, not derived from real usage)"
    if source == "llmp":
        return f"{objective} (derived from llmp usage summary)"
    return objective


def _exclusion_reason(cid, candidates, stats, vectors, eligible, metrics,
                      objective, limit=None):
    cand = candidates[cid]
    s = stats[cid]
    if not cand.get("fits"):
        return "pruned infeasible (fits=false)"
    if s["n_runs"] == 0:
        if s["n_pruned"]:
            return "pruned by ceiling before any successful run"
        if s["n_measures"] == 0:
            # Zero measure records: the candidate never entered the executed
            # plan — skipped by --limit (found via the user's run review:
            # feasible-but-unvisited candidates were mislabeled as failed).
            return (f"not benchmarked (--limit {limit})" if limit
                    else "not benchmarked (no measure records)")
        return "no successful runs"
    if objective == "prefill" and s["n_probes"] == 0:
        return "no prefill probe"
    missing = [name for name, _ in metrics if vectors[cid][name] is None]
    if missing:
        return f"missing metrics (null): {', '.join(missing)}"
    dominators = [str(o) for o in eligible
                  if o != cid and _dominates(vectors[o], vectors[cid], metrics)]
    return f"dominated by id {', '.join(dominators)}"


def _recommendation_key(s, metrics, objective):
    """Sort key: best (lowest) first, following the objective's metric order."""
    vec = _objective_vector(s, metrics, objective)
    return tuple(-vec[name] if direction == "max" else vec[name]
                 for name, direction in metrics)


def write_report(results_path: str, out_md: str, objective: str) -> list[int]:
    """Write report.md; return the Pareto front candidate ids.

    Backward-compatible wrapper around write_report_and_recommend (which
    also returns the recommended pasteable command for terminal output).
    """
    front, _cmd = write_report_and_recommend(results_path, out_md, objective)
    return front


def write_report_and_recommend(results_path: str, out_md: str,
                               objective: str) -> tuple[list[int], str | None]:
    """Write report.md; return (Pareto front ids, recommended command).

    The recommended command is the pasteable llama-server line for the
    best front candidate on the objective (None when the front is empty),
    so the cli can print it to the terminal in addition to the report.
    """
    """Reads `port` and `nkvo` from the run header for the recommended command
    (port defaults to 8181 only when absent). Report sections: run metadata
    header (model identity incl. shards, engine bin+commit, machine snapshot,
    objective labelled as a guess when it is the default decode objective,
    ctx, VRAM cap, KV offload), Pareto front table, dominated/excluded
    candidates with reasons, KV=q4_0 quality-caveat labels, and the
    recommended pasteable llama-server command.
    """
    data = load_results(results_path)
    run, candidates, measures = data["run"], data["candidates"], data["measures"]
    metrics, stats, vectors, eligible, front = _analyze(candidates, measures, objective)
    port = run.get("port") or DEFAULT_PORT
    nkvo = bool(run.get("nkvo", False))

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
    L.append(f"- Objective: {_objective_label(objective, run.get('objective_source'))}")
    ctx_line = f"- Context (-c): {run.get('ctx')}"
    if run.get("ctx_source") == "llmp":
        ctx_line += " (derived from llmp usage summary)"
    L.append(ctx_line)
    cap_line = f"- VRAM cap: {run.get('vram_cap_mb')} MB"
    cap_src = run.get("vram_cap_source")
    if cap_src == "auto":
        cap_line += (f" (auto: free {run.get('vram_free_mb')} MB - "
                     f"reserve {run.get('vram_reserve_mb')} MB"
                     + (f", total {run.get('vram_total_mb')} MB"
                        f", used {run.get('vram_used_mb')} MB"
                        if run.get("vram_total_mb") is not None else "")
                     + ")")
    elif cap_src:
        cap_line += f" ({cap_src})"
    L.append(cap_line)
    L.append(f"- KV offload (-nkvo): {json.dumps(nkvo)}")
    L.append(f"- Port: {port}")
    L.append(f"- Runs: {run.get('runs')}, cooldown: {run.get('cooldown_s')} s")
    L.append(f"- Timestamp: {run.get('ts')}")
    L.append("")

    L += ["## Pareto front", ""]
    L.append('Medians over phase="run" measures (warmup discarded, errored runs excluded); '
             'load_s from the phase="load" record; prefill t/s from the phase="prefill" '
             'long-prompt probe when present (labelled), else the run-record median.')
    L.append("")
    if front:
        L.append("| id | flags | decode t/s | vs ceiling | ttft ms | prefill t/s | vram peak MB | load s | throttle |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for cid in front:
            cand, s = candidates[cid], stats[cid]
            L.append(f"| {cid} | {_flags_cell(cand, s)} | {_fmt_num(s['decode_tps'])}"
                     f" | {_ceiling_cell(cand, s)}"
                     f" | {_fmt_num(s['ttft_ms'])} | {_prefill_cell(s)}"
                     f" | {_fmt_num(s['vram_peak_mb'])} | {_fmt_num(s['load_s'])}"
                     f" | {'yes' if s['throttle'] else 'no'} |")
        L.append("")
        L.append("⚠ KV=q4_0 candidates carry a quality caveat: KV-cache quantization is not "
                 "quality-neutral and may degrade output quality.")
    else:
        L.append("No candidate on the front (all pruned infeasible, without successful runs, "
                 "without a prefill probe, or missing metrics).")
    L.append("")

    L += ["## Dominated / excluded candidates", ""]
    excluded = [cid for cid in sorted(candidates) if cid not in front]
    if excluded:
        L.append("| id | flags | reason |")
        L.append("|---|---|---|")
        for cid in excluded:
            L.append(f"| {cid} | {_flags_cell(candidates[cid], stats[cid])} | "
                     f"{_exclusion_reason(cid, candidates, stats, vectors, eligible, metrics, objective, run.get('limit'))} |")
        L.append("")
    else:
        L.append("None — every candidate is on the Pareto front.")
    L.append("")

    pruned_ids = [cid for cid in sorted(candidates) if stats[cid]["n_pruned"]]
    if pruned_ids:
        note = next((stats[cid]["prune_note"] for cid in pruned_ids
                     if stats[cid]["prune_note"]), None)
        L.append(f"Candidates pruned by ceiling (remaining visits skipped; medians over "
                 f"fewer rounds): {', '.join(str(c) for c in pruned_ids)}"
                 + (f" — e.g. \"{note}\"." if note else "."))
        L.append("")

    # Realized spec speedups (v2.2): measured, not predicted — pair each
    # spec candidate with the off candidate of the same k/ub/kv.
    by_key = {}
    for cid, c in candidates.items():
        key = (c.get("ncmoe"), c.get("ub"), c.get("kv"))
        by_key.setdefault(key, {})[c.get("spec") or "off"] = cid
    speedups = []
    for key, group in sorted(by_key.items(), key=lambda kv: str(kv[0])):
        off_id = group.get("off")
        if off_id is None:
            continue
        off_tps = stats[off_id]["decode_tps"]
        if not off_tps:
            continue
        for variant, cid in sorted(group.items()):
            if variant == "off":
                continue
            tps = stats[cid]["decode_tps"]
            if tps:
                pct = 100.0 * (tps - off_tps) / off_tps
                speedups.append(
                    f"candidate {cid} ({variant}) vs {off_id} (off, same "
                    f"k/ub/kv): {pct:+.0f}% decode t/s (measured)")
    if speedups:
        L.append("Measured spec speedups (same k/ub/kv pairs; a predictive "
                 "spec ceiling is deliberately not modeled — see NOTES.md):")
        L += [f"- {line}" for line in speedups]
        L.append("")

    L += ["## Recommended command", ""]
    recommended_cmd = None
    if front:
        rec_id = min(front, key=lambda cid: (_recommendation_key(stats[cid], metrics, objective), cid))
        rec = candidates[rec_id]
        L.append(f"Candidate {rec_id} — best on objective `{objective}` among the Pareto front "
                 f"(port {port}).")
        L.append("")
        L.append("```bash")
        recommended_cmd = fmt_command(
            rec, model_path=str(model.get("path") or ""),
            engine_bin=str(engine.get("bin") or "llama-server"),
            port=port, ctx=int(run.get("ctx") or 0),
            np=int(run.get("np") or 1),
            batch_size=(run.get("bench") or {}).get("batch_size"),
            nkvo=nkvo)
        L.append(recommended_cmd)
        L.append("```")
        L.append("")
        if rec.get("kv") == "q4_0":
            L.append("⚠ This candidate uses KV=q4_0 — quality caveat: output quality may degrade.")
            L.append("")
    else:
        L.append("No Pareto front — no command recommended.")
    L.append("")

    # Ceiling verdict (v1): is the recommended config at its bandwidth wall?
    L += ["## Ceiling verdict", ""]
    if front:
        rec_id = min(front, key=lambda cid: (_recommendation_key(stats[cid], metrics, objective), cid))
        rec = candidates[rec_id]
        ceil = rec.get("ceiling_tps")
        meas = stats[rec_id].get("decode_tps")
        if ceil and meas:
            pct = 100.0 * meas / ceil
            basis = _BASIS_DISPLAY.get(rec.get("ceiling_basis"),
                                       rec.get("ceiling_basis") or "bandwidth")
            if pct > 100:
                L.append(f"Candidate {rec_id} measured **{pct:.0f}% of its predicted {basis} "
                         f"ceiling** — above the bound, so the bandwidth estimate is too low. "
                         f"Recalibrate (`--calibrate-bandwidth`) or raise `--bw-ram`/`--bw-vram`.")
            elif pct >= 90:
                L.append(f"⚠ Candidate {rec_id} is at **{pct:.0f}% of its {basis} ceiling** — "
                         f"bandwidth-bound. Stop tuning flags; the remaining levers are a "
                         f"smaller quant, more VRAM, or a lower ncmoe if it fits.")
            else:
                L.append(f"Candidate {rec_id} is at {pct:.0f}% of its {basis} ceiling — "
                         f"headroom remains; flag tuning may still help.")
        else:
            L.append("No ceiling data for the recommended candidate — pass `--bw-ram`/`--bw-vram` "
                     "(hwprobe reports no RAM bandwidth on this machine) or `--calibrate-bandwidth`.")
    else:
        L.append("No Pareto front — no ceiling verdict.")
    L.append("")

    try:
        with open(out_md, "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")
    except OSError as exc:
        raise ReportError(f"cannot write report {out_md!r}: {exc}") from exc
    return front, recommended_cmd
