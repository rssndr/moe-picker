"""llmp usage-summary consumption (v3 part 1, r24).

llmp (~/projects/llmp) is the passive-observation side of the bench
collection; `llmp usage-summary FILE... --json` is the derived artifact
this module consumes (llmp docs/design.md §13–14, picker contract in
docs/NOTES.md "Interface"). Three numbers matter to the picker:

- the context target — `ctx_need_tokens` percentiles (prompt PLUS
  completion tokens a request actually occupies; §13 is explicit that
  this, not `ctx_tokens`, is the number for sizing `--ctx`);
- the objective — `prefill_share` (fraction of wall time spent
  prefilling) mapped to the picker's decode/balanced/prefill objectives;
- the slot count — `peak_concurrent_requests` (NOT yet applied to
  `-np`: part 2, needs the engine's `-c`/`-np` KV semantics verified
  against the source first; recorded in the header meanwhile).

Envelope conventions adopted from llmp's format.md: versioned JSON
(`v`), null means not-measured, sources recorded next to values. The
picker works without a summary — every derivation here is optional,
explicit flags always win, and each derivation is recorded in the run
header.
"""

import json

USAGE_SUMMARY_VERSION = 1

# prefill_share -> objective bands (r24). prefill_share is
# prefill_ms / (prefill_ms + decode_ms) over the recorded window. Bands
# are a judgement call — recorded in the run header next to the share:
# decode-dominant usage optimizes decode t/s, prefill-dominant usage
# optimizes prefill t/s + TTFT, the middle optimizes both.
PREFILL_SHARE_PREFILL_MIN = 0.5
PREFILL_SHARE_DECODE_MAX = 0.25

CTX_PERCENTILES = ("p50", "p90", "p99", "max")


class UsageError(Exception):
    """Raised on an unreadable or malformed usage summary, or when a
    requested derivation is impossible (not-measured fields)."""


def load_usage_summary(path: str) -> dict:
    """Read and validate an `llmp usage-summary --json` artifact.

    Raises UsageError on an unreadable file, malformed JSON, a
    non-object root, an unsupported/missing version, or an empty models
    list. Null fields (not-measured) pass through — callers decide what
    they can derive.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except OSError as exc:
        raise UsageError(f"cannot read usage summary {path!r}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise UsageError(f"usage summary {path!r} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise UsageError(f"usage summary {path!r}: expected a JSON object")
    if data.get("v") != USAGE_SUMMARY_VERSION:
        raise UsageError(
            f"usage summary {path!r}: unsupported version {data.get('v')!r} "
            f"(expected {USAGE_SUMMARY_VERSION})")
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise UsageError(f"usage summary {path!r}: no models recorded")
    return data


def select_model(summary: dict, name: str | None) -> dict:
    """Pick the model entry to derive from.

    One recorded model: used automatically. Several: `name`
    (--usage-model) is required — guessing which model a recording
    belongs to would silently optimize the wrong workload.
    """
    models = summary["models"]
    if name is None:
        if len(models) == 1:
            return models[0]
        available = [m.get("model") for m in models]
        raise UsageError(
            f"usage summary records {len(models)} models; pass --usage-model "
            f"with one of: {available}")
    for m in models:
        if m.get("model") == name:
            return m
    available = [m.get("model") for m in models]
    raise UsageError(
        f"no model named {name!r} in the usage summary; available: {available}")


def derive_ctx(entry: dict, percentile: str, n_predict: int,
               np: int = 1) -> tuple[int, dict]:
    """Derive the --ctx target from ctx_need_tokens.

    The percentile value is the context ONE request occupies; with np
    slots (r25) each slot gets ctx/np tokens (engine-verified:
    slot_ctx()), so the -c total must be per_slot * np or requests
    would be truncated. Per-slot value rounded UP to the next 1024,
    floored at n_predict + 1024 so the bench completion itself always
    fits; the returned -c is per_slot * np. Every adjustment is
    recorded in the returned info dict. Raises UsageError when
    ctx_need_tokens is null (not measured) or the percentile is
    missing/not a positive number.
    """
    if percentile not in CTX_PERCENTILES:
        raise UsageError(
            f"unknown ctx percentile {percentile!r}; expected one of {CTX_PERCENTILES}")
    need = entry.get("ctx_need_tokens")
    if not isinstance(need, dict) or need.get(percentile) is None:
        raise UsageError(
            f"usage summary has no ctx_need_tokens.{percentile} for model "
            f"{entry.get('model')!r} (not measured); pass --ctx explicitly")
    raw = need[percentile]
    if not isinstance(raw, (int, float)) or isinstance(raw, bool) or raw <= 0:
        raise UsageError(
            f"ctx_need_tokens.{percentile} is not a positive number: {raw!r}")
    per_slot = -(-int(raw) // 1024) * 1024  # ceil to the next 1024
    info = {"percentile": percentile, "raw_tokens": raw,
            "source": need.get("source"), "per_slot_rounded_up_to": per_slot,
            "np": np}
    floor = n_predict + 1024  # the bench completion itself must fit
    if per_slot < floor:
        per_slot = floor
        info["floored_at"] = floor
    total = per_slot * np
    info["per_slot"] = per_slot
    info["ctx"] = total
    return total, info


NP_SOURCES = ("requests", "conversations")


def derive_np(entry: dict, source: str = "requests") -> tuple[int | None, dict]:
    """Derive the -np slot count from the usage summary (r25/r26).

    source "requests" (default): peak_concurrent_requests — simultaneous
    in-flight requests; the minimum slot count that avoids queueing.
    source "conversations": peak_parallel_conversations — active
    conversations; one slot per conversation keeps each conversation's
    prefix cached between requests (avoids cross-conversation cache
    eviction, which llmp ranks as a high-severity loss), at the cost of
    more KV memory. llmp documents the conversations number as an
    ESTIMATE (intervals include think time) — recorded in info.

    Returns (None, info) when the field is not measured — the caller
    keeps its default (1) and records why. Raises UsageError on an
    unknown source or a value that is not a positive integer.
    """
    if source not in NP_SOURCES:
        raise UsageError(
            f"unknown np source {source!r}; expected one of {NP_SOURCES}")
    field = ("peak_concurrent_requests" if source == "requests"
             else "peak_parallel_conversations")
    peak = entry.get(field)
    info = {"source": source, "field": field, "value": peak}
    if source == "conversations":
        info["caveat"] = ("peak_parallel_conversations is llmp's estimate "
                          "(conversation intervals include think time)")
    if peak is None:
        info["derived"] = None
        info["reason"] = f"{field} not measured"
        return None, info
    if (not isinstance(peak, int) or isinstance(peak, bool) or peak < 1):
        raise UsageError(f"{field} is not a positive integer: {peak!r}")
    info["derived"] = peak
    return peak, info


def derive_objective(entry: dict) -> tuple[str | None, dict]:
    """Map prefill_share to an objective.

    Returns (None, info) when the share is not measured — the caller
    keeps its default and records why. Raises UsageError on a share
    that is not a fraction in [0, 1].
    """
    share = entry.get("prefill_share")
    info = {"prefill_share": share,
            "bands": (f"decode <= {PREFILL_SHARE_DECODE_MAX} < balanced < "
                      f"{PREFILL_SHARE_PREFILL_MIN} <= prefill")}
    if share is None:
        info["derived"] = None
        info["reason"] = "prefill_share not measured"
        return None, info
    if (not isinstance(share, (int, float)) or isinstance(share, bool)
            or not 0.0 <= share <= 1.0):
        raise UsageError(f"prefill_share is not a fraction in [0, 1]: {share!r}")
    if share >= PREFILL_SHARE_PREFILL_MIN:
        obj = "prefill"
    elif share <= PREFILL_SHARE_DECODE_MAX:
        obj = "decode"
    else:
        obj = "balanced"
    info["derived"] = obj
    return obj, info
