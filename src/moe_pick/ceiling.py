"""Bandwidth ceiling model (v1) — ARCHITECTURE.md Stage 3.

Predicts each candidate's decode ceiling from effective bandwidth and
per-token active bytes, split by where the bytes live:

- RAM-active: routed experts of CPU-resident layers (first `ncmoe` layers;
  all layers under `-cmoe`), times expert_used_count, plus the KV-cache
  read when `-nkvo` keeps KV on CPU.
- VRAM-active: everything else touched per token — GPU-resident routed
  experts, shared experts (always active, GPU-resident under -ncmoe per
  the v0.1 regex finding), attention weights, the output head, and the KV
  read when KV is on GPU.

ceiling_tps = min over available bandwidth bounds of (BW / active bytes).
Validated against the live k-sweep: implied BW_eff is 17.7–19.0 GB/s
across k=33..39 (±4%), i.e. decode at these placements is RAM-bandwidth-
bound on this machine.

Simplifications (documented): token_embd is treated as a single-row gather
(not counted); attention weights are counted in full every token; the KV
read per decode token is the whole cache up to seq_len (attention re-reads
all previous positions), so long contexts raise the ceiling cost — at
-c 262144 q8_0 that is ~285 MB/token, comparable to expert traffic.
"""

from .placement import indexer_bytes, kv_bytes


class CeilingError(Exception):
    """Raised when the model data can't support byte math."""


def per_expert_bytes(model: dict) -> float:
    """Average bytes per routed expert **per layer**
    (expert-group total / (block_count × expert_count)).

    Expert tensors are fused per layer (blk.N.ffn_*_exps covers all experts
    of that layer), so the all-layers total must be divided by layers too.
    """
    total = sum(t["n_bytes"] for t in model["tensors"] if t["group"] == "expert")
    n = model.get("expert_count") or 0
    L = model.get("block_count") or 0
    if not n or not L or not total:
        raise CeilingError("no routed-expert tensors or expert_count — not an MoE model")
    return total / (L * n)


def _expert_bytes_by_layer(model: dict) -> list[int]:
    """Routed-expert bytes per layer (handles non-uniform layers)."""
    L = model["block_count"]
    per_layer = [0] * L
    for t in model["tensors"]:
        if t["group"] == "expert" and t.get("layer") is not None:
            per_layer[t["layer"]] += t["n_bytes"]
    return per_layer


def _group_bytes(model: dict, group: str, name_prefix: str | None = None) -> int:
    return sum(t["n_bytes"] for t in model["tensors"]
               if t["group"] == group
               and (name_prefix is None or t["name"].startswith(name_prefix)))


def active_bytes(model: dict, candidate: dict, *, nkvo: bool = False,
                 seq_len: int = 128) -> dict:
    """Per-token bytes read during decode, split by residence.

    Returns {"ram": bytes, "vram": bytes}. `candidate` is an Interface 2
    record (uses ncmoe, kv). seq_len proxies the current sequence length
    for the KV-cache read per token.
    """
    L = model["block_count"]
    k = min(candidate.get("ncmoe", 0), L)   # k == L means -cmoe (all CPU)
    used = model.get("expert_used_count") or 0
    n_experts = model.get("expert_count") or 0
    if not n_experts:
        raise CeilingError("expert_count missing — not an MoE model")
    per_layer = _expert_bytes_by_layer(model)

    # first k layers' routed experts live on CPU; active portion = top-`used`
    ram_experts = sum(per_layer[:k]) / n_experts * used
    vram_experts = sum(per_layer[k:]) / n_experts * used
    shared = _group_bytes(model, "shared_expert")      # always active, GPU
    attn = _group_bytes(model, "attn")                 # weights read every token
    output = _group_bytes(model, "embd", "output")     # logits over vocab

    # KV read per decode token = the whole cache up to the current sequence
    # length (attention re-reads all previous positions every token).
    # context cache read per token = KV + QSA indexer (r17, probe-verified)
    kv_type = candidate.get("kv", "q8_0")
    kv_read = (kv_bytes(model, max(seq_len, 1), kv_type)
               + indexer_bytes(model, max(seq_len, 1), kv_type))

    ram = ram_experts + (kv_read if nkvo else 0)
    vram = vram_experts + shared + attn + output + (0 if nkvo else kv_read)
    return {"ram": ram, "vram": vram}


def ceiling_tps(active: dict, *, bw_ram_gbs: float | None = None,
                bw_vram_gbs: float | None = None) -> dict:
    """Ceiling t/s from the ADDITIVE bandwidth model (r21):

        t_token = ram_bytes / BW_ram + vram_bytes / BW_vram
        ceiling = 1 / t_token

    Each decode token reads BOTH sides' active bytes, so the times add;
    the old min(BW/bytes) model ignored the non-binding side and was
    measured too optimistic at low ncmoe (external review point 5,
    k-sweep on Sage @32k q8_0, two passes x k in {30,34,38,41}: min
    model RMS rel err 5.4% vs additive 1.6%; implied_BW = ram x tps
    rises 18.1 -> 21.3 GB/s from k=30 to k=-cmoe, reproduced in both
    pass orders, so it is a config effect, not page-cache warming).

    bw_*_gbs are decimal GB/s. BW_vram is an EFFECTIVE bandwidth: it
    absorbs GPU-side compute time for GPU-resident layers, so it sits
    below peak VRAM bandwidth (fitted ~140 GB/s on the dev machine vs
    ~300 peak). Returns {"ceiling_tps", "basis", "binding"};
    ceiling_tps is None when no bandwidth data is available. "binding"
    names the larger time term.
    """
    t_ram = (active.get("ram", 0) / (bw_ram_gbs * 1e9)
             if bw_ram_gbs and active.get("ram", 0) > 0 else None)
    t_vram = (active.get("vram", 0) / (bw_vram_gbs * 1e9)
              if bw_vram_gbs and active.get("vram", 0) > 0 else None)
    if t_ram is None and t_vram is None:
        return {"ceiling_tps": None, "basis": "no-bandwidth-data", "binding": None}
    # missing side contributes 0 (no data -> no bound from that side)
    t = (t_ram or 0.0) + (t_vram or 0.0)
    binding = ("ram" if (t_ram or 0) >= (t_vram or 0) else "vram")
    basis = "additive-bandwidth"
    return {"ceiling_tps": 1.0 / t, "basis": basis, "binding": binding}


def annotate_candidate(model: dict, candidate: dict, *, nkvo: bool = False,
                       seq_len: int = 128, bw_ram_gbs: float | None = None,
                       bw_vram_gbs: float | None = None) -> dict:
    """Return a copy of `candidate` with ceiling fields added.

    Spec-decode candidates (spec != "off") get no ceiling: the bandwidth
    model does not know the draft acceptance rate, and guessing it would
    violate the never-guess constraint. They are marked
    basis="spec-not-modeled" instead (v2 part 1; a spec-aware ceiling
    needs a measured acceptance rate).
    """
    out = dict(candidate)
    if out.get("spec") not in (None, "off"):
        out["active_ram_bytes"] = None
        out["active_vram_bytes"] = None
        out["ceiling_tps"] = None
        out["ceiling_basis"] = "spec-not-modeled"
        out["ceiling_binding"] = None
        return out
    active = active_bytes(model, candidate, nkvo=nkvo, seq_len=seq_len)
    ceil = ceiling_tps(active, bw_ram_gbs=bw_ram_gbs, bw_vram_gbs=bw_vram_gbs)
    out["active_ram_bytes"] = round(active["ram"])
    out["active_vram_bytes"] = round(active["vram"])
    out["ceiling_tps"] = (round(ceil["ceiling_tps"], 2)
                          if ceil["ceiling_tps"] is not None else None)
    out["ceiling_basis"] = ceil["basis"]
    out["ceiling_binding"] = ceil["binding"]
    return out


def should_prune(candidate: dict, *, best_measured_tps: float | None,
                 margin: float, already_measured: bool) -> bool:
    """True when a candidate's remaining battery visits can be skipped.

    Opt-in adaptive pruning (v1): a candidate is prunable only when it has
    already been measured at least once (every candidate gets a first full
    battery), its predicted ceiling is known, and even running at 100% of
    that ceiling it would stay more than `margin` (fraction, e.g. 0.15)
    below the best measured decode t/s so far. Candidates without ceiling
    data are never pruned — the model must not silently drop what it
    cannot bound.
    """
    ceil = candidate.get("ceiling_tps")
    if not already_measured or ceil is None or best_measured_tps is None:
        return False
    return ceil < best_measured_tps * (1.0 - margin)
