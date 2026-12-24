"""Placement model: byte accounting + candidate frontier. Task B — see V0-BUILD.md.

Byte accounting and flag semantics verified against the local llama.cpp checkout
(/home/rssndr/projects/llama.cpp):

- `-cmoe`/`--cpu-moe`        : keep ALL MoE expert weights in CPU
  (common/arg.cpp:2796, pushes llm_ffn_exps_cpu_override())
- `-ncmoe N`/`--n-cpu-moe N` : keep MoE expert weights of the FIRST N layers
  (layers 0..N-1) in CPU (common/arg.cpp:2803, llm_add_n_cpu_ffn_overrides
  generates per-block overrides blk.0 .. blk.N-1, common/common.h:1342)
- `-ngl N`/`--gpu-layers N`  : max number of layers to store in VRAM
  (common/arg.cpp:2854)
- `-ub N`/`--ubatch-size N`  : physical maximum batch size (common/arg.cpp:1676)
- `-ctk`/`--cache-type-k`    : KV cache data type for K (common/arg.cpp:2481)
- `-ctv`/`--cache-type-v`    : KV cache data type for V (common/arg.cpp:2494)
- Allowed KV cache types (common/arg.cpp:281-289):
  f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1

KV cache layout (src/llama-kv-cache.cpp:233-234): per layer, K and V are 3D
tensors [n_embd_k_gqa, kv_size, n_stream] where n_embd_k_gqa =
head_count_kv * head_dim and kv_size = ctx. Row bytes follow the ggml
block formula ceil(nelements / blck_size) * type_size (ggml/src/ggml.c:1370).

ggml type traits (ggml/src/ggml.c:641+, block structs in ggml/src/ggml-common.h):
  f16     : blck=1,  size=2   -> 2.0    bytes/elem
  q8_0    : blck=32, size=34  -> 1.0625 bytes/elem  (2B half scale + 32 int8)
  q4_0    : blck=32, size=18  -> 0.5625 bytes/elem  (2B half scale + 16 nibbles)
  q4_1    : blck=32, size=20  -> 0.625  bytes/elem
  q5_0    : blck=32, size=22  -> 0.6875 bytes/elem
  q5_1    : blck=32, size=24  -> 0.75   bytes/elem
  iq4_nl  : blck=32, size=18  -> 0.5625 bytes/elem
  f32     : blck=1,  size=4   -> 4.0    bytes/elem
  bf16    : blck=1,  size=2   -> 2.0    bytes/elem
  f8_e4m3 : blck=1,  size=1   -> 1.0    bytes/elem

NOTE: the naive "q8_0=1, q4_0=0.5 bytes/elem" in V0-BUILD.md ignores the
per-block fp16 scale factor. The exact block sizes above are used here.

NOTE: `--cache-ram N` in the current llama.cpp is a *server prompt cache*
(tools/server/server-context.cpp:1786), NOT a KV-spill-to-RAM flag. The
KV-to-CPU mechanism is `--no-kv-offload`/`-nkvo` (common/arg.cpp:2458).
The `cache_ram_mb` parameter here models the spec's intended effect (reduce
VRAM-side KV need); whether the actual flag delivers that is an open
question for the integrating agent — see final reply.
"""

_MiB = 1024 * 1024

# KV cache type table: name -> (blck_size, type_size_bytes).
# Verified against ggml/src/ggml.c type_traits + ggml/src/ggml-common.h
# block struct static_asserts. Only types accepted by --cache-type-k/-v
# (common/arg.cpp kv_cache_types list) are included.
_KV_TYPES = {
    "f32":     (1, 4),
    "f16":     (1, 2),
    "bf16":    (1, 2),
    "f8_e4m3": (1, 1),
    "q8_0":    (32, 34),
    "q4_0":    (32, 18),
    "q4_1":    (32, 20),
    "iq4_nl":  (32, 18),
    "q5_0":    (32, 22),
    "q5_1":    (32, 24),
}

# Canonical -ngl value: large enough to offload all layers of any v0 model.
_NGL = 99


class PlacementError(Exception):
    """Raised on unsupported architecture features (shared/latent experts)."""


def _type_traits(kv_type: str) -> tuple[int, int]:
    """Return (blck_size, type_size) for a KV cache type. Fail loudly."""
    try:
        return _KV_TYPES[kv_type]
    except KeyError:
        raise PlacementError(
            f"unknown KV cache type {kv_type!r}; "
            f"allowed: {sorted(_KV_TYPES)}"
        ) from None


def kv_bytes(model: dict, ctx: int, kv_type: str) -> int:
    """KV cache bytes for the given context length and KV quant type.

    Per layer, K and V each hold head_count_kv * head_dim elements per
    token (src/llama-kv-cache.cpp:209,233-234). Total elements per layer
    per matrix = head_count_kv * head_dim * ctx; K and V double that.
    Bytes follow the ggml block formula ceil(ne / blck_size) * type_size.
    """
    blck_size, type_size = _type_traits(kv_type)
    n_embd_k_gqa = model["head_count_kv"] * model["head_dim"]
    elements_per_matrix = n_embd_k_gqa * ctx  # per layer, K (or V)
    blocks = -(-elements_per_matrix // blck_size)  # ceil division
    per_layer = 2 * blocks * type_size  # K + V
    return model["block_count"] * per_layer


def _validate_model(model: dict) -> None:
    """Fail loudly on architecture features v0 does not model."""
    if model.get("expert_shared_feed_forward_length", 0):
        raise PlacementError(
            "shared experts (expert_shared_feed_forward_length > 0) are not "
            "modelled in v0; byte math would be wrong"
        )
    if model.get("expert_latent_length") is not None:
        raise PlacementError(
            "latent experts / MLA (expert_latent_length set) are not modelled "
            "in v0; KV byte math would be wrong"
        )


def _layer_bytes(model: dict) -> tuple[list[int], list[int], int, int]:
    """Sum tensor n_bytes by group and layer.

    Returns (attn_per_layer, expert_per_layer, embd_bytes, other_bytes).
    attn/expert lists are indexed by layer (length = block_count).
    """
    L = model["block_count"]
    attn = [0] * L
    expert = [0] * L
    embd = 0
    other = 0
    for t in model["tensors"]:
        group = t["group"]
        n = t["n_bytes"]
        if group == "attn":
            attn[t["layer"]] += n
        elif group == "expert":
            expert[t["layer"]] += n
        elif group == "embd":
            embd += n
        elif group == "other":
            other += n
        elif group == "shared_expert":
            # Should have been caught by _validate_model via metadata, but
            # fail loudly if a tensor slipped through.
            raise PlacementError(
                f"shared_expert tensor {t['name']!r} present; v0 does not "
                "model shared experts"
            )
        else:
            raise PlacementError(f"unknown tensor group {group!r} in {t['name']!r}")
    return attn, expert, embd, other


def _placement_flags(k: int, L: int, ub: int, kv_type: str) -> list[str]:
    """Canonical flag list for ncmoe=k (verified against arg.cpp).

    k=0   -> -ngl 99 only (all experts on GPU)
    0<k<L -> -ngl 99 -ncmoe k (first k layers' experts on CPU)
    k=L   -> -ngl 99 -cmoe (all experts on CPU)
    """
    if k == 0:
        flags = ["-ngl", str(_NGL)]
    elif k == L:
        flags = ["-ngl", str(_NGL), "-cmoe"]
    else:
        flags = ["-ngl", str(_NGL), "-ncmoe", str(k)]
    flags += ["-ub", str(ub), "--cache-type-k", kv_type, "--cache-type-v", kv_type]
    return flags


def enumerate_candidates(model: dict, *, vram_cap_mb: int, ctx: int,
                         ub_grid: list[int], kv_grid: list[str],
                         cache_ram_mb: int = 0, margin_mb: int = 512) -> list[dict]:
    """Enumerate the ncmoe × ub × KV frontier per V0-BUILD.md Interface 2.

    Emits every candidate (feasible or not) with canonical flags.
    Raises PlacementError on shared/latent experts (v0: fail loudly).

    Budget: resident(k) + max(0, kv_bytes - cache_ram) + margin <= vram_cap,
    where resident(k) = all attn + embd + other + expert bytes of layers
    k..L-1 (first k layers' experts are on CPU via -ncmoe k / -cmoe).
    """
    _validate_model(model)
    L = model["block_count"]
    attn, expert, embd, other = _layer_bytes(model)

    vram_cap_bytes = vram_cap_mb * _MiB
    margin_bytes = margin_mb * _MiB
    cache_ram_bytes = cache_ram_mb * _MiB

    # GPU-resident weight bytes per k: attn (all layers) + embd + other
    # + expert bytes for layers k..L-1.
    attn_total = sum(attn)
    base_resident = attn_total + embd + other
    # suffix_expert[k] = sum of expert bytes for layers k..L-1
    suffix_expert = [0] * (L + 1)
    for k in range(L - 1, -1, -1):
        suffix_expert[k] = suffix_expert[k + 1] + expert[k]

    candidates = []
    cid = 0
    for k in range(L + 1):
        resident_bytes = base_resident + suffix_expert[k]
        for ub in ub_grid:
            for kv_type in kv_grid:
                cid += 1
                kv = kv_bytes(model, ctx, kv_type)
                # cache_ram spills up to cache_ram_bytes of KV to RAM,
                # reducing the VRAM-side KV need.
                kv_vram = max(0, kv - cache_ram_bytes)
                total_bytes = resident_bytes + kv
                vram_needed = resident_bytes + kv_vram + margin_bytes
                fits = vram_needed <= vram_cap_bytes
                if fits:
                    flags = _placement_flags(k, L, ub, kv_type)
                    notes = ""
                else:
                    flags = []
                    shortfall_mb = (vram_needed - vram_cap_bytes) / _MiB
                    notes = (
                        f"infeasible: resident {resident_bytes/_MiB:.0f} MiB + "
                        f"KV {kv_vram/_MiB:.0f} MiB (vram-side) + margin "
                        f"{margin_mb} MiB exceeds cap {vram_cap_mb} MiB by "
                        f"{shortfall_mb:.0f} MiB"
                    )
                candidates.append({
                    "id": cid,
                    "ncmoe": k,
                    "ngl": _NGL,
                    "ub": ub,
                    "kv": kv_type,
                    "ctx": ctx,
                    "fits": fits,
                    "resident_bytes": resident_bytes,
                    "kv_bytes": kv,
                    "total_bytes": total_bytes,
                    "vram_cap_bytes": vram_cap_bytes,
                    "flags": flags,
                    "notes": notes,
                })
    return candidates
