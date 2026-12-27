"""Placement model: byte accounting + candidate frontier. Task B — see SPEC.md.

Byte accounting and flag semantics verified against the local llama.cpp checkout
(/home/rssndr/projects/llama.cpp):

- `-cmoe`/`--cpu-moe`        : keep ALL MoE expert weights in CPU
  (common/arg.cpp:2796, pushes llm_ffn_exps_cpu_override())
- `-ncmoe N`/`--n-cpu-moe N` : keep MoE expert weights of the FIRST N layers
  (layers 0..N-1) in CPU (common/arg.cpp:2803; llm_add_n_cpu_ffn_overrides
  generates per-block overrides blk.0 .. blk.N-1, common/common.h:1342)
- `-ngl N`/`--gpu-layers N`  : max number of layers to store in VRAM
  (common/arg.cpp:2854)
- `-ub N`/`--ubatch-size N`  : physical maximum batch size (common/arg.cpp:1676)
- `-ctk`/`--cache-type-k`    : KV cache data type for K (common/arg.cpp:2481)
- `-ctv`/`--cache-type-v`    : KV cache data type for V (common/arg.cpp:2494)
- `-nkvo`/`--no-kv-offload`  : KV cache on CPU instead of GPU (bool,
  all-or-nothing; common/arg.cpp:2458 -> cparams.offload_kqv = false ->
  KV cache buffer type = CPU, src/llama-kv-cache.cpp:216). This is the
  KV-to-CPU lever; `--cache-ram N` is the server *prompt* cache and does
  NOT spill KV (tools/server/server-context.cpp:1786).
- Allowed KV cache types (common/arg.cpp:281-289):
  f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1

KV cache layout (src/llama-kv-cache.cpp:209,233-234): per layer, K and V are
3D tensors [n_embd_k_gqa, kv_size, n_stream] where n_embd_k_gqa =
head_count_kv * head_dim and kv_size = ctx. Per-row bytes follow the ggml
block formula (ggml/src/ggml.c:1370 ggml_row_size asserts
ne % blck_size == 0 for quantized types), so kv_bytes() enforces that
n_embd_k_gqa is a multiple of the type's block size and raises
PlacementError otherwise.

ggml type traits (ggml/src/ggml.c:641+, block structs in
ggml/src/ggml-common.h):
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

Tensor `dims` convention (verified on real GGUFs by parsing tensor infos):
2D attention weight tensors are [n_embd, n_embd_k/v_gqa] with ne[0]
fastest-varying, e.g. qwen4 `blk.N.attn_v.weight` dims=[2048, 512] with
head_count_kv=2, value_length=256 (2*256=512). The head_dim cross-check
uses dims[-1] / head_count_kv and fails loudly on metadata/shape conflicts
(a real gemma4 file has key_length=512 but attn_k.weight dims=[1536, 256]
 implying head_dim=256).

Shared experts (v0.1): SUPPORTED. The -ncmoe/-cmoe CPU override regex
LLM_FFN_EXPS_REGEX = "\\.ffn_(up|down|gate|gate_up)_(ch|)exps"
(common/common.h:1330) matches routed `ffn_*_exps` tensors ONLY —
`ffn_*_shexp` tensors (blk.N.ffn_{gate,up,down}_shexp.weight,
src/llama-arch.cpp:608-610) are NOT covered — so shared experts stay
GPU-resident for every k. Their bytes are added to the always-resident
base (tensor inventory is ground truth: shexp tensors are counted even
if the metadata expert_shared_feed_forward_length is 0). Latent experts
/ MLA (expert_latent_length set) still raise PlacementError.

Assumptions (v0):
- KV rows are block-aligned: head_count_kv * head_dim % blck_size == 0 for
  quantized KV types (enforced in kv_bytes; ggml pads per row).
- Single sequence (-np 1); n_stream = 1.
- Compute/intermediate buffer is folded into margin_mb, not modelled
  separately.
"""

import re

_MiB = 1024 * 1024

# K/V-carrying attention tensor names (exact match): separate K or V
# weights. Fused attn_qkv.weight deliberately does NOT match — on
# qwen35moe recurrent layers it is the gated-delta-net QKV projection,
# not a KV cache (verified on Sage/Tiel tensor inventories, r17); MLA
# names (attn_kv_a_mqa etc.) are rejected in _validate_model.
# group(1) = layer index, group(2) = "k" | "v".
_ATTN_KV_RE = re.compile(r"^blk\.(\d+)\.attn_(k|v)\.weight$")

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



class PlacementError(Exception):
    """Raised on unsupported features or inconsistent model metadata."""


def _type_traits(kv_type: str) -> tuple[int, int]:
    """Return (blck_size, type_size) for a KV cache type. Fail loudly."""
    try:
        return _KV_TYPES[kv_type]
    except KeyError:
        raise PlacementError(
            f"unknown KV cache type {kv_type!r}; "
            f"allowed: {sorted(_KV_TYPES)}"
        ) from None


def attention_layers(model: dict) -> list[int]:
    """Trunk layers that carry a KV cache in the MAIN context.

    Ground truth (verified against llama.cpp source and with a memory-
    breakdown probe against the built engine, r17): the main-context
    attention filter is `il < hparams.n_layer() && !is_recr(il)`
    (llama-model.cpp, QWEN35MOE/QWEN4EXP case) — TRUNK layers only; MTP
    (nextn) layers belong to the separate draft context and are never
    attended by the trunk graph. is_recr comes from metadata
    `attention.recurrent_layers` or is derived from
    `full_attention_interval` (qwen35moe.cpp:20-26).

    Derivation order:
    1. metadata `attention.recurrent_layers` (bool array, authoritative);
    2. metadata `full_attention_interval` — derived per the engine rule
       (trunk layer i is recurrent iff (i+1) % interval != 0);
    3. tensor inventory: trunk layers with separate attn_k.weight /
       attn_v.weight (fused attn_qkv.weight does NOT count — on qwen35moe
       recurrent layers it is the gated-delta-net projection, verified on
       Sage/Tiel).

    When metadata and tensors can both determine the set they must
    agree — disagreement raises PlacementError (fail loudly, never
    guess). Raises PlacementError when nothing can determine the set.

    Matches the engine exactly on the real models (r17, probe-verified):
    Qwen4 10, Sage 10, Tiel 10 trunk KV layers (of 41/41/40 total).
    """
    L = model["block_count"]
    nextn = model.get("next_predict_count") or 0
    trunk = L - nextn
    meta = model.get("metadata", {})

    from_meta = None
    rec = meta.get("attention.recurrent_layers")
    if rec is not None:
        if not isinstance(rec, list) or len(rec) != L:
            raise PlacementError(
                f"attention.recurrent_layers must be a bool array of "
                f"length block_count ({L}), got "
                f"{type(rec).__name__} len "
                f"{len(rec) if isinstance(rec, list) else 'n/a'}"
            )
        from_meta = sorted(i for i in range(trunk) if not rec[i])
    else:
        interval = meta.get("full_attention_interval")
        if isinstance(interval, int) and interval > 0:
            # r20 review note: the (i+1) % interval rule is the
            # qwen35moe.cpp:20-26 derivation and is applied to any
            # architecture carrying this metadata key. It is only safe
            # because the tensor cross-check below raises on
            # disagreement — an architecture whose interval semantics
            # differ would fail loudly here, not silently miscount.
            from_meta = sorted(
                i for i in range(trunk) if (i + 1) % interval == 0
            )

    from_tensors = set()
    for t in model.get("tensors", []):
        m = _ATTN_KV_RE.match(t["name"])
        if m and int(m.group(1)) < trunk:
            from_tensors.add(int(m.group(1)))
    from_tensors = sorted(from_tensors)

    if from_meta is not None and from_tensors and from_meta != from_tensors:
        raise PlacementError(
            f"attention-layer mismatch: metadata implies KV layers "
            f"{from_meta} but the tensor inventory has separate "
            f"attn_k/attn_v weights on {from_tensors}; refusing to guess "
            f"which is right"
        )
    layers = from_meta if from_meta is not None else from_tensors
    if not layers:
        raise PlacementError(
            "no KV-carrying attention layers determinable (no recurrent-"
            "layer metadata and no separate attn_k/attn_v tensors); "
            "MLA-style, fused-QKV-only or otherwise unmodelled attention "
            "— KV byte math would be wrong"
        )
    return layers


def indexer_bytes(model: dict, ctx: int, kv_type: str,
                 n_layers: int | None = None) -> int:
    """QSA indexer cache bytes (qwen4exp sparse attention), r17.

    Probe-verified against the built engine (llama_get_memory_breakdown):
    on Qwen4 the ctx-linear context cost is KV (trunk attention layers
    x K+V rows) PLUS an indexer cache of 2 matrices x
    `attention.indexer.key_length` elements per token per trunk attention
    layer, at the SAME type as the main KV cache (measured: q4_0 slope
    7200 B/token = 5760 KV + 1440 indexer; q8_0 slope 13600 = 10880 +
    2720 — exact match on both). Models without indexer metadata
    return 0 (Sage/Tiel verified: slope = pure KV). The indexer cache
    follows -nkvo to CPU like the main KV cache (probe-verified: GPU
    context drops to 0 under -nkvo).

    n_layers defaults to the trunk attention-layer count (main context);
    pass the draft layer count for the MTP draft context (source-derived:
    the draft context's indexer filter covers the MTP layers,
    llama-model.cpp QWEN4EXP MTP case — not separately probe-verified).

    The recurrent (SSM) state is a separate FIXED-size-per-sequence
    allocation (measured 65-68 MiB on these models, independent of ctx
    and KV type) — not modelled here; absorbed by margin_mb.
    """
    meta = model.get("metadata", {})
    key_len = meta.get("attention.indexer.key_length")
    if not isinstance(key_len, int) or key_len <= 0:
        return 0
    blck_size, type_size = _type_traits(kv_type)
    if blck_size > 1 and key_len % blck_size != 0:
        raise PlacementError(
            f"indexer row not block-aligned for {kv_type}: "
            f"attention.indexer.key_length ({key_len}) not a multiple of "
            f"block size {blck_size}"
        )
    blocks = -(-(key_len * ctx) // blck_size)
    per_layer = 2 * blocks * type_size  # K and V indexer matrices
    n = n_layers if n_layers is not None else len(attention_layers(model))
    return n * per_layer


def slot_ctx(ctx: int, np: int) -> int:
    """Per-slot context the engine actually gives each of np slots.

    Mirrors llama-context.cpp:394-411 (engine build a4e5552db, verified
    empirically: -c 4096 -np 3 -> n_ctx_slot 1536; -c 1000 -np 3 ->
    512): the -c value is padded UP to 256, divided by n_seq_max with
    floor division, then padded UP to 256 again; the total KV pool
    becomes slot_ctx * np tokens (can exceed -c by up to ~256*np).
    Applies to explicit -np (kv_unified defaults to false then —
    common/arg.cpp: "enabled if number of slots is auto"; the picker
    always passes -np explicitly). The MTP draft context inherits the
    same per-slot size (common/speculative.cpp: cparams.n_ctx =
    llama_n_ctx(ctx_tgt), n_seq_max = n_parallel).

    Raises PlacementError on np < 1.
    """
    if np < 1:
        raise PlacementError(f"np must be >= 1, got {np}")
    pad = lambda v: -(-v // 256) * 256  # GGML_PAD(v, 256): round up
    return pad(pad(ctx) // np)


def kv_bytes(model: dict, ctx: int, kv_type: str,
             n_layers: int | None = None) -> int:
    """KV cache bytes for the given context length and KV quant type.

    Per attention layer, K holds head_count_kv * head_dim elements per token
    and V holds head_count_kv * value_length (value_length defaults to
    head_dim when the metadata key is absent) — src/llama-kv-cache.cpp:
    209-210,233-234 uses per-layer n_embd_k_gqa(il)/n_embd_v_gqa(il).
    Total elements per matrix per layer = row elements * ctx; K and V are
    sized separately.

    Layer count (r17): defaults to the number of attention layers derived
    from the tensor inventory (attention_layers) — NOT block_count, which
    overestimates KV ~3.7x on hybrid/recurrent models (real finding: Qwen4,
    Sage and Tiel are all hybrids with attention on ~1/4 of layers).
    Pass n_layers explicitly for the MTP draft model's own KV cache (v2
    spec candidates; draft layers are dense attention per qwen35moe.cpp).

    For quantized types (blck_size > 1) each row's element count must be a
    multiple of the block size — ggml allocates/pads per row
    (ggml_row_size asserts ne % blck_size == 0). Raises PlacementError
    otherwise instead of silently misestimating with a ceil over the
    flattened total.

    Single sequence (-np 1) assumed; compute buffer is not included here
    (folded into margin_mb by enumerate_candidates). The recurrent (SSM)
    state of hybrid models is a separate, fixed-size-per-sequence
    allocation (llama-memory-recurrent.cpp) that is NOT modelled — it is
    independent of ctx and absorbed by margin_mb (documented in NOTES.md).
    """
    hkv = model["head_count_kv"]
    if not isinstance(hkv, int) or not isinstance(model["head_dim"], int):
        raise PlacementError(
            f"head_count_kv/head_dim must be ints, got "
            f"{hkv!r}/{model['head_dim']!r} (per-layer arrays are rejected "
            "at ingest)"
        )
    v_dim = model.get("value_length") or model["head_dim"]
    blck_size, type_size = _type_traits(kv_type)

    def row_bytes(row_elems: int, what: str) -> int:
        if blck_size > 1 and row_elems % blck_size != 0:
            raise PlacementError(
                f"KV row not block-aligned for {kv_type}: {what} row is "
                f"{row_elems} elements, not a multiple of block size "
                f"{blck_size}; ggml pads per row so the byte estimate would "
                f"be wrong"
            )
        blocks = -(-(row_elems * ctx) // blck_size)  # ceil division
        return blocks * type_size

    k_row = hkv * model["head_dim"]
    v_row = hkv * v_dim
    per_layer = row_bytes(k_row, "K") + row_bytes(v_row, "V")
    n = n_layers if n_layers is not None else len(attention_layers(model))
    return n * per_layer


def _cross_check_head_dim(model: dict) -> None:
    """Cross-check metadata head_dim against attention tensor shapes.

    For 2D attn_k/attn_v weight tensors the GGUF dims are
    [n_embd, n_embd_k/v_gqa] (ne[0] fastest-varying), so dims[-1] is the
    output dim = head_count_kv * head_dim (K) or head_count_kv *
    value_length (V). On mismatch raise PlacementError with both values —
    fail loudly, never guess (a real gemma4 GGUF has metadata
    key_length=512 while attn_k.weight dims imply head_dim=256).

    Exact suffix match only (r17): the previous substring check
    ("attn_k" in name) also matched MLA names like attn_kv_a_mqa.weight,
    producing a misleading head_dim error instead of the clear MLA
    rejection in _validate_model. Fused attn_qkv.weight is excluded here
    (its output dim is q+k+v, not a single K/V row).
    """
    hkv = model["head_count_kv"]
    k_dim = hkv * model["head_dim"]
    v_dim = hkv * (model.get("value_length") or model["head_dim"])
    for t in model["tensors"]:
        m = _ATTN_KV_RE.match(t["name"])
        if not m:
            continue
        dims = t.get("dims")
        if not dims or len(dims) != 2:
            continue  # 1D norm/bias tensors carry no head_dim signal
        out_dim = dims[-1]
        expected = k_dim if m.group(2) == "k" else v_dim
        if out_dim != expected:
            if hkv and out_dim % hkv == 0:
                implied = out_dim // hkv
            else:
                implied = f"non-integer ({out_dim}/{hkv})"
            raise PlacementError(
                f"head_dim mismatch: metadata head_dim={model['head_dim']} "
                f"(head_count_kv={hkv}) implies attn_{m.group(2)} output dim "
                f"{expected} but tensor {t['name']!r} has output dim "
                f"{out_dim} (implies head_dim={implied})"
            )


def _validate_model(model: dict) -> None:
    """Fail loudly on architecture features v0 does not model.

    Shared experts are supported (v0.1): ffn_*_shexp tensors are not
    covered by the -ncmoe/-cmoe overrides, so they stay GPU-resident for
    every k and their bytes join the resident base. Latent experts / MLA
    are still rejected.

    r17 guards (external review findings, verified against llama.cpp
    source and real GGUFs):
    - MLA (DeepSeek-style): flagged by attention.kv_lora_rank /
      q_lora_rank, NOT only expert_latent_length. Rejected here with a
      clear message before the head_dim cross-check can produce a
      misleading error.
    - Sliding-window attention (SWA): attention.sliding_window present
      (gemma3/gemma4/gpt-oss class). Windowed layers hold only the
      window, and some archs share KV across layers (gemma4
      kv_source_impl) — the uniform per-layer KV math would be wrong.
    - Hybrid/recurrent models are NOT rejected: attention_layers()
      derives the KV-carrying layer set from the tensor inventory, which
      matches the engine's attention filter exactly (verified on Qwen4,
      Sage, Tiel). Their fixed-size recurrent (SSM) state is a documented
      omission absorbed by margin_mb.
    """
    metadata = model.get("metadata", {})
    if metadata.get("attention.kv_lora_rank") is not None \
            or metadata.get("attention.q_lora_rank") is not None:
        raise PlacementError(
            "MLA attention (attention.kv_lora_rank/q_lora_rank set, "
            "DeepSeek-style) is not modelled; KV byte math would be wrong"
        )
    if model.get("expert_latent_length") is not None:
        raise PlacementError(
            "latent experts / MLA (expert_latent_length set) are not modelled "
            "in v0; KV byte math would be wrong"
        )
    if metadata.get("attention.sliding_window") is not None:
        raise PlacementError(
            "sliding-window attention (attention.sliding_window set) is not "
            "modelled; windowed layers hold only the window and some "
            "architectures share KV across layers, so the uniform per-layer "
            "KV math would be wrong"
        )
    known_groups = {"embd", "attn", "expert", "shared_expert", "other"}
    for t in model["tensors"]:
        if t["group"] not in known_groups:
            raise PlacementError(
                f"unknown tensor group {t['group']!r} in {t['name']!r}"
            )
    if model.get("expert_count", 0) == 0:
        raise PlacementError("not an MoE model: expert_count == 0")
    if not any(t["group"] == "expert" for t in model["tensors"]):
        raise PlacementError("not an MoE model: no expert-group tensors")
    _cross_check_head_dim(model)


SPEC_VARIANTS = {
    "off": [],
    "mtp1cpu": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1",
                "--spec-draft-cpu-moe"],
    "mtp3cpu": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
                "--spec-draft-cpu-moe"],
    "mtp3gpu": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
}
"""v2 spec-decode variants (MTP draft). Verified against the distro
binary's --help (10015): --spec-type draft-mtp, --spec-draft-n-max N,
--spec-draft-cpu-moe (-cmoed). Scout results (NOTES.md): mtp3cpu gave
+33% decode t/s over off on Sage-A1.5; draft GPU ~= draft CPU."""


def _placement_flags(k: int, L: int, ub: int, kv_type: str) -> list[str]:
    """Canonical flag list for ncmoe=k (verified against arg.cpp).

    k=0   -> -ngl L+1 only (all experts on GPU)
    0<k<L -> -ngl L+1 -ncmoe k (first k layers' experts on CPU)
    k=L   -> -ngl L+1 -cmoe (all experts on CPU)

    -ngl is L+1 (r18): the engine caps n_gpu_layers at n_layer_all+1
    anyway (llama-model.cpp act_gpu_layers), so L+1 means "all layers"
    for any model size — a fixed value like 99 would silently leave
    layers on CPU for models with more than 99 blocks.

    -nkvo is a run-level base flag added by cli, NOT part of the
    per-candidate flags.
    """
    ngl = str(L + 1)
    if k == 0:
        flags = ["-ngl", ngl]
    elif k == L:
        flags = ["-ngl", ngl, "-cmoe"]
    else:
        flags = ["-ngl", ngl, "-ncmoe", str(k)]
    flags += ["-ub", str(ub), "--cache-type-k", kv_type, "--cache-type-v", kv_type]
    return flags


def find_cpu_tensor_stems(model: dict, min_bytes: int) -> list[dict]:
    """Large always-resident global tensors worth offering as -ot CPU variants.

    Considers global tensors (layer is None) in the embd/other groups —
    the tensors every decode step needs and no -ngl/-ncmoe flag moves.
    Grouped by name stem (trailing .weight/.bias stripped); stems whose
    total bytes reach min_bytes are returned, largest first, as
    {"stem", "pattern", "bytes"}. The pattern relies on regex_search
    semantics (verified src/llama-model-loader.cpp:1393 in llama.cpp:
    std::regex_search(tensor_name, pattern)), so the bare stem matches
    '<stem>.weight' — the same form as a hand-written
    '-ot per_layer_token_embd=CPU'.

    Per-layer tensors are deliberately out of scope (offloading e.g. all
    attention would change decode fundamentally; that is a different
    feature). Combinations of multiple stems are not enumerated.

    token_embd.weight is skipped: the engine always keeps the input
    embedding on CPU (llama-model.cpp dev_input = cpu_dev), so an
    '-ot token_embd=CPU' variant would be a no-op duplicate (r17).
    """
    stems = {}
    for t in model["tensors"]:
        if t.get("layer") is not None or t["group"] not in ("embd", "other"):
            continue
        if t["name"] == "token_embd.weight":
            continue  # always CPU-resident in the engine — no-op override
        stem = t["name"]
        for suffix in (".weight", ".bias"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        entry = stems.setdefault(stem, {"stem": stem, "pattern": stem, "bytes": 0})
        entry["bytes"] += t["n_bytes"]
    return sorted((e for e in stems.values() if e["bytes"] >= min_bytes),
                  key=lambda e: -e["bytes"])


def enumerate_candidates(model: dict, *, vram_cap_mb: int, ctx: int,
                         ub_grid: list[int], kv_grid: list[str],
                         nkvo: bool = False, margin_mb: int = 512,
                         spec_grid: list[str] | None = None,
                         kv_spill: bool = False,
                         cpu_tensors: bool = False,
                         cpu_tensor_min_bytes: int = 512 * 1024 ** 2,
                         draft_cache_type_flags: bool = False,
                         np: int = 1) -> list[dict]:
    """Enumerate the ncmoe × ub × KV (× spec) frontier per SPEC.md Interface 2.

    Emits every candidate (feasible or not) with canonical flags.
    Raises PlacementError on latent experts, dense models, head_dim
    metadata/shape mismatches, unaligned KV rows, unknown spec variants,
    and spec variants requested for a model without an MTP draft
    (next_predict_count == 0). Shared experts are
    supported: their bytes are GPU-resident for every k (the -ncmoe/-cmoe
    override regex covers routed experts only) and are included in the
    resident base.

    Budget: resident(k) + KV_vram + draft_KV_vram + margin <= vram_cap,
    where resident(k) = (L−k)·expert_bytes + attn + embd + other +
    shared_expert (first k layers' routed experts on CPU via -ncmoe k /
    -cmoe; shared experts stay on GPU for every k), KV_vram =
    kv_bytes(...) or 0 when nkvo=True (KV cache entirely on CPU via
    -nkvo; recorded in the candidate's kv_location field), and
    draft_KV_vram = the MTP draft context's own KV cache
    (kv_bytes over next_predict_count layers **at f16** — the draft
    context's cache type is always f16 regardless of --cache-type-k/v,
    source- and live-verified r19; see the comment at the call site) for
    spec variants != "off"
    (0 for "off"; also 0 under nkvo). -nkvo is a run-level base flag
    added by cli, not a per-candidate flag.

    spec_grid (v2 part 1): list of variant names from SPEC_VARIANTS,
    default ["off"]. Spec variants multiply the grid innermost
    (k → ub → kv → spec). The MTP draft weights themselves (nextn.*
    tensors) are tiny and already counted in the resident "other" group;
    the draft compute graph is engine-internal and covered by margin_mb
    (the v2 scout measured a 1846 MiB graph buffer at -c 262144 — large
    ctx + spec can OOM even when this budget says fits; bench records
    such failures honestly as error records).

    Assumptions: compute buffer folded into margin_mb. np (v3 part 2,
    r25): the server runs np slots with explicit -np (kv_unified=false,
    engine-verified); each slot gets slot_ctx(ctx, np) tokens and the
    context caches (main KV + indexer, and the MTP draft's own) scale
    as np * bytes(slot_ctx) — see slot_ctx() for the verified engine
    semantics. The per-request decode ceiling is NOT np-scaled (one
    request reads only its own slot's cache).

    kv_spill (opt-in, v2.2): when a candidate fails ONLY because the KV
    cache overflows VRAM (resident + margin still fit), it is emitted as
    fits=true with kv_location="ram-spill" — engines with auto-KV-offload
    load it with KV in system RAM (verified on distro 10015: VRAM flat
    during a 2048-token generation at -c 262144). Off by default: engines
    without auto-offload OOM at load. Note load-time VRAM need on such
    engines is resident + compute buffers (which scale with ctx/batch/fa
    and can reach ~4 GiB at -c 262144 -b 4096), NOT the KV size.

    cpu_tensors (opt-in, v2.3): auto-detect large always-resident global
    tensors (find_cpu_tensor_stems, >= cpu_tensor_min_bytes) and emit one
    extra variant per stem with '-ot <stem>=CPU' flags and the stem's
    exact bytes subtracted from the resident base — e.g. Qwen4's 10.73 GiB
    per_layer_token_embd, which no -ngl/-ncmoe flag moves. Off by default.
    Per-token RAM reads for embedding lookups (one row per token) are
    negligible next to expert streaming, so ceiling annotation is
    unaffected; RAM capacity itself is not modeled. Combinations of
    multiple stems are not enumerated.
    """
    _validate_model(model)
    spec_grid = list(spec_grid) if spec_grid else ["off"]
    for variant in spec_grid:
        if variant not in SPEC_VARIANTS:
            raise PlacementError(
                f"unknown spec variant {variant!r}; expected one of "
                f"{sorted(SPEC_VARIANTS)}"
            )
    if any(v != "off" for v in spec_grid) and not model.get("next_predict_count"):
        raise PlacementError(
            "spec variants require an MTP draft model "
            "(next_predict_count == 0 for this model)"
        )
    L = model["block_count"]
    n_draft_layers = model.get("next_predict_count") or 0
    trunk = L - n_draft_layers

    vram_cap_bytes = vram_cap_mb * _MiB
    margin_bytes = margin_mb * _MiB

    # GPU-resident weight bytes for -ncmoe k under a spec variant (r17,
    # probe-verified against the built engine's memory breakdown):
    # - routed experts of the first k layers are on CPU (-ncmoe k / -cmoe);
    # - MTP (nextn) layer tensors are IGNORED by the engine when spec
    #   decoding is off ("model has unused tensor blk.40.*" warnings) —
    #   excluded for the "off" variant (Qwen4: 566 MiB overestimate
    #   before this fix);
    # - with --spec-draft-cpu-moe (mtp*cpu variants) the draft's MoE
    #   weights stay on CPU; other draft tensors follow -ngl.
    def resident_for(k: int, variant: str) -> int:
        total = 0
        for t in model["tensors"]:
            layer = t["layer"]
            is_mtp = layer is not None and layer >= trunk
            if t["name"] == "token_embd.weight":
                # The input embedding is ALWAYS kept on CPU by the engine,
                # regardless of -ngl (llama-model.cpp: "there is very little
                # benefit to offloading the input layer, so always keep it
                # on the CPU", dev_input = cpu_dev). Probe-verified r17:
                # Qwen4 resident 3181 -> 2848 MiB, matching the engine's
                # CUDA model buffer exactly.
                continue
            if variant == "off" and is_mtp:
                continue
            if t["group"] == "expert" and layer is not None:
                if layer < k:
                    continue
                if is_mtp and variant in ("mtp1cpu", "mtp3cpu"):
                    continue
            total += t["n_bytes"]
        return total

    # [None] = base variant; each detected stem adds a '-ot <stem>=CPU'
    # variant innermost in the grid.
    cpu_stems = ([None] + find_cpu_tensor_stems(model, cpu_tensor_min_bytes)
                 if cpu_tensors else [None])

    seq = slot_ctx(ctx, np)
    candidates = []
    cid = 0
    for k in range(L + 1):
        for ub in ub_grid:
            for kv_type in kv_grid:
                # r25: np slots, each with slot_ctx tokens — the engine
                # allocates np * bytes(slot_ctx) for the context caches
                kv = np * kv_bytes(model, seq, kv_type)
                idx = np * indexer_bytes(model, seq, kv_type)
                # main-context cache bytes (KV + QSA indexer); nkvo=True
                # moves the whole context cache to CPU (-nkvo, probe-
                # verified r17), excluded from the VRAM budget.
                ctx_cache = kv + idx
                ctx_vram = 0 if nkvo else ctx_cache
                for variant in spec_grid:
                    resident_bytes = resident_for(k, variant)
                    for stem in cpu_stems:
                        cid += 1
                        stem_bytes = stem["bytes"] if stem else 0
                        # resident with the stem's tensors moved to CPU (-ot)
                        resident = resident_bytes - stem_bytes
                        # Draft cache type (r19, r20): the engine's draft
                        # params default cache_type_k/v to GGML_TYPE_F16
                        # (common.h:365,617) and common_base_params_to_
                        # speculative copies them into the draft context
                        # params (common/speculative.cpp:3189-3190, called
                        # from server-context.cpp:1375) — live-verified on
                        # Sage @262k q8_0: the draft KV alloc that OOMed was
                        # exactly 512 MiB = 1 layer f16, not the 285 MiB
                        # q8_0 would give. Engines WITH -ctkd/-ctvd
                        # (--cache-type-k/v-draft, common/arg.cpp:4173-4182)
                        # let the tool set the draft type explicitly, so
                        # draft_cache_type_flags=True sizes the draft cache
                        # at the candidate's KV type and emits the flags;
                        # without them the f16 default is assumed (r19).
                        # The draft indexer cache follows the same context
                        # cache type. -nkvo IS inherited by the draft context
                        # (not overridden in common_base_params_to_speculative),
                        # so draft_vram stays 0 under nkvo.
                        draft_type = kv_type if draft_cache_type_flags else "f16"
                        draft_kv = (np * kv_bytes(model, seq, draft_type,
                                                   n_layers=n_draft_layers)
                                    if variant != "off" else 0)
                        draft_idx = (np * indexer_bytes(model, seq, draft_type,
                                                        n_layers=n_draft_layers)
                                     if variant != "off" else 0)
                        draft_cache = draft_kv + draft_idx
                        draft_vram = 0 if nkvo else draft_cache
                        total_bytes = resident_bytes + ctx_cache + draft_cache
                        vram_needed = (resident + ctx_vram + draft_vram
                                       + margin_bytes)
                        fits = vram_needed <= vram_cap_bytes
                        kv_location = "cpu" if nkvo else "vram"
                        notes = ""
                        if not fits and kv_spill and not nkvo and \
                                resident + margin_bytes <= vram_cap_bytes:
                            # Weights + margin fit; only the KV cache overflows
                            # VRAM. Engines with auto-KV-offload (verified on the
                            # distro build 10015: VRAM stays flat during generation
                            # at -c 262144, KV writes land in RAM) load this config
                            # with the KV cache in system RAM. Opt-in because
                            # engines without auto-offload OOM at load — bench
                            # records such failures honestly as error records.
                            fits = True
                            kv_location = "ram-spill"
                            notes = (
                                f"context cache {ctx_vram/_MiB:.0f} MiB"
                                + (f" (KV {kv/_MiB:.0f} + indexer "
                                   f"{idx/_MiB:.0f})" if idx else "")
                                + (f" + draft {draft_vram/_MiB:.0f} MiB"
                                   if draft_vram else "")
                                + " exceeds VRAM headroom; loads with the cache "
                                  "in RAM on engines with auto-KV-offload "
                                  "(verified on distro 10015). Compute buffers "
                                  "scale with ctx/batch/fa and must fit within "
                                  "margin_mb."
                            )
                        if fits:
                            flags = (_placement_flags(k, L, ub, kv_type)
                                     + SPEC_VARIANTS[variant])
                            if variant != "off" and draft_cache_type_flags:
                                # set the draft KV type explicitly so the
                                # sized draft cache matches what loads
                                flags += ["-ctkd", kv_type, "-ctvd", kv_type]
                            if stem:
                                flags += ["-ot", f"{stem['pattern']}=CPU"]
                        else:
                            flags = []
                            shortfall_mb = (vram_needed - vram_cap_bytes) / _MiB
                            notes = (
                                f"infeasible: resident {resident/_MiB:.0f} MiB + "
                                f"context cache {ctx_vram/_MiB:.0f} MiB"
                                + (f" + draft {draft_vram/_MiB:.0f} MiB"
                                   if draft_vram else "")
                                + f" (vram-side) + margin "
                                f"{margin_mb} MiB exceeds cap {vram_cap_mb} MiB by "
                                f"{shortfall_mb:.0f} MiB"
                            )
                        candidates.append({
                            "id": cid,
                            "ncmoe": k,
                            "ngl": L + 1,
                            "ub": ub,
                            "kv": kv_type,
                            "spec": variant,
                            "cpu_tensors": stem["stem"] if stem else None,
                            "ctx": ctx,
                            "np": np,
                            "slot_ctx": seq,
                            "fits": fits,
                            "resident_bytes": resident,
                            "kv_bytes": kv,
                            "indexer_bytes": idx,
                            "draft_kv_bytes": draft_kv,
                            "draft_kv_type": (draft_type if variant != "off"
                                              else None),
                            "draft_indexer_bytes": draft_idx,
                            "total_bytes": total_bytes,
                            "vram_cap_bytes": vram_cap_bytes,
                            "kv_location": kv_location,
                            "flags": flags,
                            "notes": notes,
                        })
    return candidates
