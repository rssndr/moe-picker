"""Placement model: byte accounting + candidate frontier. Task B — see V0-BUILD.md.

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


def kv_bytes(model: dict, ctx: int, kv_type: str,
             n_layers: int | None = None) -> int:
    """KV cache bytes for the given context length and KV quant type.

    Per layer, K and V each hold head_count_kv * head_dim elements per
    token (src/llama-kv-cache.cpp:209,233-234). Total elements per layer
    per matrix = head_count_kv * head_dim * ctx; K and V double that.

    For quantized types (blck_size > 1) the per-row element count
    n_embd_k_gqa = head_count_kv * head_dim must be a multiple of the
    block size — ggml allocates/pads per row (ggml_row_size asserts
    ne % blck_size == 0). Raises PlacementError otherwise instead of
    silently misestimating with a ceil over the flattened total.

    Single sequence (-np 1) assumed; compute buffer is not included here
    (folded into margin_mb by enumerate_candidates). n_layers defaults to
    the model's block_count; pass next_predict_count for the MTP draft
    model's own KV cache (v2 spec candidates).
    """
    blck_size, type_size = _type_traits(kv_type)
    n_embd_k_gqa = model["head_count_kv"] * model["head_dim"]
    if blck_size > 1 and n_embd_k_gqa % blck_size != 0:
        raise PlacementError(
            f"KV row not block-aligned for {kv_type}: head_count_kv "
            f"({model['head_count_kv']}) * head_dim ({model['head_dim']}) = "
            f"{n_embd_k_gqa} elements per row, not a multiple of block size "
            f"{blck_size}; ggml pads per row so the byte estimate would be "
            f"wrong"
        )
    elements_per_matrix = n_embd_k_gqa * ctx
    blocks = -(-elements_per_matrix // blck_size)  # ceil division
    per_layer = 2 * blocks * type_size  # K + V
    return (n_layers if n_layers is not None else model["block_count"]) * per_layer


def _cross_check_head_dim(model: dict) -> None:
    """Cross-check metadata head_dim against attention tensor shapes.

    For 2D attn_k/attn_v weight tensors the GGUF dims are
    [n_embd, n_embd_k/v_gqa] (ne[0] fastest-varying), so dims[-1] is the
    output dim = head_count_kv * head_dim. On mismatch raise PlacementError
    with both values — fail loudly, never guess (a real gemma4 GGUF has
    metadata key_length=512 while attn_k.weight dims imply head_dim=256).
    """
    hkv = model["head_count_kv"]
    hkd = hkv * model["head_dim"]
    for t in model["tensors"]:
        if t["group"] != "attn":
            continue
        name = t["name"]
        if "attn_k" not in name and "attn_v" not in name:
            continue
        dims = t.get("dims")
        if not dims or len(dims) != 2:
            continue  # 1D norm/bias tensors carry no head_dim signal
        out_dim = dims[-1]
        if out_dim != hkd:
            if hkv and out_dim % hkv == 0:
                implied = out_dim // hkv
            else:
                implied = f"non-integer ({out_dim}/{hkv})"
            raise PlacementError(
                f"head_dim mismatch: metadata head_dim={model['head_dim']} "
                f"(head_count_kv={hkv} -> expected attn_k/v output dim {hkd}) "
                f"but tensor {name!r} has output dim {out_dim} "
                f"(implies head_dim={implied})"
            )


def _validate_model(model: dict) -> None:
    """Fail loudly on architecture features v0 does not model.

    Shared experts are supported (v0.1): ffn_*_shexp tensors are not
    covered by the -ncmoe/-cmoe overrides, so they stay GPU-resident for
    every k and their bytes join the resident base. Latent experts / MLA
    are still rejected.
    """
    if model.get("expert_latent_length") is not None:
        raise PlacementError(
            "latent experts / MLA (expert_latent_length set) are not modelled "
            "in v0; KV byte math would be wrong"
        )
    if model.get("expert_count", 0) == 0:
        raise PlacementError("not an MoE model: expert_count == 0")
    if not any(t["group"] == "expert" for t in model["tensors"]):
        raise PlacementError("not an MoE model: no expert-group tensors")
    _cross_check_head_dim(model)


def _layer_bytes(model: dict) -> tuple[list[int], list[int], int, int, int]:
    """Sum tensor n_bytes by group and layer.

    Returns (attn_per_layer, expert_per_layer, embd_bytes, other_bytes,
    shared_bytes_total). attn/expert lists are indexed by layer (length =
    block_count).

    Shared-expert bytes are collected as a single TOTAL, not per-layer:
    the -ncmoe/-cmoe override regex matches routed `ffn_*_exps` tensors
    only (common/common.h:1330), so shared experts are GPU-resident for
    every k and only the k-independent total enters the resident base.
    Tensor inventory is ground truth — shexp tensors are counted even
    when metadata expert_shared_feed_forward_length is 0.
    """
    L = model["block_count"]
    attn = [0] * L
    expert = [0] * L
    embd = 0
    other = 0
    shared = 0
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
            shared += n
        else:
            raise PlacementError(f"unknown tensor group {group!r} in {t['name']!r}")
    return attn, expert, embd, other, shared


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

    k=0   -> -ngl 99 only (all experts on GPU)
    0<k<L -> -ngl 99 -ncmoe k (first k layers' experts on CPU)
    k=L   -> -ngl 99 -cmoe (all experts on CPU)

    -nkvo is a run-level base flag added by cli, NOT part of the
    per-candidate flags.
    """
    if k == 0:
        flags = ["-ngl", str(_NGL)]
    elif k == L:
        flags = ["-ngl", str(_NGL), "-cmoe"]
    else:
        flags = ["-ngl", str(_NGL), "-ncmoe", str(k)]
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
    """
    stems = {}
    for t in model["tensors"]:
        if t.get("layer") is not None or t["group"] not in ("embd", "other"):
            continue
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
                         cpu_tensor_min_bytes: int = 512 * 1024 ** 2) -> list[dict]:
    """Enumerate the ncmoe × ub × KV (× spec) frontier per V0-BUILD.md Interface 2.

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
    draft_KV_vram = the MTP draft model's own KV cache
    (kv_bytes over next_predict_count layers) for spec variants != "off"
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

    Assumptions: single sequence (-np 1); compute buffer folded into
    margin_mb.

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
    attn, expert, embd, other, shared = _layer_bytes(model)

    vram_cap_bytes = vram_cap_mb * _MiB
    margin_bytes = margin_mb * _MiB

    # GPU-resident weight bytes per k: attn (all layers) + embd + other
    # + shared_expert (all layers, k-independent) + expert bytes for
    # layers k..L-1 (routed experts of the first k layers on CPU).
    attn_total = sum(attn)
    base_resident = attn_total + embd + other + shared
    # suffix_expert[k] = sum of expert bytes for layers k..L-1
    suffix_expert = [0] * (L + 1)
    for k in range(L - 1, -1, -1):
        suffix_expert[k] = suffix_expert[k + 1] + expert[k]

    # [None] = base variant; each detected stem adds a '-ot <stem>=CPU'
    # variant innermost in the grid.
    cpu_stems = ([None] + find_cpu_tensor_stems(model, cpu_tensor_min_bytes)
                 if cpu_tensors else [None])

    candidates = []
    cid = 0
    for k in range(L + 1):
        resident_bytes = base_resident + suffix_expert[k]
        for ub in ub_grid:
            for kv_type in kv_grid:
                kv = kv_bytes(model, ctx, kv_type)
                # nkvo=True: entire KV cache on CPU (-nkvo), excluded from
                # the VRAM budget.
                kv_vram = 0 if nkvo else kv
                for variant in spec_grid:
                    for stem in cpu_stems:
                        cid += 1
                        stem_bytes = stem["bytes"] if stem else 0
                        # resident with the stem's tensors moved to CPU (-ot)
                        resident = resident_bytes - stem_bytes
                        draft_kv = (kv_bytes(model, ctx, kv_type,
                                             n_layers=n_draft_layers)
                                    if variant != "off" else 0)
                        draft_kv_vram = 0 if nkvo else draft_kv
                        total_bytes = resident_bytes + kv + draft_kv
                        vram_needed = (resident + kv_vram + draft_kv_vram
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
                                f"KV {kv_vram/_MiB:.0f} MiB"
                                + (f" + draft KV {draft_kv_vram/_MiB:.0f} MiB"
                                   if draft_kv_vram else "")
                                + " exceeds VRAM headroom; loads with KV in RAM on "
                                  "engines with auto-KV-offload (verified on distro "
                                  "10015). Compute buffers scale with ctx/batch/fa "
                                  "and must fit within margin_mb."
                            )
                        if fits:
                            flags = (_placement_flags(k, L, ub, kv_type)
                                     + SPEC_VARIANTS[variant])
                            if stem:
                                flags += ["-ot", f"{stem['pattern']}=CPU"]
                        else:
                            flags = []
                            shortfall_mb = (vram_needed - vram_cap_bytes) / _MiB
                            notes = (
                                f"infeasible: resident {resident/_MiB:.0f} MiB + "
                                f"KV {kv_vram/_MiB:.0f} MiB"
                                + (f" + draft KV {draft_kv_vram/_MiB:.0f} MiB"
                                   if draft_kv_vram else "")
                                + f" (vram-side) + margin "
                                f"{margin_mb} MiB exceeds cap {vram_cap_mb} MiB by "
                                f"{shortfall_mb:.0f} MiB"
                            )
                        candidates.append({
                            "id": cid,
                            "ncmoe": k,
                            "ngl": _NGL,
                            "ub": ub,
                            "kv": kv_type,
                            "spec": variant,
                            "cpu_tensors": stem["stem"] if stem else None,
                            "ctx": ctx,
                            "fits": fits,
                            "resident_bytes": resident,
                            "kv_bytes": kv,
                            "draft_kv_bytes": draft_kv,
                            "total_bytes": total_bytes,
                            "vram_cap_bytes": vram_cap_bytes,
                            "kv_location": kv_location,
                            "flags": flags,
                            "notes": notes,
                        })
    return candidates
