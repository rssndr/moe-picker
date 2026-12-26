"""GGUF ingest: metadata parsing + file identity. Task A — see SPEC.md.

Ground truth, verified against the local llama.cpp checkout
(/home/rssndr/projects/llama.cpp) — nothing here is from memory:

- GGUF header / KV / tensor-info layout, accepted versions (2 and 3 only;
  v1 is rejected, >3 is rejected), string encoding (uint64 length + bytes,
  no NUL terminator), `general.alignment` (uint32, power of two, default 32):
  ggml/include/gguf.h and ggml/src/gguf.cpp.
- ggml type ids: ggml/include/ggml.h `enum ggml_type`.
- (block_size, type_size) per type id: ggml/src/ggml.c `type_traits[]`,
  cross-checked against the QK_* constants and `static_assert(sizeof(block_*))`
  in ggml/src/ggml-common.h and against gguf-py/gguf/constants.py
  `GGML_QUANT_SIZES` — all three sources agree. Removed type ids
  (4, 5, 31, 32, 33, 36, 37, 38) have block size 0 and are rejected by
  gguf.cpp, so they are unknown here too.
- Metadata key names (`general.architecture`, `<arch>.block_count`,
  `<arch>.expert_count`, `<arch>.attention.head_count`,
  `<arch>.nextn_predict_layers`, ...): src/llama-arch.cpp `LLM_KV_NAMES`.
- Known architecture names: src/llama-arch.cpp `LLM_ARCH_NAMES` (190 names).
- Tensor name patterns: src/llama-arch.cpp `LLM_TENSOR_NAMES`.

Interface 1 (model.json) notes / interpretation decisions:

- `metadata` contains every KV pair of every shard, merged. Keys prefixed
  with `<arch>.` have that prefix stripped; `general.*` / `tokenizer.*` keys
  keep their full names. Shard-local `split.*` keys are excluded (they
  describe the shard, not the model); `split.count` / `split.no` are
  validated for consistency instead.
- Typed top-level fields come from the stripped metadata. Fields whose
  absence semantically means zero (expert_count, expert_used_count,
  expert_shared_feed_forward_length, next_predict_count — matching the 0
  defaults in the SPEC.md Interface 1 example) default to 0 when the
  key is absent; shape parameters that only some architectures have
  (expert_feed_forward_length, expert_latent_length) and the always-
  present LLM dims (block_count, context_length, embedding_length,
  head_count, head_count_kv) are null when absent, per "missing optional
  keys -> null".
- `head_dim` is derived: `<arch>.attention.key_length` if present, else
  embedding_length // head_count when both are present and divide evenly,
  else null. `value_length` carries `<arch>.attention.value_length`
  (null when absent; consumers fall back to `head_dim` for the V cache).
- Per-layer array values for attention.head_count/_kv, key_length or
  value_length raise ModelError at ingest (not modelled; r17).
- Each tensor record carries `dims` (the GGUF dimension array, ne[0]
  fastest-varying) so consumers can cross-check `head_dim` against
  attention tensor shapes (Interface 1 r3).
- `size_bytes` is the sum of all shard file sizes (total model bytes).
- `combined_sha256` = sha256 hex digest of the ASCII string formed by
  concatenating the per-shard hex digests in shard order, i.e.
  `sha256("".join(shard_hex_digests).encode("ascii")).hexdigest()`.
- `file_identity` returns absolute shard paths. A missing primary file
  propagates FileNotFoundError; a missing shard in an otherwise complete
  `-000NN-of-000MM` set raises ModelError.
"""

import hashlib
import os
import re
import struct


class ModelError(Exception):
    """Raised on unknown architecture, unknown ggml type, unclassifiable
    tensor name, or truncated/malformed file. Never guess byte math."""


# ---------------------------------------------------------------------------
# ggml type table — verified against ggml/include/ggml.h (enum ids),
# ggml/src/ggml.c (type_traits), ggml/src/ggml-common.h (QK_* + static_asserts)
# and gguf-py/gguf/constants.py (GGML_QUANT_SIZES). All agree.
# id -> (type_name, block_size, type_size)
# ---------------------------------------------------------------------------
GGML_TYPES = {
    0:   ("f32",      1,   4),
    1:   ("f16",      1,   2),
    2:   ("q4_0",    32,  18),
    3:   ("q4_1",    32,  20),
    6:   ("q5_0",    32,  22),
    7:   ("q5_1",    32,  24),
    8:   ("q8_0",    32,  34),
    9:   ("q8_1",    32,  36),
    10:  ("q2_K",   256,  84),
    11:  ("q3_K",   256, 110),
    12:  ("q4_K",   256, 144),
    13:  ("q5_K",   256, 176),
    14:  ("q6_K",   256, 210),
    15:  ("q8_K",   256, 292),
    16:  ("iq2_xxs", 256,  66),
    17:  ("iq2_xs",  256,  74),
    18:  ("iq3_xxs", 256,  98),
    19:  ("iq1_s",   256,  50),
    20:  ("iq4_nl",   32,  18),
    21:  ("iq3_s",   256, 110),
    22:  ("iq2_s",   256,  82),
    23:  ("iq4_xs",  256, 136),
    24:  ("i8",        1,   1),
    25:  ("i16",       1,   2),
    26:  ("i32",       1,   4),
    27:  ("i64",       1,   8),
    28:  ("f64",       1,   8),
    29:  ("iq1_m",   256,  56),
    30:  ("bf16",      1,   2),
    34:  ("tq1_0",   256,  54),
    35:  ("tq2_0",   256,  66),
    39:  ("mxfp4",    32,  17),
    40:  ("nvfp4",    64,  36),
    41:  ("q1_0",    128,  18),
    42:  ("q2_0",     64,  18),
    43:  ("f8_e4m3",   1,   1),
    143: ("ptq1_0",  128,  28),
}

# GGUF metadata value types (ggml/include/gguf.h enum gguf_type):
# id -> (struct format char, size) for fixed-size scalars.
_GGUF_SCALAR_TYPES = {
    0: ("B", 1),   # uint8
    1: ("b", 1),   # int8
    2: ("H", 2),   # uint16
    3: ("h", 2),   # int16
    4: ("I", 4),   # uint32
    5: ("i", 4),   # int32
    6: ("f", 4),   # float32
    7: ("B", 1),   # bool (stored as int8 per gguf.h)
    10: ("Q", 8),  # uint64
    11: ("q", 8),  # int64
    12: ("d", 8),  # float64
}
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9

_GGUF_MAGIC = b"GGUF"
_GGUF_VERSIONS = (2, 3)          # gguf.cpp rejects v1 and > GGUF_VERSION(3)
_GGUF_DEFAULT_ALIGNMENT = 32     # GGUF_DEFAULT_ALIGNMENT
_GGUF_MAX_DIMS = 4               # GGML_MAX_DIMS
_GGUF_MAX_NAME = 64              # GGML_MAX_NAME

# Known architecture names — extracted verbatim from src/llama-arch.cpp
# LLM_ARCH_NAMES (all entries except the "(unknown)" sentinel).
KNOWN_ARCHITECTURES = frozenset({
    'afmoe', 'aion', 'apertus', 'arcee', 'arctic', 'arwkv7', 'baichuan',
    'bailingmoe', 'bailingmoe2', 'bailingmoe3', 'beam', 'bert', 'bienenelfe1',
    'bitnet', 'bloom', 'chameleon', 'chatglm', 'clef', 'clef-omni', 'clef2',
    'clip', 'clover_moe', 'codeshell', 'cogvlm', 'cohere2', 'cohere2moe',
    'cohere_asr_v2', 'command-r', 'dbrx', 'deci', 'deepseek', 'deepseek2',
    'deepseek2-ocr', 'deepseek32', 'deepseek4', 'deepseek41', 'dflash',
    'domynedge', 'dots1', 'dots3note', 'dream', 'eagle3', 'ergo', 'ernie4_5',
    'ernie4_5-moe', 'eurobert', 'exaone', 'exaone-moe', 'exaone4', 'falcon',
    'falcon-h1', 'flint', 'gemma', 'gemma-embedding', 'gemma-embedding2',
    'gemma2', 'gemma3', 'gemma3n', 'gemma4', 'gemma4-assistant', 'glm-dsa',
    'glm4', 'glm4moe', 'glm5-next', 'gpt-oss', 'gpt2', 'gptj', 'gptneox',
    'granite', 'granite_swa', 'granitehybrid', 'granitemoe', 'graniteswitch',
    'grok', 'grovemoe', 'hrm_text', 'hunyuan-dense', 'hunyuan-moe',
    'hunyuan_vl', 'hy_v3', 'hy_v4', 'hy_v4_flash', 'inkling2',
    'inkling2_loop', 'internlm2', 'jais', 'jais2', 'jamba', 'jina-bert-v2',
    'jina-bert-v3', 'k2-horizon', 'kimi-k3', 'kimi-k31', 'kimi-linear',
    'kokoro', 'kolibri1', 'laguna', 'lfm2', 'lfm2moe', 'lfm3', 'limite',
    'llada', 'llada-moe', 'llama', 'llama-embed', 'llama4', 'maincoder',
    'maion-coder', 'mamba', 'mamba2', 'maple', 'mellum', 'metis16', 'mimo2',
    'minicpm', 'minicpm3', 'minicpm5_moe', 'minimax-01', 'minimax-m2',
    'minimax-m3', 'mistral-large4', 'mistral3', 'mistral4', 'modern-bert',
    'moshi', 'mpt', 'muse-glimmer', 'muse-spark', 'nanbeige', 'nemochonk',
    'nemotron', 'nemotron_h', 'nemotron_h_moe', 'neo-bert', 'nomic-bert',
    'nomic-bert-moe', 'olmo', 'olmo2', 'olmoe', 'openelm', 'orion',
    'paddleocr', 'pangu-embedded', 'phi2', 'phi3', 'phimoe', 'plamo',
    'plamo2', 'plamo3', 'plm', 'pockettts', 'qwen', 'qwen2', 'qwen2moe',
    'qwen2vl', 'qwen3', 'qwen35', 'qwen35moe', 'qwen3moe', 'qwen3next',
    'qwen3tts', 'qwen3vl', 'qwen3vlmoe', 'qwen4exp', 'raon1', 'refact',
    'ricursive', 'rnd1', 'rwkv6', 'rwkv6qwen2', 'rwkv7', 'seed_oss',
    'sensenova_u1', 'smallthinker', 'smollm3', 'spark2_5', 'stablelm',
    'starcoder', 'starcoder2', 'step35', 't5', 't5encoder', 'talkie',
    'tiny-voca', 'vllm-decision2', 'wavtokenizer-dec', 'xing4_0', 'xverse',
    'zaya1', 'zonos3',
})

# ---------------------------------------------------------------------------
# Tensor name classification. Patterns verified against src/llama-arch.cpp
# LLM_TENSOR_NAMES. Groups: embd / attn / expert / shared_expert / other.
# Anything that matches no known pattern raises ModelError (fail loudly).
# ---------------------------------------------------------------------------

_BLOCK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

# Routed-expert tensors (the weights -ncmoe moves): fused `*_exps` tensors
# and per-expert `ffn_gate.N` / `ffn_down.N` / `ffn_up.N` tensors.
_EXPERT_EXACT = frozenset({
    "ffn_gate_exps", "ffn_down_exps", "ffn_up_exps", "ffn_gate_up_exps",
})
_EXPERT_PER_INDEX_RE = re.compile(r"ffn_(gate|down|up)\.\d+$")

# Known block-level tensors that belong to none of embd/attn/expert/
# shared_expert (norms, dense FFN in hybrid layers, MoE router, SSM layers,
# MTP/nextn heads, hyper-connections FFN path, gemma4 per-layer proj, ...).
_OTHER_BLOCK_EXACT = frozenset({
    "ffn_norm", "ffn_gate", "ffn_down", "ffn_up", "ffn_gate_inp",
    "exp_probs_b", "exp_probs_b_vl",
    "post_ffw_norm", "post_ffw_norm_1", "post_ffw_norm_2", "pre_ffw_norm_2",
    "ffn_norm_ada_down", "ffn_norm_ada_up", "ffn_latent_down", "ffn_latent_up",
    "ffn_post_conv", "ffn_res_query", "ffn_exp_embd", "ffn_pre_exp_norm",
    "ffn_post_exp_norm", "ffn_resid_alpha", "ffn_resid_beta",
    "proj", "inp_gate", "post_norm", "layer_output_norm", "layer_output_scale",
})
_OTHER_BLOCK_PREFIXES = (
    "ffn_", "ssm_", "nextn.", "ple_", "hc_ffn", "hc_head", "hc_moe_read",
    "loop_",
)

# Non-block (global) tensors: embedding / output-head machinery -> embd.
_EMBD_GLOBAL_PREFIXES = (
    "token_embd", "output", "position_embd", "per_layer_", "token_types",
    "cls", "stream_embd",
)
# Known global tensors that are not embedding/output -> other.
_OTHER_GLOBAL_EXACT = frozenset({
    "rope_freqs", "rope_factors_long", "rope_factors_short", "hrm.z_l_init",
})
_OTHER_GLOBAL_PREFIXES = ("depth_mem_", "cont_", "hc_head_read")


def _strip_tensor_suffix(name: str) -> str:
    """Strip a trailing .weight / .bias so patterns match the LLM_TENSOR_NAMES
    stems (e.g. 'blk.0.ffn_gate_exps.weight' -> 'blk.0.ffn_gate_exps')."""
    for suffix in (".weight", ".bias"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def classify_tensor(name: str) -> tuple:
    """Return (layer, group) for a GGUF tensor name, or raise ModelError.

    layer = block index for `blk.N.*` tensors, else None.
    group in {"embd", "attn", "expert", "shared_expert", "other"}.
    """
    base = _strip_tensor_suffix(name)
    m = _BLOCK_RE.match(base)
    if m:
        layer = int(m.group(1))
        rest = m.group(2)
        if (rest.startswith("attn") or rest == "post_attention_norm"
                or rest.startswith("indexer.") or rest.startswith("hc_attn")):
            return layer, "attn"
        if rest in _EXPERT_EXACT or _EXPERT_PER_INDEX_RE.match(rest):
            return layer, "expert"
        if "shexp" in rest:
            return layer, "shared_expert"
        if "exps" in rest:
            # Expert-looking name that matched no known expert pattern
            # (Interface 1 r3): fail loudly instead of silently counting
            # it as non-expert ("other") bytes.
            raise ModelError(f"unrecognized expert tensor name: {name!r}")
        if (rest in _OTHER_BLOCK_EXACT
                or rest.startswith(_OTHER_BLOCK_PREFIXES)):
            return layer, "other"
        raise ModelError(f"unclassifiable tensor name: {name!r}")
    # Non-block (global) tensor. No known global tensor contains "exps";
    # an expert-looking global name is likewise an error, not "embd"/"other".
    if "exps" in base:
        raise ModelError(f"unrecognized expert tensor name: {name!r}")
    if base.startswith(_EMBD_GLOBAL_PREFIXES):
        return None, "embd"
    if base in _OTHER_GLOBAL_EXACT or base.startswith(_OTHER_GLOBAL_PREFIXES):
        return None, "other"
    raise ModelError(f"unclassifiable tensor name: {name!r}")


# ---------------------------------------------------------------------------
# File identity
# ---------------------------------------------------------------------------

_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def _discover_shards(path: str) -> list:
    """Return the ordered list of absolute shard paths for `path`.

    Multi-shard models use `-000NN-of-000MM.gguf` naming: all MM shards are
    required to exist. A missing primary file propagates FileNotFoundError;
    a missing shard in the set raises ModelError.
    """
    path = os.path.abspath(path)
    m = _SHARD_RE.search(os.path.basename(path))
    if not m:
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        return [path]
    index, total = int(m.group(1)), int(m.group(2))
    if total < 1 or not 1 <= index <= total:
        raise ModelError(f"invalid shard index in file name: {path!r}")
    directory = os.path.dirname(path)
    stem = os.path.basename(path)[: m.start()]
    shards = [
        os.path.join(directory, f"{stem}-{i:05d}-of-{total:05d}.gguf")
        for i in range(1, total + 1)
    ]
    for shard in shards:
        if not os.path.isfile(shard):
            raise ModelError(
                f"incomplete shard set: missing shard {shard!r} "
                f"(expected {total} shards matching {path!r})")
    return shards


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 22)  # 4 MiB
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def file_identity(path: str) -> dict:
    """Return {"shards": [...], "shard_sha256": [...], "combined_sha256": ...}.

    Multi-shard models (-000NN-of-000MM naming): every shard is hashed in
    order. `combined_sha256` = sha256 hex digest of the ASCII string formed
    by concatenating the per-shard hex digests in shard order:
    `sha256("".join(shard_hex_digests).encode("ascii")).hexdigest()`.
    All shard paths are absolute.
    """
    shards = _discover_shards(path)
    shard_sha256 = [_sha256_file(s) for s in shards]
    combined = hashlib.sha256(
        "".join(shard_sha256).encode("ascii")).hexdigest()
    return {
        "shards": shards,
        "shard_sha256": shard_sha256,
        "combined_sha256": combined,
    }


# ---------------------------------------------------------------------------
# GGUF parsing
# ---------------------------------------------------------------------------

class _Reader:
    """Bounds-checked reader over a binary file object. Any read past EOF
    raises ModelError (truncated file)."""

    def __init__(self, f, size: int, path: str):
        self._f = f
        self.size = size
        self.path = path
        self.pos = 0

    def read(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self.size:
            raise ModelError(
                f"truncated file {self.path!r}: read of {n} bytes at offset "
                f"{self.pos} exceeds file size {self.size}")
        data = self._f.read(n)
        if len(data) != n:
            raise ModelError(
                f"truncated file {self.path!r}: short read at offset "
                f"{self.pos} (got {len(data)} of {n} bytes)")
        self.pos += n
        return data

    def unpack(self, fmt: str):
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read(size))

    def read_string(self) -> str:
        (n,) = self.unpack("<Q")
        if n > self.size - self.pos:
            raise ModelError(
                f"truncated file {self.path!r}: string of {n} bytes at offset "
                f"{self.pos} exceeds file size {self.size}")
        raw = self.read(n)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ModelError(
                f"malformed file {self.path!r}: invalid UTF-8 string: {e}")


def _read_kv_value(r: _Reader, vtype: int):
    """Read one GGUF KV value of type `vtype` (array handled by caller)."""
    if vtype == _GGUF_TYPE_STRING:
        return r.read_string()
    if vtype == 7:  # bool stored as int8 (gguf.h)
        (b,) = r.unpack("<B")
        return bool(b)
    if vtype in _GGUF_SCALAR_TYPES:
        fmt, _ = _GGUF_SCALAR_TYPES[vtype]
        (v,) = r.unpack("<" + fmt)
        return v
    raise ModelError(f"malformed file {r.path!r}: unknown KV value type {vtype}")


def _read_kv(r: _Reader) -> tuple:
    """Read one KV pair -> (key, value). Arrays become Python lists."""
    key = r.read_string()
    if not key or "\0" in key:
        raise ModelError(f"malformed file {r.path!r}: invalid KV key {key!r}")
    (vtype,) = r.unpack("<i")
    if vtype == _GGUF_TYPE_ARRAY:
        (elem_type, count) = r.unpack("<iQ")
        if elem_type == _GGUF_TYPE_ARRAY or elem_type < 0 or elem_type > 12:
            raise ModelError(
                f"malformed file {r.path!r}: key {key!r} has invalid array "
                f"element type {elem_type}")
        return key, [_read_kv_value(r, elem_type) for _ in range(count)]
    return key, _read_kv_value(r, vtype)


def _parse_shard(path: str, shard_index: int) -> dict:
    """Parse one GGUF shard header: KV pairs + tensor infos.

    Returns {"kv": {key: value}, "tensors": [...], "data_start": int,
    "size": int}. Raises ModelError on any malformed/truncated content.
    Tensor data itself is never read into memory.
    """
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        r = _Reader(f, size, path)
        if r.read(4) != _GGUF_MAGIC:
            raise ModelError(f"not a GGUF file (bad magic): {path!r}")
        (version,) = r.unpack("<I")
        if version not in _GGUF_VERSIONS:
            raise ModelError(
                f"unsupported GGUF version {version} in {path!r} "
                f"(supported: {_GGUF_VERSIONS})")
        (n_tensors, n_kv) = r.unpack("<QQ")

        kv = {}
        for _ in range(n_kv):
            key, value = _read_kv(r)
            if key in kv:
                raise ModelError(
                    f"malformed file {path!r}: duplicate KV key {key!r}")
            kv[key] = value

        alignment = _GGUF_DEFAULT_ALIGNMENT
        if "general.alignment" in kv:
            al = kv["general.alignment"]
            if not isinstance(al, int) or al <= 0 or (al & (al - 1)) != 0:
                raise ModelError(
                    f"malformed file {path!r}: general.alignment must be a "
                    f"positive power of two, got {al!r}")
            alignment = al

        tensors = []
        seen_names = set()
        for _ in range(n_tensors):
            name = r.read_string()
            if "\0" in name or len(name) >= _GGUF_MAX_NAME:
                raise ModelError(
                    f"malformed file {path!r}: invalid tensor name {name!r}")
            if name in seen_names:
                raise ModelError(
                    f"malformed file {path!r}: duplicate tensor name {name!r}")
            seen_names.add(name)
            (n_dims,) = r.unpack("<I")
            if n_dims > _GGUF_MAX_DIMS:
                raise ModelError(
                    f"malformed file {path!r}: tensor {name!r} has "
                    f"{n_dims} dims (max {_GGUF_MAX_DIMS})")
            dims = list(r.unpack("<" + "q" * n_dims)) if n_dims else []
            if any(d < 0 for d in dims):
                raise ModelError(
                    f"malformed file {path!r}: tensor {name!r} has negative "
                    f"dimension {dims}")
            (type_id,) = r.unpack("<i")
            if type_id not in GGML_TYPES:
                raise ModelError(
                    f"unknown ggml type id {type_id} for tensor {name!r} in "
                    f"{path!r} (removed/undefined type — refusing to guess "
                    f"byte math)")
            type_name, blck_size, type_size = GGML_TYPES[type_id]
            ne0 = dims[0] if dims else 1  # gguf.cpp defaults ne[j]=1
            if blck_size == 0 or ne0 % blck_size != 0:
                raise ModelError(
                    f"malformed file {path!r}: tensor {name!r} of type "
                    f"{type_name} has ne[0]={ne0}, not a multiple of block "
                    f"size {blck_size}")
            (offset,) = r.unpack("<Q")
            nelements = 1
            for d in dims:
                nelements *= d
            # n_bytes = ceil(nelements / block_size) * type_size (SPEC.md);
            # for valid files ne[0] % blck_size == 0 makes this exact.
            n_bytes = -(-nelements // blck_size) * type_size
            tensors.append({
                "name": name,
                "dims": dims,
                "ggml_type": type_name,
                "ggml_type_id": type_id,
                "nelements": nelements,
                "n_bytes": n_bytes,
                "offset": offset,
                "shard": shard_index,
            })

        # Data section starts at the next alignment boundary after the last
        # tensor info (gguf.cpp: GGML_PAD(tell, alignment)).
        data_start = -(-r.pos // alignment) * alignment

    # Truncation check: every tensor's data must lie inside this shard.
    for t in tensors:
        end = data_start + t["offset"] + t["n_bytes"]
        if end > size:
            raise ModelError(
                f"truncated file {path!r}: tensor {t['name']!r} data ends at "
                f"byte {end} but file size is {size}")

    return {"kv": kv, "tensors": tensors, "data_start": data_start,
            "size": size}


def _merge_metadata(shards_kv: list) -> dict:
    """Merge KV pairs across shards. `split.*` keys are shard-local: they are
    validated for consistency and excluded from the merged metadata. Any other
    key present with conflicting values across shards raises ModelError."""
    merged = {}
    n_shards = len(shards_kv)
    for i, kv in enumerate(shards_kv):
        for key, value in kv.items():
            if key == "split.count":
                if value != n_shards:
                    raise ModelError(
                        f"split.count={value} in shard {i} but {n_shards} "
                        f"shards found")
                continue
            if key == "split.no":
                if value != i:
                    raise ModelError(
                        f"split.no={value} in shard {i} does not match its "
                        f"position in the shard set")
                continue
            if key.startswith("split."):
                continue  # other shard-local split.* keys
            if key in merged and merged[key] != value:
                raise ModelError(
                    f"conflicting values for metadata key {key!r} across "
                    f"shards ({merged[key]!r} vs {value!r})")
            merged[key] = value
    return merged


def load_model(path: str) -> dict:
    """Parse GGUF metadata + tensor inventory into the model.json schema
    (SPEC.md Interface 1). Raises ModelError on unknown architecture,
    unknown ggml type, unclassifiable tensor name, or malformed/truncated
    file — never guess.
    """
    identity = file_identity(path)
    shards = identity["shards"]

    shards_kv = []
    all_tensors = []
    for shard_index, shard_path in enumerate(shards):
        parsed = _parse_shard(shard_path, shard_index)
        shards_kv.append(parsed["kv"])
        all_tensors.extend(parsed["tensors"])

    merged = _merge_metadata(shards_kv)

    arch = merged.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise ModelError(
            f"missing or invalid 'general.architecture' metadata in {path!r}")
    if arch not in KNOWN_ARCHITECTURES:
        raise ModelError(
            f"unknown architecture {arch!r} in {path!r} — refusing to guess "
            f"metadata semantics")

    # Strip the `<arch>.` prefix into `metadata`; other keys keep their names.
    prefix = arch + "."
    metadata = {
        (key[len(prefix):] if key.startswith(prefix) else key): value
        for key, value in merged.items()
    }

    block_count = metadata.get("block_count")
    expert_count = metadata.get("expert_count", 0)
    expert_used_count = metadata.get("expert_used_count", 0)
    expert_ffn = metadata.get("expert_feed_forward_length")
    expert_shared_ffn = metadata.get("expert_shared_feed_forward_length", 0)
    expert_latent = metadata.get("expert_latent_length")
    next_predict = metadata.get("nextn_predict_layers", 0)
    context_length = metadata.get("context_length")
    embedding_length = metadata.get("embedding_length")
    head_count = metadata.get("attention.head_count")
    head_count_kv = metadata.get("attention.head_count_kv")
    head_dim = metadata.get("attention.key_length")
    value_length = metadata.get("attention.value_length")
    # Per-layer array metadata (llama.cpp reads these with get_key_or_arr)
    # is not modelled: fail loudly at ingest instead of crashing later in
    # the byte math with a TypeError (review finding, r17).
    for key in ("attention.head_count", "attention.head_count_kv",
                "attention.key_length", "attention.value_length"):
        if isinstance(metadata.get(key), list):
            raise ModelError(
                f"per-layer array metadata {key!r} is not supported; "
                "the placement model assumes uniform attention dimensions "
                "across layers"
            )
    if head_dim is None and isinstance(embedding_length, int) \
            and isinstance(head_count, int) and head_count > 0 \
            and embedding_length % head_count == 0:
        head_dim = embedding_length // head_count

    tensors = []
    for t in all_tensors:
        layer, group = classify_tensor(t["name"])
        tensors.append({
            "name": t["name"],
            "layer": layer,
            "group": group,
            "ggml_type": t["ggml_type"],
            "ggml_type_id": t["ggml_type_id"],
            "dims": t["dims"],
            "nelements": t["nelements"],
            "n_bytes": t["n_bytes"],
            "shard": t["shard"],
        })

    return {
        "path": os.path.abspath(path),
        "shards": shards,
        "identity": {
            "algo": "sha256",
            "shard_sha256": identity["shard_sha256"],
            "combined_sha256": identity["combined_sha256"],
        },
        "size_bytes": sum(os.path.getsize(p) for p in shards),
        "architecture": arch,
        "metadata": metadata,
        "block_count": block_count,
        "expert_count": expert_count,
        "expert_used_count": expert_used_count,
        "expert_feed_forward_length": expert_ffn,
        "expert_shared_feed_forward_length": expert_shared_ffn,
        "expert_latent_length": expert_latent,
        "context_length": context_length,
        "embedding_length": embedding_length,
        "head_count": head_count,
        "head_count_kv": head_count_kv,
        "head_dim": head_dim,
        "value_length": value_length,
        "next_predict_count": next_predict,
        "tensors": tensors,
    }
