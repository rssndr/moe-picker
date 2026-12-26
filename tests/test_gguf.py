"""Tests for src/moe_pick/gguf.py (Task A). stdlib unittest only.

Run from the repo root:  python3 -m unittest tests.test_gguf -v

The GGUF fixture builder below constructs valid GGUF bytes per the format
notes in SPEC.md (verified against ggml/include/gguf.h and
ggml/src/gguf.cpp in the llama.cpp checkout). Type rows used by the builder
are hand-copied from the ggml source, not imported from the module under
test, so n_bytes assertions are an independent calculation.
"""

import hashlib
import os
import struct
import tempfile
import unittest

from src.moe_pick.gguf import ModelError, file_identity, load_model

# ggml type rows used by the fixtures: id -> (block_size, type_size).
# Hand-copied from ggml/src/ggml.c type_traits + ggml-common.h static_asserts.
TYPE_ROWS = {
    0: (1, 4),       # f32
    1: (1, 2),       # f16
    2: (32, 18),     # q4_0
    8: (32, 34),     # q8_0
    23: (256, 136),  # iq4_xs
    30: (1, 2),      # bf16
}


def _pstr(b: bytes) -> bytes:
    """GGUF string: uint64 length + raw bytes (no NUL terminator)."""
    return struct.pack("<Q", len(b)) + b


def _encode_value(v):
    """Encode a Python value as (gguf_type_id, bytes)."""
    if isinstance(v, bool):
        return 7, struct.pack("<B", int(v))
    if isinstance(v, str):
        return 8, _pstr(v.encode("utf-8"))
    if isinstance(v, int):
        if 0 <= v < 2 ** 32:
            return 4, struct.pack("<I", v)
        return 10, struct.pack("<Q", v)
    if isinstance(v, float):
        return 6, struct.pack("<f", v)
    if isinstance(v, (list, tuple)):
        if not v:
            raise ValueError("fixture builder: empty arrays unsupported")
        elem_type, encoded = None, []
        for item in v:
            t, b = _encode_value(item)
            if elem_type is None:
                elem_type = t
            elif t != elem_type:
                raise ValueError("fixture builder: heterogeneous arrays "
                                 "unsupported")
            encoded.append(b)
        return 9, struct.pack("<iQ", elem_type, len(v)) + b"".join(encoded)
    raise TypeError(f"fixture builder: unsupported value {v!r}")


def tensor_n_bytes(dims, type_id):
    """Independent n_bytes calculation for fixture tensors.

    Unknown/removed type ids (used by the fail-loudly tests) fall back to
    1 byte/elem: the data content is irrelevant because the parser rejects
    the type id before any byte math.
    """
    blck, tsize = TYPE_ROWS.get(type_id, (1, 1))
    nelements = 1
    for d in dims:
        nelements *= d
    return -(-nelements // blck) * tsize


def build_gguf(tensors, kv, version=3, alignment=32, truncate_data=0):
    """Build valid GGUF bytes.

    tensors: list of (name, dims, ggml_type_id); data blobs are zero-filled.
    kv:      list of (key, python_value).
    truncate_data: cut that many bytes off the end of the data section to
                   simulate a truncated file.
    """
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<I", version)
    out += struct.pack("<Q", len(tensors))
    out += struct.pack("<Q", len(kv))
    for key, value in kv:
        vtype, encoded = _encode_value(value)
        out += _pstr(key.encode("utf-8"))
        out += struct.pack("<i", vtype)
        out += encoded

    infos = bytearray()
    data = bytearray()
    offset = 0
    for name, dims, type_id in tensors:
        n_bytes = tensor_n_bytes(dims, type_id)
        infos += _pstr(name.encode("utf-8"))
        infos += struct.pack("<I", len(dims))
        if dims:
            infos += struct.pack("<" + "q" * len(dims), *dims)
        infos += struct.pack("<i", type_id)
        infos += struct.pack("<Q", offset)
        data += b"\x00" * n_bytes
        offset += n_bytes
    out += infos

    pad = (-(-len(out) // alignment) * alignment) - len(out)
    out += b"\x00" * pad
    out += data
    if truncate_data:
        out = out[:-truncate_data]
    return bytes(out)


# A small synthetic MoE model (qwen2moe-flavoured) used by several tests.
def moe_kv(arch="qwen2moe"):
    return [
        ("general.architecture", arch),
        ("general.name", "fixture-moe"),
        (f"{arch}.block_count", 2),
        (f"{arch}.expert_count", 4),
        (f"{arch}.expert_used_count", 2),
        (f"{arch}.expert_feed_forward_length", 64),
        (f"{arch}.context_length", 4096),
        (f"{arch}.embedding_length", 128),
        (f"{arch}.attention.head_count", 4),
        (f"{arch}.attention.head_count_kv", 2),
    ]


MOE_TENSORS = [
    # name, dims (ne[0] fastest), ggml type id
    ("token_embd.weight", (128, 1000), 0),          # f32, embd
    ("blk.0.attn_q.weight", (128, 128), 1),         # f16, attn
    ("blk.0.ffn_gate_exps.weight", (64, 32, 4), 2),  # q4_0, expert
    ("blk.0.ffn_gate_inp.weight", (128, 4), 0),      # router -> other
    ("blk.0.ffn_norm.weight", (128,), 0),            # norm -> other
    ("blk.1.ffn_down_shexp.weight", (64, 128), 8),   # q8_0, shared_expert
    ("output.weight", (128, 1000), 1),               # f16, embd
]


class GGUFTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, name, data):
        path = os.path.join(self.tmp.name, name)
        with open(path, "wb") as f:
            f.write(data)
        return path


class TestHappyPath(GGUFTestCase):
    def test_single_shard_model(self):
        path = self.write("model.gguf", build_gguf(MOE_TENSORS, moe_kv()))
        model = load_model(path)

        self.assertEqual(model["architecture"], "qwen2moe")
        self.assertEqual(model["path"], os.path.abspath(path))
        self.assertEqual(model["shards"], [os.path.abspath(path)])
        self.assertEqual(model["size_bytes"], os.path.getsize(path))

        # Typed top-level fields (arch prefix stripped from metadata keys).
        self.assertEqual(model["block_count"], 2)
        self.assertEqual(model["expert_count"], 4)
        self.assertEqual(model["expert_used_count"], 2)
        self.assertEqual(model["expert_feed_forward_length"], 64)
        # Absent optional keys: counts default to 0, shape params to null
        # (per the Interface 1 example in SPEC.md).
        self.assertEqual(model["expert_shared_feed_forward_length"], 0)
        self.assertIsNone(model["expert_latent_length"])
        self.assertEqual(model["next_predict_count"], 0)
        self.assertEqual(model["context_length"], 4096)
        self.assertEqual(model["embedding_length"], 128)
        self.assertEqual(model["head_count"], 4)
        self.assertEqual(model["head_count_kv"], 2)
        # head_dim derived: no key_length -> embedding_length // head_count
        self.assertEqual(model["head_dim"], 32)

        # Metadata: arch prefix stripped, general.* keys keep their names.
        md = model["metadata"]
        self.assertEqual(md["block_count"], 2)
        self.assertEqual(md["expert_count"], 4)
        self.assertEqual(md["general.architecture"], "qwen2moe")
        self.assertEqual(md["general.name"], "fixture-moe")
        self.assertEqual(md["attention.head_count"], 4)
        self.assertNotIn("qwen2moe.block_count", md)

        # Identity.
        ident = model["identity"]
        self.assertEqual(ident["algo"], "sha256")
        self.assertEqual(len(ident["shard_sha256"]), 1)
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(ident["shard_sha256"][0], digest)
        self.assertEqual(
            ident["combined_sha256"],
            hashlib.sha256(digest.encode("ascii")).hexdigest())

        # Tensor inventory: groups, layers, hand-computed n_bytes, shard 0.
        by_name = {t["name"]: t for t in model["tensors"]}
        self.assertEqual(len(by_name), len(MOE_TENSORS))

        t = by_name["token_embd.weight"]
        self.assertEqual((t["group"], t["layer"], t["shard"]), ("embd", None, 0))
        self.assertEqual(t["ggml_type"], "f32")
        self.assertEqual(t["ggml_type_id"], 0)
        self.assertEqual(t["nelements"], 128 * 1000)
        self.assertEqual(t["n_bytes"], 128 * 1000 * 4)  # f32: 4 B/elem

        t = by_name["blk.0.attn_q.weight"]
        self.assertEqual((t["group"], t["layer"]), ("attn", 0))
        self.assertEqual(t["n_bytes"], 128 * 128 * 2)  # f16: 2 B/elem

        t = by_name["blk.0.ffn_gate_exps.weight"]
        self.assertEqual((t["group"], t["layer"]), ("expert", 0))
        self.assertEqual(t["ggml_type"], "q4_0")
        self.assertEqual(t["ggml_type_id"], 2)
        # q4_0: 32 elems / 18 bytes per block -> 8192 elems = 256 blocks
        self.assertEqual(t["nelements"], 64 * 32 * 4)
        self.assertEqual(t["n_bytes"], 256 * 18)

        t = by_name["blk.0.ffn_gate_inp.weight"]
        self.assertEqual(t["group"], "other")  # MoE router

        t = by_name["blk.1.ffn_down_shexp.weight"]
        self.assertEqual((t["group"], t["layer"]), ("shared_expert", 1))
        self.assertEqual(t["ggml_type"], "q8_0")
        # q8_0: 32 elems / 34 bytes per block -> 8192 elems = 256 blocks
        self.assertEqual(t["n_bytes"], 256 * 34)

        t = by_name["output.weight"]
        self.assertEqual((t["group"], t["layer"]), ("embd", None))

    def test_file_identity_single(self):
        path = self.write("model.gguf", build_gguf(MOE_TENSORS, moe_kv()))
        ident = file_identity(path)
        self.assertEqual(ident["shards"], [os.path.abspath(path)])
        self.assertEqual(len(ident["shard_sha256"]), 1)
        self.assertEqual(len(ident["combined_sha256"]), 64)

    def test_tensor_dims(self):
        """Interface 1 r3: every tensor record carries its GGUF dims."""
        path = self.write("model.gguf", build_gguf(MOE_TENSORS, moe_kv()))
        model = load_model(path)
        by_name = {t["name"]: t for t in model["tensors"]}
        self.assertEqual(len(by_name), len(MOE_TENSORS))
        for name, dims, _type_id in MOE_TENSORS:
            with self.subTest(tensor=name):
                t = by_name[name]
                self.assertEqual(t["dims"], list(dims))
                nelements = 1
                for d in dims:
                    nelements *= d
                self.assertEqual(t["nelements"], nelements)
        # Spot-check exact arrays (ne[0] fastest-varying).
        self.assertEqual(by_name["token_embd.weight"]["dims"], [128, 1000])
        self.assertEqual(by_name["blk.0.ffn_gate_exps.weight"]["dims"],
                         [64, 32, 4])
        self.assertEqual(by_name["blk.0.ffn_norm.weight"]["dims"], [128])


class TestMultiShard(GGUFTestCase):
    def _write_shards(self, shard2_kv_extra=None, shard2_tensors=None):
        kv1 = moe_kv() + [
            ("split.count", 2),
            ("split.no", 0),
            ("split.tensors.count", 4),
        ]
        tensors1 = [
            ("token_embd.weight", (128, 1000), 0),
            ("blk.0.attn_q.weight", (128, 128), 1),
        ]
        kv2 = [
            ("split.count", 2),
            ("split.no", 1),
        ] + (shard2_kv_extra or [])
        tensors2 = shard2_tensors if shard2_tensors is not None else [
            ("blk.1.ffn_gate_exps.weight", (64, 32, 4), 2),
            ("output.weight", (128, 1000), 1),
        ]
        p1 = self.write("model-00001-of-00002.gguf",
                        build_gguf(tensors1, kv1))
        p2 = self.write("model-00002-of-00002.gguf",
                        build_gguf(tensors2, kv2))
        return p1, p2

    def test_multi_shard_merge(self):
        p1, p2 = self._write_shards()
        model = load_model(p1)

        self.assertEqual(model["shards"],
                         [os.path.abspath(p1), os.path.abspath(p2)])
        self.assertEqual(len(model["identity"]["shard_sha256"]), 2)
        # combined = sha256 of concatenated hex digests (ascii)
        hexes = model["identity"]["shard_sha256"]
        self.assertEqual(
            model["identity"]["combined_sha256"],
            hashlib.sha256("".join(hexes).encode("ascii")).hexdigest())
        self.assertEqual(model["size_bytes"],
                         os.path.getsize(p1) + os.path.getsize(p2))

        # Tensor inventories merged across shards, shard index recorded.
        by_name = {t["name"]: t for t in model["tensors"]}
        self.assertEqual(len(by_name), 4)
        self.assertEqual(by_name["token_embd.weight"]["shard"], 0)
        self.assertEqual(by_name["blk.0.attn_q.weight"]["shard"], 0)
        self.assertEqual(by_name["blk.1.ffn_gate_exps.weight"]["shard"], 1)
        self.assertEqual(by_name["output.weight"]["shard"], 1)
        self.assertEqual(by_name["blk.1.ffn_gate_exps.weight"]["group"],
                         "expert")

        # Metadata merged; shard-local split.* keys excluded.
        md = model["metadata"]
        self.assertEqual(md["block_count"], 2)
        self.assertEqual(md["general.architecture"], "qwen2moe")
        self.assertNotIn("split.count", md)
        self.assertNotIn("split.no", md)
        self.assertNotIn("split.tensors.count", md)

        # Discovery works from either shard name.
        model2 = load_model(p2)
        self.assertEqual(model2["shards"], model["shards"])
        self.assertEqual(len(model2["tensors"]), 4)

    def test_multi_shard_conflicting_metadata(self):
        p1, _ = self._write_shards(shard2_kv_extra=[
            ("qwen2moe.block_count", 99),  # conflicts with shard 1's 2
        ])
        with self.assertRaises(ModelError):
            load_model(p1)

    def test_incomplete_shard_set(self):
        self.write("model-00001-of-00002.gguf",
                   build_gguf(MOE_TENSORS[:1], moe_kv()))
        with self.assertRaises(ModelError):
            file_identity(os.path.join(self.tmp.name,
                                       "model-00001-of-00002.gguf"))


class TestFailLoudly(GGUFTestCase):
    def test_unknown_architecture(self):
        path = self.write("model.gguf",
                          build_gguf(MOE_TENSORS, moe_kv(arch="not-an-arch")))
        with self.assertRaises(ModelError):
            load_model(path)

    def test_missing_architecture(self):
        kv = [kv for kv in moe_kv() if kv[0] != "general.architecture"]
        path = self.write("model.gguf", build_gguf(MOE_TENSORS, kv))
        with self.assertRaises(ModelError):
            load_model(path)

    def test_unknown_ggml_type(self):
        # Undefined type id.
        tensors = [("token_embd.weight", (128, 1000), 999)]
        path = self.write("model.gguf", build_gguf(tensors, moe_kv()))
        with self.assertRaises(ModelError):
            load_model(path)
        # Removed type id (ggml.h: support removed, block size 0).
        tensors = [("token_embd.weight", (128, 1000), 4)]
        path = self.write("model2.gguf", build_gguf(tensors, moe_kv()))
        with self.assertRaises(ModelError):
            load_model(path)

    def test_unclassifiable_tensor_name(self):
        tensors = [("blk.0.mystery.weight", (128,), 0)]
        path = self.write("model.gguf", build_gguf(tensors, moe_kv()))
        with self.assertRaises(ModelError):
            load_model(path)

    def test_expert_looking_tensor_name(self):
        """Interface 1 r3: names containing 'exps' that match no known
        expert pattern must raise, not fall through to group 'other'."""
        for name in ("blk.0.ffn_gate_exps_v2.weight",
                     "blk.0.ffn_up_exps_v2.weight",
                     "blk.0.ffn_down_exps.5.weight",
                     "output_exps.weight"):
            with self.subTest(tensor=name):
                tensors = [(name, (64, 32), 2)]
                path = self.write("model.gguf", build_gguf(tensors, moe_kv()))
                with self.assertRaises(ModelError):
                    load_model(path)

    def test_per_expert_indexed_tensor_still_expert(self):
        """Positive control: known expert patterns must not be caught by
        the 'exps' guard (here: per-expert ffn_gate.N naming)."""
        tensors = [("blk.0.ffn_gate.3.weight", (128, 64), 0)]
        path = self.write("model.gguf", build_gguf(tensors, moe_kv()))
        model = load_model(path)
        t = model["tensors"][0]
        self.assertEqual(t["group"], "expert")
        self.assertEqual(t["layer"], 0)

    def test_truncated_data_section(self):
        # Valid header + tensor infos, but the data section is cut short.
        data = build_gguf(MOE_TENSORS, moe_kv(), truncate_data=100)
        path = self.write("model.gguf", data)
        with self.assertRaises(ModelError):
            load_model(path)

    def test_truncated_header(self):
        data = build_gguf(MOE_TENSORS, moe_kv())
        path = self.write("model.gguf", data[:40])  # cut mid-KV section
        with self.assertRaises(ModelError):
            load_model(path)

    def test_bad_magic(self):
        path = self.write("model.gguf", b"NOPE" + build_gguf(
            MOE_TENSORS, moe_kv())[4:])
        with self.assertRaises(ModelError):
            load_model(path)

    def test_unsupported_version(self):
        path = self.write("model.gguf",
                          build_gguf(MOE_TENSORS, moe_kv(), version=1))
        with self.assertRaises(ModelError):
            load_model(path)


class TestR17Metadata(GGUFTestCase):
    """r17 (external review): per-layer array attention metadata fails
    loudly at ingest; value_length is surfaced for the V-cache math."""

    def test_per_layer_array_head_count_kv_rejected(self):
        kv = [(k, [2, 2] if k == "qwen2moe.attention.head_count_kv" else v)
              for k, v in moe_kv()]
        path = self.write("model.gguf", build_gguf(MOE_TENSORS, kv))
        with self.assertRaises(ModelError) as ctx:
            load_model(path)
        self.assertIn("per-layer array", str(ctx.exception))
        self.assertIn("attention.head_count_kv", str(ctx.exception))

    def test_per_layer_array_key_length_rejected(self):
        kv = moe_kv() + [("qwen2moe.attention.key_length", [64, 64])]
        path = self.write("model.gguf", build_gguf(MOE_TENSORS, kv))
        with self.assertRaises(ModelError) as ctx:
            load_model(path)
        self.assertIn("per-layer array", str(ctx.exception))

    def test_value_length_surfaced(self):
        kv = moe_kv() + [("qwen2moe.attention.value_length", 64)]
        path = self.write("model.gguf", build_gguf(MOE_TENSORS, kv))
        model = load_model(path)
        self.assertEqual(model["value_length"], 64)

    def test_value_length_absent_is_none(self):
        path = self.write("model.gguf", build_gguf(MOE_TENSORS, moe_kv()))
        model = load_model(path)
        self.assertIsNone(model["value_length"])


if __name__ == "__main__":
    unittest.main()
