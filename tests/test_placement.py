"""Tests for src/moe_pick/placement.py — Task B. stdlib unittest only."""

import unittest

from src.moe_pick.placement import (
    SPEC_VARIANTS,
    PlacementError,
    enumerate_candidates,
    find_cpu_tensor_stems,
    kv_bytes,
)

_MiB = 1024 * 1024


def make_model(L=4, attn_bytes=1000, expert_bytes=5000, embd_bytes=2000,
               other_bytes=0, head_count_kv=2, head_dim=64, ctx_len=1024,
               shared_ffn=0, shared_bytes=0, latent=None,
               with_other_tensor=False, expert_count=8,
               attn_k_out_dim=None, embedding_length=2048,
               with_attn_k_tensor=True, next_predict_count=0):
    """Build a synthetic model.json dict per V0-BUILD.md Interface 1 (r3/r4).

    Each layer gets one 'attn' tensor (named attn_k.weight with dims
    [embedding_length, attn_k_out_dim], defaulting to head_count_kv*head_dim
    so the head_dim cross-check passes), one routed 'expert' tensor, and —
    when shared_bytes > 0 — one 'shared_expert' tensor (ffn_gate_shexp).
    One 'embd' tensor; optionally one 'other' tensor. Tensor records carry
    the r3 'dims' field. shared_bytes is PER-LAYER; the model total is
    L * shared_bytes.
    """
    n_embd_k_gqa = head_count_kv * head_dim
    if attn_k_out_dim is None:
        attn_k_out_dim = n_embd_k_gqa
    tensors = [{
        "name": "token_embd.weight", "layer": None, "group": "embd",
        "ggml_type": "f16", "ggml_type_id": 1,
        "dims": [embedding_length, embedding_length],
        "nelements": embd_bytes // 2, "n_bytes": embd_bytes, "shard": 0,
    }]
    if with_other_tensor:
        tensors.append({
            "name": "output.weight", "layer": None, "group": "other",
            "ggml_type": "f16", "ggml_type_id": 1,
            "dims": [embedding_length, embedding_length],
            "nelements": other_bytes // 2, "n_bytes": other_bytes, "shard": 0,
        })
    for i in range(L):
        if with_attn_k_tensor:
            tensors.append({
                "name": f"blk.{i}.attn_k.weight", "layer": i, "group": "attn",
                "ggml_type": "f16", "ggml_type_id": 1,
                "dims": [embedding_length, attn_k_out_dim],
                "nelements": attn_bytes // 2, "n_bytes": attn_bytes, "shard": 0,
            })
        else:
            tensors.append({
                "name": f"blk.{i}.attn_q.weight", "layer": i, "group": "attn",
                "ggml_type": "f16", "ggml_type_id": 1,
                "dims": [embedding_length, embedding_length],
                "nelements": attn_bytes // 2, "n_bytes": attn_bytes, "shard": 0,
            })
        tensors.append({
            "name": f"blk.{i}.ffn_gate_exps.weight", "layer": i, "group": "expert",
            "ggml_type": "q4_0", "ggml_type_id": 2,
            "dims": [768, embedding_length],
            "nelements": expert_bytes * 2, "n_bytes": expert_bytes, "shard": 0,
        })
        if shared_bytes:
            tensors.append({
                "name": f"blk.{i}.ffn_gate_shexp.weight", "layer": i,
                "group": "shared_expert", "ggml_type": "q4_0",
                "ggml_type_id": 2, "dims": [768, embedding_length],
                "nelements": shared_bytes * 2, "n_bytes": shared_bytes,
                "shard": 0,
            })
    return {
        "path": "/tmp/synthetic.gguf",
        "shards": ["/tmp/synthetic.gguf"],
        "identity": {"algo": "sha256", "shard_sha256": ["00" * 32],
                     "combined_sha256": "11" * 32},
        "size_bytes": 12345,
        "architecture": "qwen3moe",
        "metadata": {"block_count": L},
        "block_count": L,
        "expert_count": expert_count,
        "expert_used_count": 2,
        "expert_feed_forward_length": 768,
        "expert_shared_feed_forward_length": shared_ffn,
        "expert_latent_length": latent,
        "context_length": ctx_len,
        "embedding_length": embedding_length,
        "head_count": 8,
        "head_count_kv": head_count_kv,
        "head_dim": head_dim,
        "next_predict_count": next_predict_count,
        "tensors": tensors,
    }


class TestKvBytes(unittest.TestCase):
    def test_f16_hand_computation(self):
        # L=4 layers, hkv=2, hd=64, ctx=1024, f16 (2 B/elem, blck=1)
        # per layer per matrix: 2*64*1024 = 131072 elems * 2 B = 262144 B
        # K+V = 524288 B/layer; total = 4 * 524288 = 2097152
        m = make_model(L=4, head_count_kv=2, head_dim=64)
        self.assertEqual(kv_bytes(m, 1024, "f16"), 4 * 2 * 2 * 64 * 1024 * 2)

    def test_q8_0_hand_computation(self):
        # q8_0: blck=32, type_size=34 -> 34/32 bytes/elem
        # per layer per matrix: 2*64*1024 = 131072 elems -> 131072/32 = 4096
        # blocks * 34 B = 139264 B; K+V = 278528; total = 4 * 278528 = 1114112
        m = make_model(L=4, head_count_kv=2, head_dim=64)
        expected = 4 * 2 * (2 * 64 * 1024 // 32) * 34
        self.assertEqual(kv_bytes(m, 1024, "q8_0"), expected)
        self.assertEqual(expected, 1114112)

    def test_q4_0_hand_computation(self):
        # q4_0: blck=32, type_size=18 -> 18/32 bytes/elem
        # per layer per matrix: 131072 elems -> 4096 blocks * 18 B = 73728 B
        # K+V = 147456; total = 4 * 147456 = 589824
        m = make_model(L=4, head_count_kv=2, head_dim=64)
        expected = 4 * 2 * (2 * 64 * 1024 // 32) * 18
        self.assertEqual(kv_bytes(m, 1024, "q4_0"), expected)
        self.assertEqual(expected, 589824)

    def test_q4_0_less_than_q8_0_less_than_f16(self):
        m = make_model(L=4, head_count_kv=2, head_dim=64)
        self.assertLess(kv_bytes(m, 1024, "q4_0"), kv_bytes(m, 1024, "q8_0"))
        self.assertLess(kv_bytes(m, 1024, "q8_0"), kv_bytes(m, 1024, "f16"))

    def test_ctx_scaling(self):
        m = make_model(L=4, head_count_kv=2, head_dim=64)
        self.assertEqual(kv_bytes(m, 2048, "f16"), 2 * kv_bytes(m, 1024, "f16"))

    def test_layers_scaling(self):
        m4 = make_model(L=4, head_count_kv=2, head_dim=64)
        m8 = make_model(L=8, head_count_kv=2, head_dim=64)
        self.assertEqual(kv_bytes(m8, 1024, "f16"), 2 * kv_bytes(m4, 1024, "f16"))

    def test_unknown_kv_type_raises(self):
        m = make_model()
        with self.assertRaises(PlacementError):
            kv_bytes(m, 1024, "q3_k_M")

    def test_quantized_kv_row_alignment_enforced(self):
        # head_count_kv=1, head_dim=100 -> n_embd_k_gqa=100, not a multiple
        # of 32 -> PlacementError for quantized types, OK for f16.
        m = make_model(L=1, head_count_kv=1, head_dim=100)
        for kt in ("q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl"):
            with self.assertRaises(PlacementError, msg=kt):
                kv_bytes(m, 1024, kt)
        # f16/f32/bf16/f8_e4m3 have blck_size=1: always aligned
        self.assertGreater(kv_bytes(m, 1024, "f16"), 0)
        self.assertGreater(kv_bytes(m, 1024, "f32"), 0)

    def test_aligned_quantized_kv_ok(self):
        # head_count_kv=2, head_dim=64 -> n_embd_k_gqa=128, 128 % 32 == 0
        m = make_model(L=1, head_count_kv=2, head_dim=64)
        self.assertGreater(kv_bytes(m, 1024, "q8_0"), 0)
        self.assertGreater(kv_bytes(m, 1024, "q4_0"), 0)

    def test_kv_bytes_does_not_validate_model(self):
        # kv_bytes is a pure function of metadata; it should work even on a
        # model that enumerate_candidates would reject (e.g. shared experts).
        m = make_model(shared_ffn=768)
        self.assertGreater(kv_bytes(m, 1024, "f16"), 0)


class TestEnumerateCandidates(unittest.TestCase):
    def test_candidate_count(self):
        # (L+1) k-values x len(ub_grid) x len(kv_grid)
        m = make_model(L=4)
        cands = enumerate_candidates(m, vram_cap_mb=1000, ctx=1024,
                                     ub_grid=[128, 256], kv_grid=["f16", "q8_0"])
        self.assertEqual(len(cands), 5 * 2 * 2)

    def test_ids_sequential(self):
        m = make_model(L=4)
        cands = enumerate_candidates(m, vram_cap_mb=1000, ctx=1024,
                                     ub_grid=[128], kv_grid=["f16"])
        self.assertEqual([c["id"] for c in cands], [1, 2, 3, 4, 5])

    def test_frontier_monotonicity_resident_non_increasing(self):
        # GPU-resident bytes must be non-increasing as k grows
        m = make_model(L=4, attn_bytes=1000, expert_bytes=5000, embd_bytes=2000)
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[128], kv_grid=["f16"])
        residents = [c["resident_bytes"] for c in cands]
        for i in range(len(residents) - 1):
            self.assertGreaterEqual(residents[i], residents[i + 1],
                                    f"resident increased at k={i}->{i+1}")
        # k=0: all experts on GPU: 4*1000 + 2000 + 4*5000 = 26000
        self.assertEqual(residents[0], 4 * 1000 + 2000 + 4 * 5000)
        # k=L: no experts on GPU: 4*1000 + 2000 = 6000
        self.assertEqual(residents[-1], 4 * 1000 + 2000)

    def test_frontier_monotonicity_fits(self):
        # if k fits then k+1 fits (resident decreases with k)
        m = make_model(L=4, attn_bytes=1000, expert_bytes=5000, embd_bytes=2000)
        kv = kv_bytes(m, 1024, "q4_0")  # 589824
        margin = 512 * _MiB
        cap_bytes = 6000 + 3 * 5000 + kv + margin  # exactly fits k=1
        cap_mb = cap_bytes // _MiB + 1
        cands = enumerate_candidates(m, vram_cap_mb=cap_mb, ctx=1024,
                                     ub_grid=[128], kv_grid=["q4_0"], margin_mb=512)
        fits = [c["fits"] for c in cands]
        seen_fit = False
        for f in fits:
            if seen_fit:
                self.assertTrue(f, "a larger k stopped fitting after one fit")
            if f:
                seen_fit = True

    def test_nkvo_excludes_kv_from_vram_budget(self):
        m = make_model(L=4, attn_bytes=1000, expert_bytes=5000, embd_bytes=2000)
        ctx = 1024
        kv = kv_bytes(m, ctx, "q8_0")  # 1114112 bytes
        # Cap that fits resident(4)=6000 + margin but NOT + kv:
        # without nkvo, k=4 does not fit; with nkvo=True, KV is on CPU and
        # k=4 (and more) fit.
        cap_bytes = 6000 + 512 * _MiB + 1000
        cap_mb = -(-cap_bytes // _MiB)
        without = enumerate_candidates(m, vram_cap_mb=cap_mb, ctx=ctx,
                                       ub_grid=[128], kv_grid=["q8_0"],
                                       nkvo=False, margin_mb=512)
        with_nkvo = enumerate_candidates(m, vram_cap_mb=cap_mb, ctx=ctx,
                                         ub_grid=[128], kv_grid=["q8_0"],
                                         nkvo=True, margin_mb=512)
        fits_without = [c["fits"] for c in without]
        fits_with = [c["fits"] for c in with_nkvo]
        # nkvo must not reduce the number of fitting candidates
        self.assertGreaterEqual(sum(fits_with), sum(fits_without))
        # k=4 (smallest resident) does not fit without nkvo, fits with
        self.assertFalse(fits_without[-1])
        self.assertTrue(fits_with[-1])
        # kv_location recorded on every candidate
        self.assertTrue(all(c["kv_location"] == "vram" for c in without))
        self.assertTrue(all(c["kv_location"] == "cpu" for c in with_nkvo))
        # -nkvo is NOT a per-candidate flag: candidate flags unchanged
        for c in with_nkvo:
            if c["fits"]:
                self.assertNotIn("-nkvo", c["flags"])
                self.assertNotIn("--no-kv-offload", c["flags"])

    def test_nkvo_flags_unchanged_vs_default(self):
        # candidate flags must be identical with nkvo=True/False
        m = make_model(L=4)
        kw = dict(vram_cap_mb=100000, ctx=1024, ub_grid=[256], kv_grid=["q8_0"])
        a = enumerate_candidates(m, nkvo=False, **kw)
        b = enumerate_candidates(m, nkvo=True, **kw)
        self.assertEqual([c["flags"] for c in a], [c["flags"] for c in b])

    def test_margin_handling(self):
        m = make_model(L=2, attn_bytes=1000, expert_bytes=5000, embd_bytes=2000)
        ctx = 1024
        kv = kv_bytes(m, ctx, "f16")
        # resident(k) = 2*1000 + 2000 + (2-k)*5000; k=2 -> 4000
        base = 4000 + kv  # resident(2) + kv
        cap_mb = -(-(base + 100) // _MiB)  # just above base
        cands_no_margin = enumerate_candidates(
            m, vram_cap_mb=cap_mb, ctx=ctx, ub_grid=[128], kv_grid=["f16"],
            margin_mb=0)
        cands_margin = enumerate_candidates(
            m, vram_cap_mb=cap_mb, ctx=ctx, ub_grid=[128], kv_grid=["f16"],
            margin_mb=512)
        # k=2 (last candidate) fits without margin but not with
        self.assertTrue(cands_no_margin[-1]["fits"])
        self.assertFalse(cands_margin[-1]["fits"])

    def test_canonical_flags_k0(self):
        m = make_model(L=4)
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[256], kv_grid=["q8_0"])
        c0 = cands[0]  # k=0
        self.assertEqual(c0["ncmoe"], 0)
        self.assertEqual(c0["flags"],
                         ["-ngl", "99", "-ub", "256",
                          "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])

    def test_canonical_flags_k_mid(self):
        m = make_model(L=4)
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[256], kv_grid=["q8_0"])
        c2 = cands[2]  # k=2 (0<k<L)
        self.assertEqual(c2["ncmoe"], 2)
        self.assertEqual(c2["flags"],
                         ["-ngl", "99", "-ncmoe", "2", "-ub", "256",
                          "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])

    def test_canonical_flags_k_eq_L(self):
        m = make_model(L=4)
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[256], kv_grid=["q8_0"])
        cL = cands[4]  # k=L=4
        self.assertEqual(cL["ncmoe"], 4)
        self.assertEqual(cL["flags"],
                         ["-ngl", "99", "-cmoe", "-ub", "256",
                          "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])

    def test_infeasible_emitted_with_empty_flags_and_notes(self):
        m = make_model(L=4, attn_bytes=1000, expert_bytes=5000, embd_bytes=2000)
        cands = enumerate_candidates(m, vram_cap_mb=1, ctx=1024,
                                     ub_grid=[128, 256], kv_grid=["f16", "q8_0"])
        self.assertEqual(len(cands), 5 * 2 * 2)
        for c in cands:
            self.assertFalse(c["fits"])
            self.assertEqual(c["flags"], [])
            self.assertTrue(c["notes"], "infeasible candidate must have notes")
            self.assertIn("infeasible", c["notes"])

    def test_feasible_candidate_record_shape(self):
        m = make_model(L=4, attn_bytes=1000, expert_bytes=5000, embd_bytes=2000)
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[256], kv_grid=["q8_0"])
        c = cands[0]
        for field in ("id", "ncmoe", "ngl", "ub", "kv", "ctx", "fits",
                      "resident_bytes", "kv_bytes", "total_bytes",
                      "vram_cap_bytes", "kv_location", "flags", "notes"):
            self.assertIn(field, c)
        self.assertEqual(c["ngl"], 99)
        self.assertEqual(c["ub"], 256)
        self.assertEqual(c["kv"], "q8_0")
        self.assertEqual(c["ctx"], 1024)
        self.assertEqual(c["vram_cap_bytes"], 100000 * _MiB)
        self.assertEqual(c["total_bytes"], c["resident_bytes"] + c["kv_bytes"])
        self.assertEqual(c["kv_location"], "vram")
        self.assertTrue(c["fits"])
        self.assertEqual(c["notes"], "")

    def test_other_group_counted_in_resident(self):
        m = make_model(L=2, attn_bytes=1000, expert_bytes=5000,
                       embd_bytes=2000, other_bytes=700, with_other_tensor=True)
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[128], kv_grid=["f16"])
        # k=0: 2*1000 + 2000 + 700 + 2*5000 = 14700
        self.assertEqual(cands[0]["resident_bytes"], 14700)
        # k=2: 2*1000 + 2000 + 700 = 4700
        self.assertEqual(cands[2]["resident_bytes"], 4700)

    def test_no_attn_k_tensor_skips_cross_check(self):
        # attn_q-only tensors: no attn_k/v signal, cross-check is skipped
        m = make_model(L=2, with_attn_k_tensor=False)
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[128], kv_grid=["f16"])
        self.assertEqual(len(cands), 3)


class TestPlacementErrors(unittest.TestCase):
    def test_shared_experts_supported(self):
        # v0.1: shared_ffn>0 metadata + shexp tensors -> enumerated (not
        # raised). Shared bytes are GPU-resident for every k: resident_bytes
        # shifts by the same total for all k and the frontier stays
        # monotonic (each step down in k removes exactly one layer of
        # routed expert bytes).
        m = make_model(L=4, shared_ffn=768, shared_bytes=3000)
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[128], kv_grid=["f16"])
        self.assertEqual(len(cands), 5)
        shared_total = 4 * 3000
        residents = [c["resident_bytes"] for c in cands]
        # k=0: 4*1000 attn + 2000 embd + 4*5000 routed + 4*3000 shared
        self.assertEqual(residents[0], 4 * 1000 + 2000 + 4 * 5000 + shared_total)
        # k=L: 4*1000 attn + 2000 embd + 4*3000 shared (no routed on GPU)
        self.assertEqual(residents[-1], 4 * 1000 + 2000 + shared_total)
        for i in range(len(residents) - 1):
            # exactly one layer of routed experts moves to CPU per step
            self.assertEqual(residents[i] - residents[i + 1], 5000)
            self.assertGreaterEqual(residents[i], residents[i + 1])

    def test_shexp_tensor_with_zero_shared_ffn_metadata(self):
        # Choice (b): tensor inventory is ground truth. A shexp tensor
        # present while metadata expert_shared_feed_forward_length == 0
        # still has its bytes included in the resident base (no raise).
        m = make_model(L=2, shared_ffn=0, shared_bytes=3000)
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[128], kv_grid=["f16"])
        # k=0: 2*1000 attn + 2000 embd + 2*5000 routed + 2*3000 shared
        self.assertEqual(cands[0]["resident_bytes"], 20000)
        # k=L: 2*1000 + 2000 + 2*3000
        self.assertEqual(cands[-1]["resident_bytes"], 2 * 1000 + 2000 + 6000)

    def test_latent_experts_metadata_raises(self):
        m = make_model(latent=512)
        with self.assertRaises(PlacementError):
            enumerate_candidates(m, vram_cap_mb=1000, ctx=1024,
                                 ub_grid=[128], kv_grid=["f16"])

    def test_unknown_group_raises(self):
        m = make_model()
        m["tensors"].append({
            "name": "blk.0.weird.weight", "layer": 0, "group": "mystery",
            "ggml_type": "f16", "ggml_type_id": 1, "dims": [10, 10],
            "nelements": 10, "n_bytes": 20, "shard": 0,
        })
        with self.assertRaises(PlacementError):
            enumerate_candidates(m, vram_cap_mb=1000, ctx=1024,
                                 ub_grid=[128], kv_grid=["f16"])

    def test_dense_expert_count_zero_raises(self):
        m = make_model(expert_count=0)
        with self.assertRaises(PlacementError) as ctx:
            enumerate_candidates(m, vram_cap_mb=1000, ctx=1024,
                                 ub_grid=[128], kv_grid=["f16"])
        self.assertIn("not an MoE model", str(ctx.exception))

    def test_dense_no_expert_tensors_raises(self):
        m = make_model()
        m["tensors"] = [t for t in m["tensors"] if t["group"] != "expert"]
        with self.assertRaises(PlacementError) as ctx:
            enumerate_candidates(m, vram_cap_mb=1000, ctx=1024,
                                 ub_grid=[128], kv_grid=["f16"])
        self.assertIn("not an MoE model", str(ctx.exception))

    def test_head_dim_mismatch_raises(self):
        # metadata: head_count_kv=2, head_dim=64 -> expected attn_k output
        # dim 128; tensor says 256 (implies head_dim=128) -> PlacementError
        # with both values in the message (gemma4 pattern).
        m = make_model(L=2, head_count_kv=2, head_dim=64, attn_k_out_dim=256)
        with self.assertRaises(PlacementError) as ctx:
            enumerate_candidates(m, vram_cap_mb=1000, ctx=1024,
                                 ub_grid=[128], kv_grid=["f16"])
        msg = str(ctx.exception)
        self.assertIn("head_dim", msg)
        self.assertIn("64", msg)
        self.assertIn("256", msg)
        self.assertIn("attn_k", msg)

    def test_head_dim_mismatch_v_tensor_raises(self):
        m = make_model(L=2, head_count_kv=2, head_dim=64)
        # corrupt an attn_v tensor's dims (add one with wrong output dim)
        m["tensors"].append({
            "name": "blk.0.attn_v.weight", "layer": 0, "group": "attn",
            "ggml_type": "f16", "ggml_type_id": 1, "dims": [2048, 999],
            "nelements": 10, "n_bytes": 20, "shard": 0,
        })
        with self.assertRaises(PlacementError):
            enumerate_candidates(m, vram_cap_mb=1000, ctx=1024,
                                 ub_grid=[128], kv_grid=["f16"])

    def test_head_dim_match_passes(self):
        # dims consistent with metadata: no error
        m = make_model(L=2, head_count_kv=2, head_dim=64,
                       attn_k_out_dim=128)
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[128], kv_grid=["f16"])
        self.assertEqual(len(cands), 3)

    def test_head_dim_cross_check_skips_1d_tensors(self):
        # 1D attn_k_norm.weight (dims=[head_dim]) carries no output-dim
        # signal and must not trigger the cross-check.
        m = make_model(L=2, head_count_kv=2, head_dim=64)
        m["tensors"].append({
            "name": "blk.0.attn_k_norm.weight", "layer": 0, "group": "attn",
            "ggml_type": "f16", "ggml_type_id": 1, "dims": [64],
            "nelements": 64, "n_bytes": 128, "shard": 0,
        })
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[128], kv_grid=["f16"])
        self.assertEqual(len(cands), 3)

    def test_unaligned_kv_row_raises_in_enumerate(self):
        # head_count_kv=1, head_dim=100 -> 100 % 32 != 0 for q8_0
        m = make_model(L=2, head_count_kv=1, head_dim=100)
        with self.assertRaises(PlacementError):
            enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                 ub_grid=[128], kv_grid=["q8_0"])
        # f16 is fine (blck_size=1)
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[128], kv_grid=["f16"])
        self.assertEqual(len(cands), 3)



class TestSpecGrid(unittest.TestCase):
    """v2 part 1: spec-decode variants in the candidate grid."""

    def test_kv_bytes_n_layers(self):
        m = make_model(L=4, head_count_kv=2, head_dim=64)
        full = kv_bytes(m, 1024, "f16")
        self.assertEqual(kv_bytes(m, 1024, "f16", n_layers=1), full // 4)
        self.assertEqual(kv_bytes(m, 1024, "f16", n_layers=0), 0)

    def test_default_grid_unchanged(self):
        m = make_model(L=4, next_predict_count=1)
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[512], kv_grid=["f16"])
        self.assertTrue(all(c["spec"] == "off" for c in cands))
        self.assertTrue(all(c["draft_kv_bytes"] == 0 for c in cands))
        self.assertEqual(len(cands), 5)

    def test_spec_variants_emit_flags_and_draft_kv(self):
        m = make_model(L=4, next_predict_count=1)
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[512], kv_grid=["f16"],
                                     spec_grid=["off", "mtp3cpu"])
        self.assertEqual(len(cands), 10)  # 5 k x 2 spec
        by = {(c["ncmoe"], c["spec"]): c for c in cands}
        off = by[(2, "off")]
        spec = by[(2, "mtp3cpu")]
        self.assertEqual(off["flags"], ["-ngl", "99", "-ncmoe", "2", "-ub", "512",
                                        "--cache-type-k", "f16", "--cache-type-v", "f16"])
        self.assertEqual(spec["flags"][-5:], SPEC_VARIANTS["mtp3cpu"])
        self.assertIn("--spec-draft-cpu-moe", spec["flags"])
        # draft KV = 1 layer of the 4-layer model
        self.assertEqual(spec["draft_kv_bytes"], off["kv_bytes"] // 4)
        self.assertEqual(off["draft_kv_bytes"], 0)
        self.assertEqual(spec["total_bytes"],
                         off["total_bytes"] + spec["draft_kv_bytes"])

    def test_all_variants_flag_shapes(self):
        m = make_model(L=4, next_predict_count=2)
        cands = enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                     ub_grid=[512], kv_grid=["f16"],
                                     spec_grid=["mtp1cpu", "mtp3cpu", "mtp3gpu"])
        self.assertEqual(len(cands), 15)
        for c in cands:
            self.assertIn("--spec-type", c["flags"])
            self.assertIn("draft-mtp", c["flags"])
        n_max = {c["spec"]: c["flags"][c["flags"].index("--spec-draft-n-max") + 1]
                 for c in cands}
        self.assertEqual(n_max, {"mtp1cpu": "1", "mtp3cpu": "3", "mtp3gpu": "3"})
        has_cmoed = {c["spec"]: "--spec-draft-cpu-moe" in c["flags"] for c in cands}
        self.assertEqual(has_cmoed, {"mtp1cpu": True, "mtp3cpu": True, "mtp3gpu": False})
        # draft KV scales with next_predict_count=2
        self.assertEqual(cands[0]["draft_kv_bytes"],
                         kv_bytes(m, 1024, "f16", n_layers=2))

    def test_draft_kv_tips_feasibility(self):
        # cap sized so the off candidate fits but the spec candidate
        # (same config + draft KV) does not. ctx=4096 makes the draft KV
        # 2 MiB so an integer-MiB cap separates the two.
        m = make_model(L=4, next_predict_count=1)
        probe = enumerate_candidates(m, vram_cap_mb=100000, ctx=4096,
                                     ub_grid=[512], kv_grid=["f16"],
                                     margin_mb=0)
        off = next(c for c in probe if c["ncmoe"] == 4)
        need_off = off["resident_bytes"] + off["kv_bytes"]
        need_spec = need_off + off["kv_bytes"] // 4
        cap_mb = -(-need_off // _MiB)  # ceil: off fits
        self.assertLess(cap_mb * _MiB, need_spec)  # ...but spec does not
        cands = enumerate_candidates(m, vram_cap_mb=cap_mb, ctx=4096,
                                     ub_grid=[512], kv_grid=["f16"],
                                     margin_mb=0, spec_grid=["off", "mtp3cpu"])
        by = {(c["ncmoe"], c["spec"]): c for c in cands}
        self.assertTrue(by[(4, "off")]["fits"])
        self.assertFalse(by[(4, "mtp3cpu")]["fits"])
        self.assertIn("draft KV", by[(4, "mtp3cpu")]["notes"])
        self.assertEqual(by[(4, "mtp3cpu")]["flags"], [])

    def test_nkvo_zeroes_draft_kv_vram_side(self):
        m = make_model(L=4, next_predict_count=1)
        cands = enumerate_candidates(m, vram_cap_mb=1, ctx=1024,
                                     ub_grid=[512], kv_grid=["f16"],
                                     nkvo=True, margin_mb=0,
                                     spec_grid=["mtp3cpu"])
        # KV and draft KV both on CPU: only resident + margin counts
        c = next(c for c in cands if c["ncmoe"] == 4)
        self.assertEqual(c["kv_location"], "cpu")
        self.assertGreater(c["draft_kv_bytes"], 0)

    def test_spec_requires_mtp_model(self):
        m = make_model(L=4, next_predict_count=0)
        with self.assertRaises(PlacementError):
            enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                 ub_grid=[512], kv_grid=["f16"],
                                 spec_grid=["mtp3cpu"])

    def test_unknown_variant_raises(self):
        m = make_model(L=4, next_predict_count=1)
        with self.assertRaises(PlacementError):
            enumerate_candidates(m, vram_cap_mb=100000, ctx=1024,
                                 ub_grid=[512], kv_grid=["f16"],
                                 spec_grid=["eagle3"])

    def test_spec_variants_constant(self):
        self.assertEqual(SPEC_VARIANTS["off"], [])
        for name, flags in SPEC_VARIANTS.items():
            if name != "off":
                self.assertIn("--spec-type", flags)


class TestKvSpill(unittest.TestCase):
    """v2.2: opt-in KV-spill candidates (engine auto-KV-offload)."""

    def _cands(self, **kw):
        m = make_model(L=4, next_predict_count=1)
        args = dict(vram_cap_mb=1, ctx=1024, ub_grid=[512], kv_grid=["f16"],
                    margin_mb=0)
        args.update(kw)
        return enumerate_candidates(m, **args)

    def test_default_no_spill_kv_overflow_infeasible(self):
        # cap 1 MiB: resident (6000 B) fits, resident+KV (2 MiB) does not
        cands = self._cands()
        self.assertTrue(all(not c["fits"] for c in cands))
        self.assertTrue(all(c["kv_location"] == "vram" for c in cands))

    def test_spill_marks_kv_overflow_candidates_fitable(self):
        cands = self._cands(kv_spill=True)
        by_k = {c["ncmoe"]: c for c in cands}
        # k=4: resident 6000 B <= 1 MiB cap -> spill candidate
        c = by_k[4]
        self.assertTrue(c["fits"])
        self.assertEqual(c["kv_location"], "ram-spill")
        self.assertTrue(c["flags"])  # runnable flags emitted
        self.assertIn("RAM", c["notes"])
        self.assertIn("auto-KV-offload", c["notes"])

    def test_spill_does_not_rescue_overweight_resident(self):
        # resident alone exceeds cap -> infeasible even with spill
        m = make_model(L=4, embd_bytes=3 * _MiB)
        cands = enumerate_candidates(m, vram_cap_mb=1, ctx=1024,
                                     ub_grid=[512], kv_grid=["f16"],
                                     margin_mb=0, kv_spill=True)
        self.assertTrue(all(not c["fits"] for c in cands))

    def test_nkvo_wins_over_spill(self):
        cands = self._cands(kv_spill=True, nkvo=True)
        self.assertTrue(all(c["kv_location"] == "cpu" for c in cands))

    def test_spill_with_spec_draft_kv(self):
        cands = self._cands(kv_spill=True, spec_grid=["mtp3cpu"])
        spec = [c for c in cands if c["spec"] == "mtp3cpu" and c["fits"]]
        self.assertTrue(spec)
        for c in spec:
            self.assertEqual(c["kv_location"], "ram-spill")
            self.assertGreater(c["draft_kv_bytes"], 0)
            self.assertIn("draft KV", c["notes"])


class TestCpuTensors(unittest.TestCase):
    """v2.3: auto-detected -ot <stem>=CPU variants for large global tensors."""

    def test_stems_detected_with_exact_bytes(self):
        m = make_model(L=4, embd_bytes=3 * _MiB)
        stems = find_cpu_tensor_stems(m, _MiB)
        self.assertEqual(len(stems), 1)
        self.assertEqual(stems[0]["stem"], "token_embd")
        self.assertEqual(stems[0]["pattern"], "token_embd")
        self.assertEqual(stems[0]["bytes"], 3 * _MiB)

    def test_threshold_excludes_small_stems(self):
        m = make_model(L=4, embd_bytes=3 * _MiB)
        self.assertEqual(find_cpu_tensor_stems(m, 4 * _MiB), [])

    def test_per_layer_tensors_not_considered(self):
        # a huge per-layer expert tensor must not become a stem
        m = make_model(L=4, expert_bytes=5 * _MiB, embd_bytes=100)
        self.assertEqual(find_cpu_tensor_stems(m, _MiB), [])

    def test_default_off_no_variants(self):
        m = make_model(L=4, embd_bytes=3 * _MiB)
        cands = enumerate_candidates(m, vram_cap_mb=100, ctx=1024,
                                     ub_grid=[512], kv_grid=["f16"],
                                     margin_mb=0)
        self.assertEqual(len(cands), 5)
        self.assertTrue(all(c["cpu_tensors"] is None for c in cands))

    def test_variant_flags_and_resident_reduction(self):
        m = make_model(L=4, embd_bytes=3 * _MiB)
        cands = enumerate_candidates(m, vram_cap_mb=3, ctx=1024,
                                     ub_grid=[512], kv_grid=["f16"],
                                     margin_mb=0, cpu_tensors=True,
                                     cpu_tensor_min_bytes=_MiB)
        self.assertEqual(len(cands), 10)  # 5 k x 2 variants
        by = {(c["ncmoe"], c["cpu_tensors"]): c for c in cands}
        base, ot = by[(4, None)], by[(4, "token_embd")]
        # cap 3 MiB: base (resident 3 MiB + KV 2 MiB) infeasible,
        # ot variant (resident ~0 + KV 2 MiB) fits
        self.assertFalse(base["fits"])
        self.assertTrue(ot["fits"])
        self.assertEqual(ot["resident_bytes"], base["resident_bytes"] - 3 * _MiB)
        self.assertIn("-ot", ot["flags"])
        i = ot["flags"].index("-ot")
        self.assertEqual(ot["flags"][i + 1], "token_embd=CPU")
        self.assertNotIn("-ot", base["flags"])

    def test_both_fit_at_large_cap(self):
        m = make_model(L=4, embd_bytes=3 * _MiB)
        cands = enumerate_candidates(m, vram_cap_mb=6, ctx=1024,
                                     ub_grid=[512], kv_grid=["f16"],
                                     margin_mb=0, cpu_tensors=True,
                                     cpu_tensor_min_bytes=_MiB)
        self.assertTrue(all(c["fits"] for c in cands))

    def test_composes_with_spec_and_spill(self):
        m = make_model(L=4, embd_bytes=3 * _MiB, next_predict_count=1)
        cands = enumerate_candidates(m, vram_cap_mb=3, ctx=1024,
                                     ub_grid=[512], kv_grid=["f16"],
                                     margin_mb=0, cpu_tensors=True,
                                     cpu_tensor_min_bytes=_MiB,
                                     spec_grid=["off", "mtp3cpu"], kv_spill=True)
        # 5 k x 2 spec x 2 cpu variants
        self.assertEqual(len(cands), 20)
        ot_spec = [c for c in cands if c["cpu_tensors"] == "token_embd"
                   and c["spec"] == "mtp3cpu" and c["fits"]]
        self.assertTrue(ot_spec)
        for c in ot_spec:
            self.assertIn("-ot", c["flags"])
            self.assertIn("--spec-type", c["flags"])

if __name__ == "__main__":
    unittest.main()
