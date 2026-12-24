"""Tests for src/moe_pick/placement.py — Task B. stdlib unittest only."""

import unittest

from src.moe_pick.placement import (
    PlacementError,
    enumerate_candidates,
    kv_bytes,
)

_MiB = 1024 * 1024


def make_model(L=4, attn_bytes=1000, expert_bytes=5000, embd_bytes=2000,
               other_bytes=0, head_count_kv=2, head_dim=64, ctx_len=1024,
               shared_ffn=0, latent=None, with_other_tensor=False):
    """Build a synthetic model.json dict per V0-BUILD.md Interface 1.

    Each layer gets one 'attn' tensor and one 'expert' tensor with the
    given n_bytes; one 'embd' tensor; optionally one 'other' tensor.
    """
    tensors = [{
        "name": "token_embd.weight", "layer": None, "group": "embd",
        "ggml_type": "f16", "ggml_type_id": 1, "nelements": embd_bytes // 2,
        "n_bytes": embd_bytes, "shard": 0,
    }]
    if with_other_tensor:
        tensors.append({
            "name": "output.weight", "layer": None, "group": "other",
            "ggml_type": "f16", "ggml_type_id": 1, "nelements": other_bytes // 2,
            "n_bytes": other_bytes, "shard": 0,
        })
    for i in range(L):
        tensors.append({
            "name": f"blk.{i}.attn_q.weight", "layer": i, "group": "attn",
            "ggml_type": "f16", "ggml_type_id": 1, "nelements": attn_bytes // 2,
            "n_bytes": attn_bytes, "shard": 0,
        })
        tensors.append({
            "name": f"blk.{i}.ffn_gate_exps.weight", "layer": i, "group": "expert",
            "ggml_type": "q4_0", "ggml_type_id": 2,
            "nelements": expert_bytes * 2, "n_bytes": expert_bytes, "shard": 0,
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
        "expert_count": 8,
        "expert_used_count": 2,
        "expert_feed_forward_length": 768,
        "expert_shared_feed_forward_length": shared_ffn,
        "expert_latent_length": latent,
        "context_length": ctx_len,
        "embedding_length": 2048,
        "head_count": 8,
        "head_count_kv": head_count_kv,
        "head_dim": head_dim,
        "next_predict_count": 0,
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

    def test_ceil_division(self):
        # ctx such that elements are NOT a multiple of 32:
        # hkv=1, hd=1, ctx=33 -> 33 elements -> ceil(33/32)=2 blocks
        m = make_model(L=1, head_count_kv=1, head_dim=1)
        # q8_0: 2 blocks * 34 B * 2 (K+V) * 1 layer = 136
        self.assertEqual(kv_bytes(m, 33, "q8_0"), 2 * 2 * 34)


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
        # one candidate per k (ub_grid and kv_grid have 1 element each)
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
        # cap chosen so that small k don't fit but large k do
        # resident(0) = 26000, resident(4) = 6000; kv(f16,ctx=1024) = 2097152
        # That's huge; use a bigger cap and a kv type that fits partially.
        # Instead: set cap so that resident + kv + margin straddles.
        kv = kv_bytes(m, 1024, "q4_0")  # 589824
        # resident(k) = 6000 + (4-k)*5000; k=0 -> 26000, k=4 -> 6000
        # Pick cap = 6000 + 589824 + 512*MiB - 1 byte short for k=0..?
        # Simpler: cap between resident(1)+kv+margin and resident(0)+kv+margin
        margin = 512 * _MiB
        cap_bytes = 6000 + 3 * 5000 + kv + margin  # exactly fits k=1
        cap_mb = cap_bytes // _MiB + 1  # round up to whole MiB
        cands = enumerate_candidates(m, vram_cap_mb=cap_mb, ctx=1024,
                                     ub_grid=[128], kv_grid=["q4_0"], margin_mb=512)
        fits = [c["fits"] for c in cands]
        # once a k fits, all larger k must fit
        seen_fit = False
        for f in fits:
            if seen_fit:
                self.assertTrue(f, "a larger k stopped fitting after one fit")
            if f:
                seen_fit = True

    def test_cache_ram_reduces_vram_need(self):
        m = make_model(L=4, attn_bytes=1000, expert_bytes=5000, embd_bytes=2000)
        ctx = 1024
        kv = kv_bytes(m, ctx, "q8_0")  # 1114112 bytes
        # Pick a cap that fits resident(4)=6000 + margin but NOT + kv:
        # without cache_ram, k=4 does not fit; with cache_ram covering the
        # whole KV cache, kv_vram = 0 and k=4 fits.
        cap_bytes = 6000 + 512 * _MiB + 1000  # resident(4) + margin + slack
        cap_mb = -(-cap_bytes // _MiB)
        cache_ram_mb = -(-kv // _MiB)  # ceil(kv / MiB): covers all KV
        without = enumerate_candidates(m, vram_cap_mb=cap_mb, ctx=ctx,
                                       ub_grid=[128], kv_grid=["q8_0"],
                                       cache_ram_mb=0, margin_mb=512)
        with_cram = enumerate_candidates(m, vram_cap_mb=cap_mb, ctx=ctx,
                                         ub_grid=[128], kv_grid=["q8_0"],
                                         cache_ram_mb=cache_ram_mb, margin_mb=512)
        fits_without = [c["fits"] for c in without]
        fits_with = [c["fits"] for c in with_cram]
        # cache_ram must not reduce the number of fitting candidates
        self.assertGreaterEqual(sum(fits_with), sum(fits_without))
        # k=4 (smallest resident) does not fit without cache_ram, fits with
        self.assertFalse(fits_without[-1])
        self.assertTrue(fits_with[-1])

    def test_margin_handling(self):
        m = make_model(L=2, attn_bytes=1000, expert_bytes=5000, embd_bytes=2000)
        ctx = 1024
        kv = kv_bytes(m, ctx, "f16")
        # resident(k) = 2*1000 + 2000 + (2-k)*5000
        # k=2 -> 4000; k=1 -> 9000; k=0 -> 14000
        # cap so that k=2 fits only with margin_mb=0
        base = 4000 + kv  # resident(2) + kv
        # margin_mb=0: fits if base <= cap
        # margin_mb=512: needs base + 512MiB <= cap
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
        # tiny cap: nothing fits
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
                      "vram_cap_bytes", "flags", "notes"):
            self.assertIn(field, c)
        self.assertEqual(c["ngl"], 99)
        self.assertEqual(c["ub"], 256)
        self.assertEqual(c["kv"], "q8_0")
        self.assertEqual(c["ctx"], 1024)
        self.assertEqual(c["vram_cap_bytes"], 100000 * _MiB)
        self.assertEqual(c["total_bytes"], c["resident_bytes"] + c["kv_bytes"])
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


class TestPlacementErrors(unittest.TestCase):
    def test_shared_experts_metadata_raises(self):
        m = make_model(shared_ffn=768)
        with self.assertRaises(PlacementError):
            enumerate_candidates(m, vram_cap_mb=1000, ctx=1024,
                                 ub_grid=[128], kv_grid=["f16"])

    def test_latent_experts_metadata_raises(self):
        m = make_model(latent=512)
        with self.assertRaises(PlacementError):
            enumerate_candidates(m, vram_cap_mb=1000, ctx=1024,
                                 ub_grid=[128], kv_grid=["f16"])

    def test_shared_expert_tensor_raises(self):
        m = make_model()
        m["tensors"].append({
            "name": "blk.0.ffn_gate_ch_exps.weight", "layer": 0,
            "group": "shared_expert", "ggml_type": "q4_0", "ggml_type_id": 2,
            "nelements": 100, "n_bytes": 100, "shard": 0,
        })
        with self.assertRaises(PlacementError):
            enumerate_candidates(m, vram_cap_mb=1000, ctx=1024,
                                 ub_grid=[128], kv_grid=["f16"])

    def test_unknown_group_raises(self):
        m = make_model()
        m["tensors"].append({
            "name": "blk.0.weird.weight", "layer": 0, "group": "mystery",
            "ggml_type": "f16", "ggml_type_id": 1,
            "nelements": 10, "n_bytes": 20, "shard": 0,
        })
        with self.assertRaises(PlacementError):
            enumerate_candidates(m, vram_cap_mb=1000, ctx=1024,
                                 ub_grid=[128], kv_grid=["f16"])

    def test_kv_bytes_does_not_validate_model(self):
        # kv_bytes is a pure function of metadata; it should work even on a
        # model that enumerate_candidates would reject.
        m = make_model(shared_ffn=768)
        # should not raise
        self.assertGreater(kv_bytes(m, 1024, "f16"), 0)


if __name__ == "__main__":
    unittest.main()
