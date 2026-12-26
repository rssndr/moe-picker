"""Ceiling model tests — hand-computed byte math on a synthetic model."""

import unittest

from moe_pick.ceiling import (CeilingError, active_bytes, annotate_candidate,
                              ceiling_tps, per_expert_bytes, should_prune)


def _model():
    """2 layers, 4 experts, top-2, f16 everything for easy hand math.

    Per layer: attn 100 B (split q 40 / k 30 / v 30 — the k/v tensors make
    the layer KV-carrying for attention_layers(), r17), routed experts
    4 × 50 B = 200 B, shared 30 B.
    embd: token_embd 1000 B, output 2000 B. head_count_kv=1, head_dim=4,
    so KV per token per matrix = 4 elems; f16 = 2 B/elem → K+V = 16 B/token/layer.
    """
    tensors = [
        {"name": "token_embd.weight", "layer": None, "group": "embd", "n_bytes": 1000},
        {"name": "output.weight", "layer": None, "group": "embd", "n_bytes": 2000},
    ]
    for layer in range(2):
        tensors += [
            {"name": f"blk.{layer}.attn_q.weight", "layer": layer, "group": "attn", "n_bytes": 40},
            {"name": f"blk.{layer}.attn_k.weight", "layer": layer, "group": "attn", "n_bytes": 30},
            {"name": f"blk.{layer}.attn_v.weight", "layer": layer, "group": "attn", "n_bytes": 30},
            {"name": f"blk.{layer}.ffn_gate_exps.weight", "layer": layer, "group": "expert", "n_bytes": 200},
            {"name": f"blk.{layer}.ffn_up_shexp.weight", "layer": layer, "group": "shared_expert", "n_bytes": 30},
        ]
    return {
        "block_count": 2, "expert_count": 4, "expert_used_count": 2,
        "head_count_kv": 1, "head_dim": 4, "tensors": tensors,
    }


def _cand(ncmoe, kv="f16"):
    return {"ncmoe": ncmoe, "kv": kv, "ub": 128, "fits": True, "flags": []}


class TestPerExpertBytes(unittest.TestCase):
    def test_average(self):
        # 400 B total over 2 layers × 4 experts = 50 B per expert per layer
        self.assertEqual(per_expert_bytes(_model()), 50.0)

    def test_dense_raises(self):
        m = _model()
        m["expert_count"] = 0
        with self.assertRaises(CeilingError):
            per_expert_bytes(m)


class TestActiveBytes(unittest.TestCase):
    def test_k0_all_gpu(self):
        a = active_bytes(_model(), _cand(0), seq_len=10)
        # ram: no CPU experts, KV on GPU → 0
        self.assertEqual(a["ram"], 0)
        # vram: 2 layers × 2 used × 50 B + shared 60 + attn 200 + output 2000
        #       + KV read = whole cache at seq_len 10 = 2 × 16 × 10 = 320
        self.assertEqual(a["vram"], 200 + 60 + 200 + 2000 + 320)

    def test_k1_half_cpu(self):
        a = active_bytes(_model(), _cand(1), seq_len=10)
        self.assertEqual(a["ram"], 1 * 2 * 50)                     # 100
        self.assertEqual(a["vram"], 100 + 60 + 200 + 2000 + 320)    # 2680

    def test_k2_all_cpu_cmoe(self):
        a = active_bytes(_model(), _cand(2), seq_len=10)
        self.assertEqual(a["ram"], 2 * 2 * 50)                     # 200
        self.assertEqual(a["vram"], 60 + 200 + 2000 + 320)          # shared+attn+output+KV stay GPU

    def test_nkvo_moves_kv_to_ram(self):
        gpu = active_bytes(_model(), _cand(1), nkvo=False, seq_len=10)
        cpu = active_bytes(_model(), _cand(1), nkvo=True, seq_len=10)
        self.assertEqual(cpu["ram"] - gpu["ram"], 320)   # KV read moved
        self.assertEqual(gpu["vram"] - cpu["vram"], 320)

    def test_seq_len_scales_kv(self):
        a = active_bytes(_model(), _cand(0), seq_len=100)
        b = active_bytes(_model(), _cand(0), seq_len=10)
        self.assertEqual(a["vram"] - b["vram"], 320 * 9)  # 10× seq_len → 10× KV read


class TestCeilingTps(unittest.TestCase):
    def test_ram_bound_binding(self):
        # additive model (r21): t = 200/10e9 + 2492/300e9 = 28.3 ns;
        # the ram term (20 ns) is the larger one -> binding "ram"
        c = ceiling_tps({"ram": 200, "vram": 2492}, bw_ram_gbs=10, bw_vram_gbs=300)
        self.assertAlmostEqual(c["ceiling_tps"],
                               1.0 / (200 / 10e9 + 2492 / 300e9))
        self.assertEqual(c["binding"], "ram")
        self.assertEqual(c["basis"], "additive-bandwidth")

    def test_vram_bound_binding(self):
        # vram term (3.3 ms) dwarfs the ram term (10 ns) -> binding "vram"
        c = ceiling_tps({"ram": 100, "vram": 10 ** 9}, bw_ram_gbs=10, bw_vram_gbs=300)
        self.assertAlmostEqual(c["ceiling_tps"],
                               1.0 / (100 / 10e9 + 10 ** 9 / 300e9))
        self.assertEqual(c["binding"], "vram")
        self.assertEqual(c["basis"], "additive-bandwidth")

    def test_no_bandwidth_data(self):
        c = ceiling_tps({"ram": 200, "vram": 100})
        self.assertIsNone(c["ceiling_tps"])
        self.assertEqual(c["basis"], "no-bandwidth-data")

    def test_only_ram_known(self):
        c = ceiling_tps({"ram": 200, "vram": 100}, bw_ram_gbs=10)
        self.assertAlmostEqual(c["ceiling_tps"], 10e9 / 200)


class TestAnnotate(unittest.TestCase):
    def test_fields_added(self):
        out = annotate_candidate(_model(), _cand(1), seq_len=10, bw_ram_gbs=18)
        self.assertEqual(out["active_ram_bytes"], 100)
        self.assertIsNotNone(out["ceiling_tps"])
        self.assertEqual(out["ceiling_basis"], "additive-bandwidth")
        # original candidate untouched
        self.assertNotIn("ceiling_tps", _cand(1))





    def test_spec_candidate_not_modeled(self):
        """v2: spec candidates get no ceiling (acceptance rate unknown)."""
        m = _model()
        cand = {"ncmoe": 2, "kv": "f16", "spec": "mtp3cpu"}
        out = annotate_candidate(m, cand, seq_len=64, bw_ram_gbs=18.0)
        self.assertIsNone(out["ceiling_tps"])
        self.assertEqual(out["ceiling_basis"], "spec-not-modeled")
        self.assertIsNone(out["ceiling_binding"])
        # off candidates still annotated normally
        off = annotate_candidate(m, {"ncmoe": 2, "kv": "f16", "spec": "off"},
                                 seq_len=64, bw_ram_gbs=18.0)
        self.assertIsNotNone(off["ceiling_tps"])


class TestShouldPrune(unittest.TestCase):
    """Opt-in adaptive pruning gate (v1)."""

    def test_not_yet_measured_never_pruned(self):
        self.assertFalse(should_prune({"ceiling_tps": 10.0}, best_measured_tps=30.0,
                                     margin=0.15, already_measured=False))

    def test_no_ceiling_data_never_pruned(self):
        self.assertFalse(should_prune({"ceiling_tps": None}, best_measured_tps=30.0,
                                     margin=0.15, already_measured=True))
        self.assertFalse(should_prune({}, best_measured_tps=30.0,
                                     margin=0.15, already_measured=True))

    def test_no_best_measured_never_pruned(self):
        self.assertFalse(should_prune({"ceiling_tps": 10.0}, best_measured_tps=None,
                                     margin=0.15, already_measured=True))

    def test_ceiling_below_threshold_pruned(self):
        # 25.0 < 30.0 * (1 - 0.15) = 25.5
        self.assertTrue(should_prune({"ceiling_tps": 25.0}, best_measured_tps=30.0,
                                     margin=0.15, already_measured=True))

    def test_ceiling_above_threshold_kept(self):
        self.assertFalse(should_prune({"ceiling_tps": 26.0}, best_measured_tps=30.0,
                                     margin=0.15, already_measured=True))

    def test_ceiling_exactly_at_threshold_kept(self):
        self.assertFalse(should_prune({"ceiling_tps": 25.5}, best_measured_tps=30.0,
                                     margin=0.15, already_measured=True))

if __name__ == "__main__":
    unittest.main()
