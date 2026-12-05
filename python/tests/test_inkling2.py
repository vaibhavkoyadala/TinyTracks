"""Inkling 2 Mini building blocks that need no checkpoint: NVFP4 dequant, layer types and the convolution
states. Checked against values worked out by hand and against a chunked-vs-whole run.

Run with: python/venv/bin/python -m unittest discover -s python/tests -v
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
from tinygrad import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import llm_inkling2 as L  # noqa: E402


def _text_config(local_ids: list[int], layers: int = 6) -> dict:
    return {
        "hidden_size": 2304, "num_hidden_layers": layers, "num_attention_heads": 24, "num_key_value_heads": 8,
        "head_dim": 128, "d_rel": 16, "rel_extent": 1024, "sliding_window_size": 1024,
        "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0,
        "log_scaling_n_floor": 8192, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6, "sconv_kernel_size": 4,
        "n_routed_experts": 128, "num_experts_per_tok": 8, "intermediate_size": 1152, "route_scale": 8.0,
        "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "final_logit_softcapping": 30.0, "vocab_size": 201024,
        "unpadded_vocab_size": 200058, "n_layers_per_attn_res_block": 6, "local_layer_ids": local_ids,
    }


class Fp8AndFp4Tables(unittest.TestCase):
    def test_e4m3_known_codes(self):
        self.assertEqual(L.E4M3[0x38], 1.0)    # exponent 7, mantissa 0
        self.assertEqual(L.E4M3[0x40], 2.0)    # exponent 8
        self.assertEqual(L.E4M3[0xB8], -1.0)   # sign bit
        self.assertEqual(L.E4M3[0x01], 2.0 ** -9)  # smallest subnormal
        self.assertTrue(math.isnan(L.E4M3[0x7F]))

    def test_e2m1_table(self):
        self.assertEqual(L.E2M1.tolist(), [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


class DequantNvfp4(unittest.TestCase):
    def test_known_values(self):
        # one expert, one row, 16 columns = one scale block. Byte 0: low nibble is column 0, high is column 1.
        codes = np.zeros((1, 1, 8), dtype=np.uint8)
        codes[0, 0, 0] = (3 << 4) | 2   # col0 = E2M1[2] = 1.0, col1 = E2M1[3] = 1.5
        codes[0, 0, 1] = (9 << 4) | 4   # col2 = E2M1[4] = 2.0, col3 = E2M1[9] = -0.5
        scales = np.full((1, 1, 1), 0x38, dtype=np.uint8)  # FP8 1.0
        amax = np.array([2.0], dtype=np.float32)
        denom = np.array([1.0], dtype=np.float32)          # factor = amax / denom = 2
        out = L.dequant_nvfp4(codes, scales, amax, denom)[0, 0].astype(np.float32)
        self.assertEqual(out[:4].tolist(), [2.0, 3.0, 4.0, -1.0])
        self.assertTrue(np.all(out[4:] == 0.0))

    def test_scale_is_per_block_of_16(self):
        codes = np.full((1, 1, 16), (2 << 4) | 2, dtype=np.uint8)   # 32 columns, every value is 1.0
        scales = np.array([[[0x38, 0x40]]], dtype=np.uint8)           # 1.0 then 2.0
        out = L.dequant_nvfp4(codes, scales, np.array([1.0], np.float32), np.array([1.0], np.float32))[0, 0]
        self.assertTrue(np.all(out[:16].astype(np.float32) == 1.0))
        self.assertEqual(out.shape[0], 32)
        self.assertTrue(np.all(out[16:].astype(np.float32) == 2.0))


class LayerTypes(unittest.TestCase):
    def test_local_ids_are_sliding_and_the_rest_full(self):
        c = L.build_config(_text_config(local_ids=[0, 1, 3, 4]), max_context=2048)
        self.assertEqual(c.is_full, (False, False, True, False, False, True))
        self.assertEqual(c.loop_start, 6)
        self.assertEqual(c.num_layers, 6)


def _static_ref(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """out[t] = (sum_j w[:, j] * x[t - 3 + j] + x[t]) / sqrt(5), zero before the start."""
    k = w.shape[1]
    pad = np.concatenate([np.zeros((k - 1, x.shape[1])), x])
    out = sum(w[:, j] * pad[j:j + x.shape[0]] for j in range(k))
    return (out + x) / math.sqrt(k + 1)


class ConvolutionStates(unittest.TestCase):
    def test_static_conv_matches_formula(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((7, 12)).astype(np.float32)
        w = rng.standard_normal((12, 4)).astype(np.float32)
        out, _ = L._static_conv(Tensor(x), Tensor(w), Tensor.zeros(3, 12), 4)
        np.testing.assert_allclose(out.numpy(), _static_ref(x, w), rtol=1e-5, atol=1e-5)

    def test_static_conv_chunking_matches_whole(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((9, 12)).astype(np.float32)
        w = Tensor(rng.standard_normal((12, 4)).astype(np.float32))
        whole, _ = L._static_conv(Tensor(x), w, Tensor.zeros(3, 12), 4)
        state = Tensor.zeros(3, 12)
        parts = []
        for chunk in (x[:4], x[4:6], x[6:]):
            y, state = L._static_conv(Tensor(chunk), w, state, 4)
            parts.append(y.numpy())
        np.testing.assert_allclose(np.concatenate(parts), whole.numpy(), rtol=1e-5, atol=1e-5)

    def test_dynamic_conv_chunking_matches_whole(self):
        cfg = L.build_config(_text_config(local_ids=[]), max_context=2048)
        rng = np.random.default_rng(3)
        states = rng.standard_normal((8, 1024)).astype(np.float32)
        dyn_in = rng.standard_normal((8, 2304)).astype(np.float32)
        static_w = Tensor(rng.standard_normal((4, 1024)).astype(np.float32) * 0.2)
        proj = Tensor(rng.standard_normal((32, 2304)).astype(np.float32) * 0.05)
        whole, _ = L._dynamic_conv(Tensor(states), Tensor(dyn_in), static_w, proj, Tensor.zeros(3, 1024), cfg)
        state = Tensor.zeros(3, 1024)
        parts = []
        for lo, hi in ((0, 3), (3, 8)):
            y, state = L._dynamic_conv(Tensor(states[lo:hi]), Tensor(dyn_in[lo:hi]), static_w, proj, state, cfg)
            parts.append(y.numpy())
        np.testing.assert_allclose(np.concatenate(parts), whole.numpy(), rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
