"""Qwen3.5 text decoder: tinygrad against a float64 numpy version of transformers' modeling_qwen3_5.py.

A tiny random model (3 Gated DeltaNet layers, then 1 full-attention layer) is run token by token through
both implementations. The logits must match, the JIT'd generate loop must pick the same greedy tokens,
and a second prompt that extends the first must reuse the caches and still match.
"""
import dataclasses
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from tinygrad import Tensor, dtypes  # noqa: E402

from llm_qwen35 import Qwen35Config, Qwen35Model, Step, config_from_hf  # noqa: E402

CFG = Qwen35Config(
    num_layers=4, dim=32, hidden_dim=48, n_heads=2, n_kv_heads=1, head_dim=16, rope_dim=8,
    rope_theta=10000.0, norm_eps=1e-6, vocab_size=40,
    layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
    k_heads=2, v_heads=4, k_dim=8, v_dim=8, conv_kernel=4, max_context=24,
)


def make_weights(cfg: Qwen35Config, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def mat(out_dim, in_dim):
        return rng.normal(0, 0.2, (out_dim, in_dim)).astype(np.float32)

    w = {"embed_tokens.weight": mat(cfg.vocab_size, cfg.dim), "norm.weight": rng.normal(0, 0.1, cfg.dim).astype(np.float32)}
    for i, kind in enumerate(cfg.layer_types):
        p = f"layers.{i}."
        w[p + "input_layernorm.weight"] = rng.normal(0, 0.1, cfg.dim).astype(np.float32)
        w[p + "post_attention_layernorm.weight"] = rng.normal(0, 0.1, cfg.dim).astype(np.float32)
        w[p + "mlp.gate_proj.weight"] = mat(cfg.hidden_dim, cfg.dim)
        w[p + "mlp.up_proj.weight"] = mat(cfg.hidden_dim, cfg.dim)
        w[p + "mlp.down_proj.weight"] = mat(cfg.dim, cfg.hidden_dim)
        if kind == "full_attention":
            w[p + "self_attn.q_proj.weight"] = mat(cfg.n_heads * cfg.head_dim * 2, cfg.dim)
            w[p + "self_attn.k_proj.weight"] = mat(cfg.n_kv_heads * cfg.head_dim, cfg.dim)
            w[p + "self_attn.v_proj.weight"] = mat(cfg.n_kv_heads * cfg.head_dim, cfg.dim)
            w[p + "self_attn.o_proj.weight"] = mat(cfg.dim, cfg.n_heads * cfg.head_dim)
            w[p + "self_attn.q_norm.weight"] = rng.normal(0, 0.1, cfg.head_dim).astype(np.float32)
            w[p + "self_attn.k_norm.weight"] = rng.normal(0, 0.1, cfg.head_dim).astype(np.float32)
        else:
            kd, vd = cfg.k_heads * cfg.k_dim, cfg.v_heads * cfg.v_dim
            w[p + "linear_attn.in_proj_qkv.weight"] = mat(2 * kd + vd, cfg.dim)
            w[p + "linear_attn.in_proj_z.weight"] = mat(vd, cfg.dim)
            w[p + "linear_attn.in_proj_b.weight"] = mat(cfg.v_heads, cfg.dim)
            w[p + "linear_attn.in_proj_a.weight"] = mat(cfg.v_heads, cfg.dim)
            w[p + "linear_attn.conv1d.weight"] = rng.normal(0, 0.3, (cfg.conv_dim, cfg.conv_kernel)).astype(np.float32)
            w[p + "linear_attn.dt_bias"] = rng.normal(0, 0.5, cfg.v_heads).astype(np.float32)
            w[p + "linear_attn.A"] = rng.uniform(0.1, 2.0, cfg.v_heads).astype(np.float32)
            w[p + "linear_attn.norm.weight"] = rng.normal(1, 0.1, cfg.v_dim).astype(np.float32)
            w[p + "linear_attn.out_proj.weight"] = mat(cfg.dim, vd)
    return w


# ----- float64 reference, written from modeling_qwen3_5.py -----

def _silu(x):
    return x / (1.0 + np.exp(-x))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _rms(x, w, eps):  # zero-centred RMSNorm
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * (1.0 + w)


def rope_row(cfg: Qwen35Config, pos: int) -> np.ndarray:
    """Rotary row for a text position: [cos halves | sin halves], as the model builds it."""
    inv = 1.0 / (cfg.rope_theta ** (np.arange(0, cfg.rope_dim, 2) / cfg.rope_dim))
    a = pos * inv
    return np.concatenate([np.cos(a), np.sin(a)])


def _rope_row(x, row, rd):
    half = rd // 2
    cos, sin = row[:half], row[half:rd]
    x1, x2 = x[..., :half], x[..., half:rd]
    out = x.copy()
    out[..., :half] = x1 * cos - x2 * sin
    out[..., half:rd] = x2 * cos + x1 * sin
    return out


def reference_logits(cfg: Qwen35Config, w: dict, tokens: list[int], vecs=None, rows=None) -> np.ndarray:
    """Logits after each token, computed the way transformers does (recurrent form, float64).

    `vecs[i]` (if not None) replaces the embedding at position i; `rows[i]` is the rotary row for position i.
    """
    w = {k: v.astype(np.float64) for k, v in w.items()}
    if rows is None:
        rows = [rope_row(cfg, p) for p in range(len(tokens))]
    kd = cfg.k_heads * cfg.k_dim
    hist = [np.zeros((cfg.conv_dim, cfg.conv_kernel - 1)) for _ in range(cfg.num_layers)]
    states = [np.zeros((cfg.v_heads, cfg.k_dim, cfg.v_dim)) for _ in range(cfg.num_layers)]
    keys = [[] for _ in range(cfg.num_layers)]
    vals = [[] for _ in range(cfg.num_layers)]
    out = []
    for pos, tok in enumerate(tokens):
        x = vecs[pos] if vecs is not None and vecs[pos] is not None else w["embed_tokens.weight"][tok]
        for i, kind in enumerate(cfg.layer_types):
            p = f"layers.{i}."
            h = _rms(x, w[p + "input_layernorm.weight"], cfg.norm_eps)
            if kind == "full_attention":
                qg = (h @ w[p + "self_attn.q_proj.weight"].T).reshape(cfg.n_heads, 2 * cfg.head_dim)
                q, gate = qg[:, :cfg.head_dim], qg[:, cfg.head_dim:].reshape(-1)
                q = _rms(q, w[p + "self_attn.q_norm.weight"], cfg.norm_eps)
                k = _rms((h @ w[p + "self_attn.k_proj.weight"].T).reshape(cfg.n_kv_heads, cfg.head_dim),
                         w[p + "self_attn.k_norm.weight"], cfg.norm_eps)
                v = (h @ w[p + "self_attn.v_proj.weight"].T).reshape(cfg.n_kv_heads, cfg.head_dim)
                q = _rope_row(q, rows[pos], cfg.rope_dim)
                k = _rope_row(k, rows[pos], cfg.rope_dim)
                keys[i].append(k)
                vals[i].append(v)
                K, V = np.stack(keys[i]), np.stack(vals[i])  # [len, kv_heads, hd]
                group = cfg.n_heads // cfg.n_kv_heads
                attn = np.zeros((cfg.n_heads, cfg.head_dim))
                for hq in range(cfg.n_heads):
                    kv = hq // group
                    s = K[:, kv] @ q[hq] * cfg.head_dim ** -0.5
                    s = np.exp(s - s.max())
                    attn[hq] = (s / s.sum()) @ V[:, kv]
                mix = (attn.reshape(-1) * _sigmoid(gate)) @ w[p + "self_attn.o_proj.weight"].T
            else:
                qkv = h @ w[p + "linear_attn.in_proj_qkv.weight"].T
                z = (h @ w[p + "linear_attn.in_proj_z.weight"].T).reshape(cfg.v_heads, cfg.v_dim)
                beta = _sigmoid(h @ w[p + "linear_attn.in_proj_b.weight"].T)
                a = h @ w[p + "linear_attn.in_proj_a.weight"].T
                window = np.concatenate([hist[i], qkv[:, None]], axis=1)
                hist[i] = window[:, 1:]
                mixed = _silu((window * w[p + "linear_attn.conv1d.weight"]).sum(-1))
                q = mixed[:kd].reshape(cfg.k_heads, cfg.k_dim)
                k = mixed[kd:2 * kd].reshape(cfg.k_heads, cfg.k_dim)
                v = mixed[2 * kd:].reshape(cfg.v_heads, cfg.v_dim)
                rep = cfg.v_heads // cfg.k_heads
                q, k = np.repeat(q, rep, axis=0), np.repeat(k, rep, axis=0)
                q = q / np.sqrt((q ** 2).sum(-1, keepdims=True) + 1e-6) * cfg.k_dim ** -0.5
                k = k / np.sqrt((k ** 2).sum(-1, keepdims=True) + 1e-6)
                g = -w[p + "linear_attn.A"] * np.log1p(np.exp(a + w[p + "linear_attn.dt_bias"]))
                S = states[i] * np.exp(g)[:, None, None]
                kv_mem = (S * k[:, :, None]).sum(1)
                delta = (v - kv_mem) * beta[:, None]
                S = S + k[:, :, None] * delta[:, None, :]
                states[i] = S
                o = (S * q[:, :, None]).sum(1)
                o = o / np.sqrt((o ** 2).mean(-1, keepdims=True) + cfg.norm_eps) * w[p + "linear_attn.norm.weight"]
                mix = (o * _silu(z)).reshape(-1) @ w[p + "linear_attn.out_proj.weight"].T
            x = x + mix
            h = _rms(x, w[p + "post_attention_layernorm.weight"], cfg.norm_eps)
            x = x + (_silu(h @ w[p + "mlp.gate_proj.weight"].T) * (h @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
        x = _rms(x, w["norm.weight"], cfg.norm_eps)
        out.append(x @ w["embed_tokens.weight"].T)
    return np.stack(out)


def build_model(cfg: Qwen35Config, w: dict, **kwargs) -> Qwen35Model:
    tensors = {k: Tensor(v.astype(np.float32)).realize() for k, v in w.items()}
    return Qwen35Model(cfg, tensors, dtype=dtypes.float32, **kwargs)


class Qwen35ReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = make_weights(CFG)
        cls.tokens = [3, 7, 1, 9, 30, 2, 11, 5]

    def test_logits_match_reference_token_by_token(self):
        model = build_model(CFG, self.w)
        ref = reference_logits(CFG, self.w, self.tokens)
        for pos, tok in enumerate(self.tokens):
            got = model.logits(tok, pos).numpy()[0]
            np.testing.assert_allclose(got, ref[pos], rtol=2e-3, atol=2e-3, err_msg=f"position {pos}")

    def test_jit_generate_matches_reference_greedy(self):
        prompt = [3, 7, 1, 9]
        model = build_model(CFG, self.w)
        got = list(itertools.islice(model.generate(list(prompt), temperature=0.0), 5))
        want = self._greedy(prompt, 5)
        self.assertEqual(got, want)

    def test_second_prompt_reuses_caches_and_matches(self):
        model = build_model(CFG, self.w)
        first = [3, 7, 1, 9]
        list(itertools.islice(model.generate(list(first), temperature=0.0), 2))
        # The second prompt extends the first, so the caches for the shared prefix are reused.
        second = first + [30, 2, 11]
        got = list(itertools.islice(model.generate(list(second), temperature=0.0), 4))
        self.assertEqual(got, self._greedy(second, 4))

    def test_snapshot_restores_shared_prefix_and_feeds_only_the_rest(self):
        # Snapshots every 2 tokens: a prompt that shares 5 tokens with the cache restores the one at 4.
        model = build_model(CFG, self.w, checkpoint_every=2)
        first = [3, 7, 1, 9, 30, 2]
        list(itertools.islice(model.generate(list(first), temperature=0.0), 2))
        second = [3, 7, 1, 9, 30, 11, 5]
        before = model.steps_run
        got = list(itertools.islice(model.generate(list(second), temperature=0.0), 3))
        self.assertEqual(got, self._greedy(second, 3))
        # Feeds tokens 4..6 of the new prompt (3 steps), then 2 more for the generated tokens.
        self.assertEqual(model.steps_run - before, (len(second) - 4) + 2)

    def test_empty_cache_drops_snapshots(self):
        model = build_model(CFG, self.w, checkpoint_every=2)
        prompt = [3, 7, 1, 9]
        list(itertools.islice(model.generate(list(prompt), temperature=0.0), 1))
        model._cached_tokens = []  # what the benchmark does to force a full prefill
        before = model.steps_run
        got = list(itertools.islice(model.generate(list(prompt), temperature=0.0), 3))
        self.assertEqual(got, self._greedy(prompt, 3))
        self.assertEqual(model.steps_run - before, len(prompt) + 2)

    def test_long_prompt_uses_chunks_and_matches_reference(self):
        # 70 positions: prefill runs as chunks of 32, 32, 4 and 2 (the last one is sampled separately).
        prompt = [(7 * i + 3) % CFG.vocab_size for i in range(70)]
        model = build_model(dataclasses.replace(CFG, max_context=128), self.w)
        got = list(itertools.islice(model.generate(list(prompt), temperature=0.0), 3))
        self.assertEqual(got, self._greedy(prompt, 3))
        # Every position is fed once (69 prompt positions in chunks, the last one in the sampling step) plus 2 decodes.
        self.assertEqual(model.steps_run, 70 + 2)

    def _greedy(self, prompt, n):
        tokens = list(prompt)
        out = []
        for _ in range(n):
            logits = reference_logits(CFG, self.w, tokens)[-1]
            tokens.append(int(np.argmax(logits)))
            out.append(tokens[-1])
        return out


class MultimodalStepsTest(unittest.TestCase):
    """Image positions replace the embedding with a vision feature and carry their own rotary row."""
    PAD = 30

    @classmethod
    def setUpClass(cls):
        cls.w = make_weights(CFG, seed=1)
        cls.rng = np.random.default_rng(7)

    def _image_inputs(self, n, digest):
        vecs = [self.rng.normal(0, 0.5, CFG.dim).astype(np.float32) for _ in range(n)]
        keys = [("img", digest, r) for r in range(n)]
        return vecs, keys

    def _prompt(self, vecs_by_image, keys_by_image):
        tokens, vecs, keys, rows = [3, 7], [None, None], [3, 7], []
        rows = [rope_row(CFG, p) for p in range(2)]
        for vecs_i, keys_i in zip(vecs_by_image, keys_by_image):
            for v, k in zip(vecs_i, keys_i):
                tokens.append(self.PAD)
                vecs.append(v)
                keys.append(k)
                a = self.rng.uniform(-np.pi, np.pi, CFG.rope_dim // 2)   # arbitrary MRoPE-like rows for images
                rows.append(np.concatenate([np.cos(a), np.sin(a)]))
        for t in (5, 9):
            tokens.append(t)
            vecs.append(None)
            keys.append(t)
            rows.append(rope_row(CFG, len(rows)))
        return tokens, vecs, keys, rows

    def _steps(self, tokens, vecs, keys, rows):
        out = []
        for t, v, k, r in zip(tokens, vecs, keys, rows):
            freq = Tensor(np.asarray(r, dtype=np.float32).reshape(1, 1, 1, CFG.rope_dim)).realize()
            vec = None if v is None else Tensor(np.asarray(v, dtype=np.float32).reshape(1, 1, -1)).realize()
            out.append(Step(k, t, vec, freq))
        return out

    def _greedy(self, tokens, vecs, rows, n):
        tokens, vecs, rows = list(tokens), list(vecs), list(rows)
        out = []
        for _ in range(n):
            nxt = int(np.argmax(reference_logits(CFG, self.w, tokens, vecs, rows)[-1]))
            out.append(nxt)
            tokens.append(nxt)
            vecs.append(None)
            rows.append(rope_row(CFG, len(rows)))
        return out

    def test_image_request_matches_reference(self):
        vecs, keys = self._image_inputs(4, "digest-a")
        tokens, all_vecs, all_keys, rows = self._prompt([vecs], [keys])
        model = build_model(CFG, self.w)
        got = list(itertools.islice(model.generate_steps(self._steps(tokens, all_vecs, all_keys, rows),
                                                         next_pos=len(tokens), temperature=0.0), 3))
        self.assertEqual(got, self._greedy(tokens, all_vecs, rows, 3))

    def test_different_image_is_not_served_from_cache(self):
        vecs_a, keys_a = self._image_inputs(4, "digest-a")
        vecs_b, keys_b = self._image_inputs(4, "digest-b")
        model = build_model(CFG, self.w)
        tok_a, va, ka, ra = self._prompt([vecs_a], [keys_a])
        list(itertools.islice(model.generate_steps(self._steps(tok_a, va, ka, ra), len(tok_a), 0.0), 2))
        tok_b, vb, kb, rb = self._prompt([vecs_b], [keys_b])
        got = list(itertools.islice(model.generate_steps(self._steps(tok_b, vb, kb, rb), len(tok_b), 0.0), 3))
        self.assertEqual(got, self._greedy(tok_b, vb, rb, 3))

    def test_same_image_reuses_cache(self):
        vecs, keys = self._image_inputs(4, "digest-a")
        model = build_model(CFG, self.w, checkpoint_every=2)
        tok, v, k, r = self._prompt([vecs], [keys])
        list(itertools.islice(model.generate_steps(self._steps(tok, v, k, r), len(tok), 0.0), 2))
        before = model.steps_run
        got = list(itertools.islice(model.generate_steps(self._steps(tok, v, k, r), len(tok), 0.0), 3))
        self.assertEqual(got, self._greedy(tok, v, r, 3))
        # The whole prompt is cached (through a snapshot), so only the new tokens are fed.
        self.assertLess(model.steps_run - before, len(tok) + 2)


class Qwen35ConfigTest(unittest.TestCase):
    def test_reads_text_config_of_qwen35_4b(self):
        hf = {
            "tie_word_embeddings": True,
            "text_config": {
                "attn_output_gate": True, "head_dim": 256, "hidden_size": 2560, "intermediate_size": 9216,
                "num_attention_heads": 16, "num_hidden_layers": 32, "num_key_value_heads": 4, "vocab_size": 248320,
                "rms_norm_eps": 1e-6, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
                "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
                "layer_types": ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(32)],
            }
        }
        cfg = config_from_hf(hf, max_context=4096)
        self.assertEqual(cfg.num_layers, 32)
        self.assertEqual(cfg.rope_dim, 64)
        self.assertEqual(cfg.conv_dim, 2 * 16 * 128 + 32 * 128)
        self.assertEqual([i for i, t in enumerate(cfg.layer_types) if t == "full_attention"], [3, 7, 11, 15, 19, 23, 27, 31])


if __name__ == "__main__":
    unittest.main()
