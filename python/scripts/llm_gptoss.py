"""GPT-OSS (GptOssForCausalLM) for tinygrad.

Follows the layout of Hugging Face transformers' gpt_oss implementation, which the checkpoint
was written for. Differences from the dense Llama/Qwen2 path in llm_model.py:

- attention sinks: each head has a learned logit that joins the softmax denominator and is
  then dropped, so a head can attend "nowhere".
- sliding-window attention on every other layer (128 tokens), full attention on the rest.
- YaRN-scaled RoPE (factor 32 over a 4096-token base), with the attention scale folded into cos/sin.
- mixture-of-experts: 32 experts, top-4 routing with softmax over the selected logits, and a
  clamped SwiGLU whose gate and up projections are interleaved in one matrix.
- expert weights are stored as MXFP4 (4-bit values with one 8-bit scale per 32 values). They are
  dequantized once at load time to float16.

Decode (one token) gathers the four selected experts. Prefill runs each expert over the chunk,
which keeps the shapes static for tinygrad's JIT.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from tinygrad import Device, Tensor, TinyJit, dtypes, nn
from tinygrad.uop.ops import resolve

from llm_model import Transformer, apply_rope

ARCHITECTURE = "GptOssForCausalLM"
SWIGLU_ALPHA = 1.702
MXFP4_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


@dataclass(frozen=True)
class GptOssConfig:
    num_blocks: int
    dim: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    num_experts: int
    experts_per_tok: int
    expert_dim: int
    vocab_size: int
    norm_eps: float
    max_context: int
    sliding_window: int
    layer_is_sliding: tuple[bool, ...]
    rope_theta: float
    yarn_factor: float
    yarn_original_ctx: int
    yarn_beta_fast: float
    yarn_beta_slow: float
    swiglu_limit: float


def build_config(cfg: dict, max_context: int) -> GptOssConfig:
    rope = cfg.get("rope_scaling") or {}
    types = cfg.get("layer_types") or ["sliding_attention" if i % 2 == 0 else "full_attention"
                                       for i in range(cfg["num_hidden_layers"])]
    return GptOssConfig(
        num_blocks=cfg["num_hidden_layers"],
        dim=cfg["hidden_size"],
        n_heads=cfg["num_attention_heads"],
        n_kv_heads=cfg["num_key_value_heads"],
        head_dim=cfg["head_dim"],
        num_experts=cfg["num_local_experts"],
        experts_per_tok=cfg["num_experts_per_tok"],
        expert_dim=cfg["intermediate_size"],
        vocab_size=cfg["vocab_size"],
        norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
        max_context=max_context,
        sliding_window=int(cfg.get("sliding_window", 128)),
        layer_is_sliding=tuple(t == "sliding_attention" for t in types),
        rope_theta=float(cfg.get("rope_theta", 10000.0)),
        yarn_factor=float(rope.get("factor", 1.0)),
        yarn_original_ctx=int(rope.get("original_max_position_embeddings", cfg.get("max_position_embeddings", 4096))),
        yarn_beta_fast=float(rope.get("beta_fast", 32.0)),
        yarn_beta_slow=float(rope.get("beta_slow", 1.0)),
        swiglu_limit=float(cfg.get("swiglu_limit", 7.0)),
    )


def yarn_inv_freq(dim: int, base: float, factor: float, original_ctx: int,
                  beta_fast: float, beta_slow: float) -> tuple[list[float], float]:
    """YaRN frequencies, as transformers computes them with truncate=False. Returns (inv_freq, mscale)."""
    half = dim // 2
    pos = [base ** (2 * i / dim) for i in range(half)]
    extrapolation = [1.0 / p for p in pos]
    interpolation = [1.0 / (factor * p) for p in pos]

    def correction_dim(num_rotations: float) -> float:
        return dim * math.log(original_ctx / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    low = max(correction_dim(beta_fast), 0.0)
    high = min(correction_dim(beta_slow), dim - 1.0)
    if high == low:
        high += 0.001
    ramp = [min(1.0, max(0.0, (i - low) / (high - low))) for i in range(half)]
    extrapolation_factor = [1.0 - r for r in ramp]
    inv = [interpolation[i] * (1 - extrapolation_factor[i]) + extrapolation[i] * extrapolation_factor[i]
           for i in range(half)]
    mscale = 0.1 * math.log(factor) + 1.0
    return inv, mscale


def rope_table(c: GptOssConfig) -> Tensor:
    inv, mscale = yarn_inv_freq(c.head_dim, c.rope_theta, c.yarn_factor, c.yarn_original_ctx,
                                c.yarn_beta_fast, c.yarn_beta_slow)
    freqs = Tensor.arange(c.max_context).unsqueeze(1) * Tensor(inv).unsqueeze(0)
    return freqs.cos().mul(mscale).cat(freqs.sin().mul(mscale), dim=-1).realize()


def swiglu(h: Tensor, limit: float) -> Tensor:
    """h holds gate and up interleaved on its last axis: [g0, u0, g1, u1, ...]."""
    pairs = h.reshape(*h.shape[:-1], -1, 2)
    gate = pairs[..., 0].minimum(limit)
    up = pairs[..., 1].maximum(-limit).minimum(limit)
    return (up + 1) * (gate * (gate * SWIGLU_ALPHA).sigmoid())


def dequant_mxfp4(blocks: Tensor, scales: Tensor) -> Tensor:
    """blocks: (E, out, G, 16) uint8 packed FP4 pairs; scales: (E, out, G) uint8 exponents.
    Returns (E, out, G*32) float16. Element 2j is the low nibble of byte j, 2j+1 the high nibble."""
    lut = Tensor(MXFP4_VALUES, dtype=dtypes.float32)
    lo = (blocks & 0x0F).cast(dtypes.int32)
    hi = (blocks >> 4).cast(dtypes.int32)
    vals = Tensor.stack(lut[lo], lut[hi], dim=-1)
    vals = vals.reshape(*blocks.shape[:-1], 32)
    scale = (scales.cast(dtypes.float32) - 127.0).exp2().unsqueeze(-1)
    out = (vals * scale).reshape(blocks.shape[0], blocks.shape[1], -1)
    return out.cast(dtypes.float16)


class GptOssBlock:
    def __init__(self, c: GptOssConfig, layer: int):
        self.c = c
        self.sliding = c.layer_is_sliding[layer]
        self.attn_norm = nn.RMSNorm(c.dim, c.norm_eps)
        self.ffn_norm = nn.RMSNorm(c.dim, c.norm_eps)
        q_out, kv_out = c.head_dim * c.n_heads, c.head_dim * c.n_kv_heads
        self.attn_q = nn.Linear(c.dim, q_out, bias=True)
        self.attn_k = nn.Linear(c.dim, kv_out, bias=True)
        self.attn_v = nn.Linear(c.dim, kv_out, bias=True)
        self.attn_output = nn.Linear(q_out, c.dim, bias=True)
        self.sinks: Tensor = Tensor.zeros(c.n_heads)
        self.router = nn.Linear(c.dim, c.num_experts, bias=True)
        self.gate_up_w: Tensor = Tensor.zeros(c.num_experts, 2 * c.expert_dim, c.dim, dtype=dtypes.float16)
        self.gate_up_b: Tensor = Tensor.zeros(c.num_experts, 2 * c.expert_dim, dtype=dtypes.float16)
        self.down_w: Tensor = Tensor.zeros(c.num_experts, c.dim, c.expert_dim, dtype=dtypes.float16)
        self.down_b: Tensor = Tensor.zeros(c.num_experts, c.dim, dtype=dtypes.float16)

    def _init_state(self, x: Tensor, freqs: Tensor, mask: Tensor) -> None:
        if not hasattr(self, "cache_kv"):
            c = self.c
            self.cache_kv = Tensor.zeros(2, x.shape[0], c.n_kv_heads, c.max_context, c.head_dim,
                                         dtype=dtypes.half, device=x.device)
            self.freqs_cis = freqs
            self.mask = mask

    def _attention(self, x: Tensor, start_pos) -> Tensor:
        c = self.c
        B, T, _ = x.shape
        q = self.attn_q(x).reshape(B, T, c.n_heads, c.head_dim).transpose(1, 2)
        k = self.attn_k(x).reshape(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        v = self.attn_v(x).reshape(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)

        freqs = self.freqs_cis[start_pos:start_pos + T]
        q = apply_rope(q, freqs)
        k = apply_rope(k, freqs)

        store = self.cache_kv[:, :, :, start_pos:start_pos + T, :].uop.store(Tensor.stack(k, v).cast(dtypes.half).uop)
        assigned = Tensor(self.cache_kv.uop.after(store))
        k = assigned[0, :, :, 0:start_pos + T, :].cast(q.dtype)
        v = assigned[1, :, :, 0:start_pos + T, :].cast(q.dtype)

        # Grouped-query attention: repeat each KV head for its group of query heads.
        groups = c.n_heads // c.n_kv_heads
        S = start_pos + T
        k = k.unsqueeze(2).expand(B, c.n_kv_heads, groups, S, c.head_dim).reshape(B, c.n_heads, S, c.head_dim)
        v = v.unsqueeze(2).expand(B, c.n_kv_heads, groups, S, c.head_dim).reshape(B, c.n_heads, S, c.head_dim)

        scores = (q @ k.transpose(-1, -2)) * (c.head_dim ** -0.5)
        scores = scores + self.mask[start_pos:start_pos + T, 0:S].reshape(1, 1, T, S)
        # Attention sink: one extra column per head that takes probability mass and is then dropped.
        sink = self.sinks.cast(scores.dtype).reshape(1, c.n_heads, 1, 1).expand(B, c.n_heads, T, 1)
        probs = scores.cat(sink, dim=-1).softmax(-1)[..., :-1]
        out = probs @ v
        return self.attn_output(out.transpose(1, 2).reshape(B, T, -1))

    def _moe(self, x: Tensor) -> Tensor:
        c = self.c
        B, T, D = x.shape
        flat = x.reshape(B * T, D)
        vals, idx = self.router(flat).topk(c.experts_per_tok)
        probs = vals.softmax(-1)  # (N, k): softmax over the selected experts only

        if resolve(B * T == 1):
            # Decode: run just the four selected experts.
            sel = idx[0]
            k = c.experts_per_tok
            gu = self.gate_up_w[sel].cast(flat.dtype).reshape(k * 2 * c.expert_dim, D)
            h = (flat @ gu.transpose(0, 1)).reshape(k, 2 * c.expert_dim) + self.gate_up_b[sel].cast(flat.dtype)
            act = swiglu(h, c.swiglu_limit)  # (k, F)
            out = (self.down_w[sel].cast(flat.dtype) @ act.unsqueeze(-1)).squeeze(-1) + self.down_b[sel].cast(flat.dtype)  # (k, D)
            return (out * probs[0].unsqueeze(-1)).sum(0).reshape(B, T, D)

        # Prefill: every expert runs on the chunk, weighted by its routing probability (0 if unselected).
        weights = ((idx.unsqueeze(-1) == Tensor.arange(c.num_experts).reshape(1, 1, -1)).cast(flat.dtype)
                   * probs.unsqueeze(-1)).sum(1)  # (N, E)
        y = Tensor.zeros(B * T, D, dtype=flat.dtype, device=x.device)
        for e in range(c.num_experts):
            h = flat @ self.gate_up_w[e].cast(flat.dtype).transpose(0, 1) + self.gate_up_b[e].cast(flat.dtype)
            act = swiglu(h, c.swiglu_limit)
            o = act @ self.down_w[e].cast(flat.dtype).transpose(0, 1) + self.down_b[e].cast(flat.dtype)
            y = y + o * weights[:, e:e + 1]
        return y.reshape(B, T, D)

    def __call__(self, x: Tensor, start_pos, freqs: Tensor, mask: Tensor) -> Tensor:
        self._init_state(x, freqs, mask)
        h = x + self._attention(self.attn_norm(x), start_pos)
        return (h + self._moe(self.ffn_norm(h))).contiguous()


class GptOssTransformer(Transformer):
    """Same generate/JIT/prefix-cache behaviour as Transformer, with GPT-OSS blocks."""

    def __init__(self, c: GptOssConfig):
        self.c = c
        self.max_context = c.max_context
        self.token_embd = nn.Embedding(c.vocab_size, c.dim)
        self.output_norm = nn.RMSNorm(c.dim, c.norm_eps)
        self.output = nn.Linear(c.dim, c.vocab_size, bias=False)
        self.blk: list[GptOssBlock] = [GptOssBlock(c, i) for i in range(c.num_blocks)]
        self._cached_tokens: list[int] = []
        self.prefill_jit = TinyJit(self.forward)
        self.rollout_jit = TinyJit(self.forward)
        self.freqs = rope_table(c)
        self.masks = {True: _attention_mask(c, sliding=True), False: _attention_mask(c, sliding=False)}
        for block in self.blk:
            block.freqs_cis = self.freqs
            block.mask = self.masks[block.sliding]

    def forward(self, tokens: Tensor, start_pos, temperature: Tensor) -> Tensor:
        x = self.token_embd(tokens).float()
        for block in self.blk:
            x = block(x, start_pos, self.freqs, self.masks[block.sliding])
        logits = self.output(self.output_norm(x[:, -1:]))[:, -1, :]
        return (logits / temperature.maximum(1e-12) - (Tensor.rand_like(logits).maximum(1e-12).log().neg()).log()).argmax(-1, keepdim=True)


def _attention_mask(c: GptOssConfig, sliding: bool) -> Tensor:
    """(max_context, max_context) additive mask: 0 where a query may see a key, -inf elsewhere."""
    rows = Tensor.arange(c.max_context).reshape(-1, 1)
    cols = Tensor.arange(c.max_context).reshape(1, -1)
    allowed = cols <= rows
    if sliding:
        allowed = allowed & ((rows - cols) < c.sliding_window)
    return Tensor.where(allowed, Tensor(0.0), Tensor(float("-inf"))).cast(dtypes.float32).realize()


def load_gptoss(raw: dict[str, Tensor], cfg: dict, max_context: int) -> GptOssTransformer:
    """raw: every checkpoint tensor, already on the compute device. Returns the model."""
    c = build_config(cfg, max_context)
    model = GptOssTransformer(c)

    def f16(t: Tensor) -> Tensor:
        return t.cast(dtypes.float16).realize()

    model.token_embd.weight = f16(raw["model.embed_tokens.weight"])
    model.output_norm.weight = f16(raw["model.norm.weight"])
    model.output.weight = f16(raw["lm_head.weight"])

    for i, block in enumerate(model.blk):
        p = f"model.layers.{i}."
        block.attn_norm.weight = f16(raw[p + "input_layernorm.weight"])
        block.ffn_norm.weight = f16(raw[p + "post_attention_layernorm.weight"])
        for proj, lin in (("q", block.attn_q), ("k", block.attn_k), ("v", block.attn_v), ("o", block.attn_output)):
            lin.weight = f16(raw[p + f"self_attn.{proj}_proj.weight"])
            lin.bias = f16(raw[p + f"self_attn.{proj}_proj.bias"])
        block.sinks = f16(raw[p + "self_attn.sinks"])
        block.router.weight = f16(raw[p + "mlp.router.weight"])
        block.router.bias = f16(raw[p + "mlp.router.bias"])
        block.gate_up_w = dequant_mxfp4(raw[p + "mlp.experts.gate_up_proj_blocks"],
                                        raw[p + "mlp.experts.gate_up_proj_scales"]).realize()
        block.gate_up_b = f16(raw[p + "mlp.experts.gate_up_proj_bias"])
        block.down_w = dequant_mxfp4(raw[p + "mlp.experts.down_proj_blocks"],
                                     raw[p + "mlp.experts.down_proj_scales"]).realize()
        block.down_b = f16(raw[p + "mlp.experts.down_proj_bias"])

        assert block.gate_up_w.shape == (c.num_experts, 2 * c.expert_dim, c.dim), block.gate_up_w.shape
        assert block.down_w.shape == (c.num_experts, c.dim, c.expert_dim), block.down_w.shape
    return model
