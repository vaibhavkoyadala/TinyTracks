"""Inkling 2 Mini text decoder (Inkling2LoopForConditionalGeneration) for tinygrad.

Follows Hugging Face transformers' modeling_inkling2_loop.py, text path only (vision and the MTP
heads are not loaded). The checkpoint stores its tensors under the original names and its experts as
NVFP4, so the loader maps names as transformers' conversion_mapping does and dequantizes the experts.

What makes this model differ from the dense Llama/Qwen path in llm_model.py:

- Attention residuals: a layer reads a learned-query attention over the states at the block boundaries
  (every 6 layers) plus the current partial state. This is per token, with no sequence dependence.
- Loop: layers 6..17 run three times with shared weights. Passes 2 and 3 restart from the pre-loop state
  and receive "messages" from the previous pass through gated mixes of the states (message gates).
- Attention: per-head learned scale and L2 clipping of queries and keys, a learned relative-position
  bias (16-dim per-token states projected onto a bank of 1024 distance profiles), attention sinks, and a
  sigmoid output gate. Full-attention layers add a position-dependent log scale. Layers 5, 11, 17, 23 are
  full attention, the rest sliding-window (1024). No RoPE.
- Short convolutions after each sub-block. Keys and values in full layers use a dynamic convolution whose
  taps depend on the token.
- MoE: 128 routed experts, top-8, sigmoid routing with a selection bias, a gate and up softcap in the SwiGLU.

Every call handles one token, prompt tokens included, through one compiled graph (TinyJit). The KV caches
are fixed-size buffers written at the token's slot, and the convolution states are inputs and outputs. Each loop
pass has its own cache entries.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tinygrad import Tensor, TinyJit, UOp, dtypes

ARCHITECTURE = "Inkling2LoopForConditionalGeneration"
PREFILL_CHUNK = 64
NEG = -1e9
EPS = 1e-6

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                dtype=np.float32)


def _e4m3_table() -> np.ndarray:
    table = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if b & 0x80 else 1.0
        e, m = (b >> 3) & 0xF, b & 0x7
        if e == 0xF and m == 0x7:
            table[b] = np.nan
        elif e == 0:
            table[b] = sign * (m / 8.0) * 2.0 ** -6
        else:
            table[b] = sign * (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return table


E4M3 = _e4m3_table()


@dataclass(frozen=True)
class InklingConfig:
    hidden: int
    num_layers: int
    heads: int
    kv_heads: int
    head_dim: int
    d_rel: int
    rel_extent: int
    window: int
    qk_clip: float
    rel_clip: float
    log_floor: float
    log_alpha: float
    eps: float
    conv_k: int
    experts: int
    top_k: int
    inter: int
    route_scale: float
    gate_softcap: float
    up_softcap: float
    final_softcap: float
    vocab: int
    unpadded_vocab: int
    block_every: int
    loop_start: int
    loop_end: int
    loop_passes: int
    gate_rank: int
    is_full: tuple[bool, ...]  # per layer: full attention (True) or sliding window (False)
    max_context: int


def build_config(text: dict, max_context: int) -> InklingConfig:
    local = set(text.get("local_layer_ids") or [])
    n = text["num_hidden_layers"]
    loop = text.get("loop_config") or {}
    return InklingConfig(
        hidden=text["hidden_size"],
        num_layers=n,
        heads=text["num_attention_heads"],
        kv_heads=text["num_key_value_heads"],
        head_dim=text["head_dim"],
        d_rel=text["d_rel"],
        rel_extent=text["rel_extent"],
        window=text["sliding_window_size"],
        qk_clip=float(text["qk_l2_clip_threshold"]),
        rel_clip=float(text["rel_l2_clip_threshold"]),
        log_floor=float(text["log_scaling_n_floor"]),
        log_alpha=float(text["log_scaling_alpha"]),
        eps=float(text["rms_norm_eps"]),
        conv_k=text["sconv_kernel_size"],
        experts=text["n_routed_experts"],
        top_k=text["num_experts_per_tok"],
        inter=text["intermediate_size"],
        route_scale=float(text["route_scale"]),
        gate_softcap=float(text["mlp_gate_softcap"]),
        up_softcap=float(text["mlp_up_softcap"]),
        final_softcap=float(text["final_logit_softcapping"]),
        vocab=text["vocab_size"],
        unpadded_vocab=text["unpadded_vocab_size"],
        block_every=text["n_layers_per_attn_res_block"],
        loop_start=loop.get("core_start", 6),
        loop_end=loop.get("core_end", 18),
        loop_passes=loop.get("num_passes", 3),
        gate_rank=loop.get("gate_rank", 64),
        is_full=tuple(i not in local for i in range(n)),
        max_context=max_context,
    )


# ----- checkpoint reading -----------------------------------------------------------------------

class SafetensorsFiles:
    """Reads tensors straight from safetensors files as numpy arrays (BF16 and FP8 are not numpy dtypes)."""

    def __init__(self, model_dir: Path):
        index = model_dir / "model.safetensors.index.json"
        if index.exists():
            weight_map = json.loads(index.read_text())["weight_map"]
        else:
            weight_map = None
        self._files: dict[str, tuple[dict, int, np.ndarray]] = {}
        self._where: dict[str, str] = {}
        # Without an index, the text shards are the model*.safetensors files; mtp.safetensors is not loaded.
        names = sorted(set(weight_map.values())) if weight_map else sorted(
            p.name for p in model_dir.glob("model*.safetensors"))
        for name in names:
            path = model_dir / name
            with open(path, "rb") as f:
                (header_len,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(header_len))
            header.pop("__metadata__", None)
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            self._files[name] = (header, 8 + header_len, mm)
            for key in header:
                self._where[key] = name
        if weight_map:
            self._where = {k: weight_map[k] for k in self._where if k in weight_map}

    def has(self, key: str) -> bool:
        return key in self._where

    def keys(self) -> list[str]:
        return list(self._where)

    def get(self, key: str) -> np.ndarray:
        header, base, mm = self._files[self._where[key]]
        info = header[key]
        start, end = info["data_offsets"]
        raw = np.array(mm[base + start: base + end])
        shape = tuple(info["shape"])
        dtype = info["dtype"]
        if dtype == "BF16":
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dtype == "F32":
            return raw.view(np.float32).reshape(shape)
        if dtype in ("U8", "F8_E4M3"):
            return raw.reshape(shape)
        raise ValueError(f"{key}: unsupported dtype {dtype}")


def dequant_nvfp4(codes: np.ndarray, scales: np.ndarray, amax: np.ndarray, denom: np.ndarray) -> np.ndarray:
    """NVFP4 experts (E, R, C/2 bytes) -> float16 (E, R, C). Even elements sit in the low nibble. One FP8
    scale per 16 values, and a per-expert factor amax / denom."""
    experts, rows, half = codes.shape
    cols = half * 2
    out = np.empty((experts, rows, cols), dtype=np.float16)
    factor = amax.astype(np.float32) / np.float32(denom.reshape(-1)[0])
    for s in range(0, experts, 16):
        e = slice(s, min(s + 16, experts))
        c = codes[e]
        k = c.shape[0]
        vals = np.stack([E2M1[c & 0xF], E2M1[c >> 4]], axis=-1).reshape(k, rows, cols // 16, 16)
        block = E4M3[scales[e]][..., None]
        vals = vals * block * factor[e][:, None, None, None]
        out[e] = vals.reshape(k, rows, cols).astype(np.float16)
    return out


def dequant_mxfp8(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """MXFP8 experts (E, R, C) float8 bytes -> float16 (E, R, C). One power-of-two scale 2**(s - 127) per 32 values.
    Layers 20 to 23 of the checkpoint use this format."""
    experts, rows, cols = codes.shape
    out = np.empty((experts, rows, cols), dtype=np.float16)
    for s in range(0, experts, 16):
        e = slice(s, min(s + 16, experts))
        k = codes[e].shape[0]
        vals = E4M3[codes[e]].reshape(k, rows, cols // 32, 32)
        vals = vals * np.exp2(scales[e].astype(np.float32) - 127.0)[..., None]
        out[e] = vals.reshape(k, rows, cols).astype(np.float16)
    return out


def dequant_experts(raw: "SafetensorsFiles", moe: str, name: str) -> np.ndarray:
    """One expert projection ("w13" or "w2") in float16: NVFP4 when the checkpoint has an amax tensor, else MXFP8."""
    w = raw.get(f"{moe}experts.{name}_weight")
    scale = raw.get(f"{moe}experts.{name}_weight_scale")
    if raw.has(f"{moe}experts.{name}_weight_amax"):
        return dequant_nvfp4(w, scale, raw.get(f"{moe}experts.{name}_weight_amax"),
                             raw.get(f"{moe}experts.{name}_weight_outer_scale_denominator"))
    return dequant_mxfp8(w, scale)


# ----- ops ------------------------------------------------------------------------------------

def _rms(x: Tensor, eps: float, weight: Tensor | None = None) -> Tensor:
    y = x * (x * x).mean(-1, keepdim=True).add(eps).rsqrt()
    return y * weight if weight is not None else y


def _l2clip(x: Tensor, threshold: float) -> Tensor:
    norm = (x * x).sum(-1, keepdim=True).sqrt()
    return x * ((threshold / (norm + EPS)).minimum(1.0))


def _lin(x: Tensor, w: Tensor) -> Tensor:
    """x (T, in) float32 times w (out, in) stored in float16; float32 out."""
    return (x.cast(dtypes.float16) @ w.T).cast(dtypes.float32)


def _logscale(x: Tensor, pos: Tensor, c: InklingConfig) -> Tensor:
    scale = 1.0 + c.log_alpha * ((pos + 1.0) / c.log_floor).maximum(1.0).log()
    return x * scale.reshape(-1, *([1] * (x.ndim - 1)))


def _block_res(blocks: Tensor | None, partial: Tensor, queries: Tensor, c: InklingConfig) -> Tensor:
    """Learned-query attention over the block states and the partial state. queries (Q, H) -> (T, Q, H)."""
    stacked = partial.unsqueeze(1) if blocks is None else blocks.cat(partial.unsqueeze(1), dim=1)
    stacked = _rms(stacked, EPS)
    scores = (queries @ stacked.transpose(1, 2)) * (c.hidden ** -0.5)     # (T, Q, N)
    return scores.softmax(-1) @ stacked                                  # (T, Q, H)


def _message_gate(h: Tensor, m: Tensor, g: dict) -> Tensor:
    gate_in = _rms(h, EPS).cat(_rms(m, EPS), dim=-1)
    gate = gate_in @ g["down"].T
    forget = (gate @ g["forget"].T).tanh()
    message = (gate @ g["gain"].T).tanh()
    return (1.0 - forget) * h + message * m


def _static_conv(x: Tensor, w: Tensor, state: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Causal depthwise conv with taps w (C, K), residual add and /sqrt(K+1). state holds the last K-1 inputs."""
    T = x.shape[0]
    ctx = state.cat(x, dim=0)
    out = ctx[0:T] * w[:, 0]
    for j in range(1, k):
        out = out + ctx[j:j + T] * w[:, j]
    return (out + x) / math.sqrt(k + 1), ctx[T:T + k - 1]


def _dynamic_conv(x: Tensor, dyn_in: Tensor, static_w: Tensor, proj: Tensor, state: Tensor, c: InklingConfig
                  ) -> tuple[Tensor, Tensor]:
    """Keys/values of full layers. static_w (K, C) plus per-token taps projected from dyn_in, shared within each
    head; /sqrt(2K+1)."""
    T = x.shape[0]
    k = c.conv_k
    dyn = _lin(dyn_in, proj).reshape(T, c.kv_heads, k)              # (T, kv_heads, K)
    dyn = dyn.unsqueeze(2).expand(T, c.kv_heads, c.head_dim, k).reshape(T, c.kv_heads * c.head_dim, k)
    ctx = state.cat(x, dim=0)
    out = None
    for lag in range(k):
        taps = static_w[lag].reshape(1, -1) + dyn[:, :, lag]
        term = taps * ctx[k - 1 - lag:k - 1 - lag + T]
        out = term if out is None else out + term
    return (out + x) / math.sqrt(2 * k + 1), ctx[T:T + k - 1]


# ----- model ----------------------------------------------------------------------------------

class _Layer:
    pass


STATE_NAMES = ("ks", "vs", "as", "ms")


class Inkling2Model:
    """One compiled graph per token (TinyJit), prompt tokens included, as in llm_qwen35. The KV caches are
    fixed-size buffers written at the token's slot (a bound variable), and the convolution states go in as inputs
    and come out as outputs, which the caller writes back."""

    def __init__(self, c: InklingConfig, layers: list[_Layer], w: dict):
        self.c = c
        self.layers = layers
        self.emb = w["emb"]
        self.embed_norm = w["embed_norm"]
        self.norm = w["norm"]
        self.lm_head = w["lm_head"]
        self.final_query = w["final_query"]
        self.loop_queries = w["loop_queries"]          # (loop_layers, 4, H): query, key, value, mlp
        self.max_context = c.max_context
        self._pos = UOp.variable("start_pos", 0, c.max_context - 1)
        # one attention pass per (layer, pass): sliding and full layers keep separate caches and states
        self.keys: list[tuple[int, int]] = []
        for i in range(c.num_layers):
            passes = c.loop_passes if c.loop_start <= i < c.loop_end else 1
            self.keys += [(i, p) for p in range(passes)]
        kvd = c.kv_heads * c.head_dim
        widths = {"ks": kvd, "vs": kvd, "as": c.hidden, "ms": c.hidden}
        self.kv = {k: Tensor.zeros(2, c.kv_heads, c.max_context, c.head_dim).realize() for k in self.keys}
        self.conv = {k: {n: Tensor.zeros(c.conv_k - 1, widths[n]).realize() for n in STATE_NAMES} for k in self.keys}
        self.cached: list[int] = []
        self._jit = TinyJit(self._step)

    # ----- state plumbing

    def _flat_states(self) -> list[Tensor]:
        return [self.conv[k][n] for k in self.keys for n in STATE_NAMES]

    def _reset(self) -> None:
        for k in self.keys:
            self.kv[k].assign(Tensor.zeros_like(self.kv[k])).realize()
            for n in STATE_NAMES:
                self.conv[k][n].assign(Tensor.zeros_like(self.conv[k][n])).realize()
        self.cached = []

    # ----- one token

    def _attention(self, L: _Layer, kvbuf: Tensor, st: dict, xq: Tensor, xk: Tensor, xv: Tensor, pos: Tensor,
                   sp, full: bool) -> Tensor:
        c, A = self.c, L.attn
        H, KV, D = c.heads, c.kv_heads, c.head_dim
        G = H // KV
        q = _lin(xq, A["wq"]).reshape(1, H, D) * A["q_scale"]
        q = _l2clip(q, c.qk_clip)
        if full:
            q = _logscale(q, pos, c)
        k_lin = _lin(xk, A["wk"])
        v_lin = _lin(xv, A["wv"])
        if full:
            k, st["ks"] = _dynamic_conv(k_lin, xk, A["k_sconv"], A["k_wproj"], st["ks"], c)
            v, st["vs"] = _dynamic_conv(v_lin, xv, A["v_sconv"], A["v_wproj"], st["vs"], c)
        else:
            k, st["ks"] = _static_conv(k_lin, A["k_sconv"], st["ks"], c.conv_k)
            v, st["vs"] = _static_conv(v_lin, A["v_sconv"], st["vs"], c.conv_k)
        k = _l2clip(k.reshape(1, KV, D), c.qk_clip)
        v = _rms(v.reshape(1, KV, D), c.eps)
        # write this token's key and value into its slot, then read the whole buffer
        slot = kvbuf[:, :, sp:sp + 1, :]
        store = slot.uop.store(Tensor.stack(k.reshape(KV, 1, D), v.reshape(KV, 1, D)).uop)
        kv = Tensor(kvbuf.uop.after(store))
        K, V = kv[0], kv[1]                                           # (KV, N, D)
        N = c.max_context
        # relative-position bias
        rel = _lin(xq, A["wr"]).reshape(1, H, c.d_rel) * A["rel_scale"]
        rel = _l2clip(rel, c.rel_clip)
        if full:
            rel = _logscale(rel, pos, c)
        rel_logits = rel @ A["rel_proj"]                              # (1, H, rel_extent)
        kv_pos = Tensor.arange(N).cast(dtypes.float32).reshape(1, N)
        dist = pos.reshape(1, 1) - kv_pos                             # (1, N): query position - key position
        idx = dist.maximum(0).minimum(c.rel_extent - 1).cast(dtypes.int32)
        bias = rel_logits.gather(-1, idx.reshape(1, 1, N).expand(1, H, N))
        in_range = (dist >= 0) & (dist < c.rel_extent)
        bias = in_range.reshape(1, 1, N).expand(1, H, N).where(bias, 0.0)
        # attention over the cache; sinks join the softmax and are then dropped
        scores = Tensor.einsum("krd,knd->krn", q.reshape(KV, G, D), K) * D ** -0.5
        scores = scores + bias.reshape(KV, G, N)
        masked = dist < 0
        if not full:
            masked = masked | (dist >= c.window)
        scores = masked.reshape(1, 1, N).expand(KV, G, N).where(NEG, scores)
        sink = _lin(xq, A["sink"]).reshape(KV, G, 1)
        probs = scores.cat(sink, dim=-1).softmax(-1)[..., :N]
        out = Tensor.einsum("krn,knd->krd", probs, V).reshape(1, H * D)
        out = out * _lin(xq, A["gate"]).sigmoid()
        return _lin(out, A["wo"])

    def _moe(self, L: _Layer, x: Tensor) -> Tensor:
        """One token: pick the top experts on the device and gather only their weights."""
        c, M = self.c, L.moe
        scores = (x @ M["router"].T).sigmoid().reshape(c.experts)     # float32
        _, idx = (scores + M["bias"]).topk(c.top_k)
        w = scores[idx]
        w = w / (w.sum() + 1e-20) * c.route_scale                     # (top_k,)
        xh = x.reshape(c.hidden).cast(dtypes.float16)
        gate, up, down = M["gate"][idx], M["up"][idx], M["down"][idx]  # (k, I, H), (k, I, H), (k, H, I)
        g = Tensor.einsum("kih,h->ki", gate, xh).cast(dtypes.float32)
        u = Tensor.einsum("kih,h->ki", up, xh).cast(dtypes.float32)
        act = (g / c.gate_softcap).tanh() * c.gate_softcap * g.sigmoid() * ((u / c.up_softcap).tanh() * c.up_softcap)
        y = Tensor.einsum("khi,ki->kh", down, act.cast(dtypes.float16)).cast(dtypes.float32)
        return (y * w.reshape(-1, 1)).sum(0).reshape(1, c.hidden)

    def _layer(self, i: int, x: Tensor, blocks: Tensor | None, msgs: Tensor | None, pss: int, pos: Tensor, sp,
               states: dict) -> tuple[Tensor, bool]:
        c, L = self.c, self.layers[i]
        key = (i, pss)
        st = dict(states[key])
        full = L.full
        if L.attn_query is None:
            qh = kh = vh = x
        elif full:
            q3 = _block_res(blocks, x, L.attn_query, c)
            qh, kh, vh = q3[:, 0], q3[:, 1], q3[:, 2]
        else:
            qh = kh = vh = _block_res(blocks, x, L.attn_query, c)[:, 0]
        if full:
            if msgs is not None:
                qh = _message_gate(qh, msgs[:, 0], L.msg["attn"])
                kh = _message_gate(kh, msgs[:, 1], L.msg["k"])
                vh = _message_gate(vh, msgs[:, 2], L.msg["v"])
            xq, xk, xv = _rms(qh, c.eps, L.q_norm), _rms(kh, c.eps, L.k_norm), _rms(vh, c.eps, L.v_norm)
        else:
            if msgs is not None:
                xq = _rms(_message_gate(qh, msgs[:, 0], L.msg["attn"]), c.eps, L.in_norm)
                xk = _rms(_message_gate(kh, msgs[:, 1], L.msg["k"]), c.eps, L.in_norm)
                xv = _rms(_message_gate(vh, msgs[:, 2], L.msg["v"]), c.eps, L.in_norm)
            else:
                xq = xk = xv = _rms(qh, c.eps, L.in_norm)
        a = self._attention(L, self.kv[key], st, xq, xk, xv, pos, sp, full)
        a, st["as"] = _static_conv(a, L.post_attn_conv, st["as"], c.conv_k)
        if L.boundary:
            residual = a
            local = x.unsqueeze(1) if blocks is None else blocks.cat(x.unsqueeze(1), dim=1)
            partial = a
        else:
            partial = x + a
            residual = partial
            local = blocks
        m_in = _block_res(local, partial, L.mlp_query, c)[:, 0]
        if msgs is not None:
            m_in = _message_gate(m_in, msgs[:, 3], L.msg["mlp"])
        m = self._moe(L, _rms(m_in, c.eps, L.post_norm))
        m, st["ms"] = _static_conv(m, L.post_mlp_conv, st["ms"], c.conv_k)
        states[key] = st
        return residual + m, L.boundary

    def _forward_one(self, tok: Tensor, pos: Tensor, sp, states: dict) -> Tensor:
        c = self.c
        x = _rms(self.emb[tok].cast(dtypes.float32), c.eps, self.embed_norm)     # (1, H)
        blocks: Tensor | None = None

        def run(i: int, x: Tensor, blocks: Tensor | None, msgs: Tensor | None, pss: int):
            out, boundary = self._layer(i, x, blocks, msgs, pss, pos, sp, states)
            if boundary:
                blocks = x.unsqueeze(1) if blocks is None else blocks.cat(x.unsqueeze(1), dim=1)
            return out, blocks

        for i in range(c.loop_start):
            x, blocks = run(i, x, blocks, None, 0)
        pre_x, pre_blocks = x, blocks
        num_pre = 0 if pre_blocks is None else pre_blocks.shape[1]
        for i in range(c.loop_start, c.loop_end):
            x, blocks = run(i, x, blocks, None, 0)
        for p in range(1, c.loop_passes):
            prev_blocks = blocks[:, num_pre + 1:]
            prev_x = x
            x, blocks = pre_x, pre_blocks
            for j, i in enumerate(range(c.loop_start, c.loop_end)):
                msgs = _block_res(prev_blocks, prev_x, self.loop_queries[j], c)
                x, blocks = run(i, x, blocks, msgs, p)
        for i in range(c.loop_end, c.num_layers):
            x, blocks = run(i, x, blocks, None, 0)
        h = _block_res(blocks, x, self.final_query.reshape(1, -1), c)[:, 0]
        h = _rms(h, c.eps, self.norm)
        logits = _lin(h, self.lm_head)
        return ((logits / c.final_softcap).tanh() * c.final_softcap).reshape(-1)

    def _step(self, tok: Tensor, pos: Tensor, sp, *flat: Tensor):
        states = {}
        it = iter(flat)
        for k in self.keys:
            states[k] = {n: next(it) for n in STATE_NAMES}
        logits = self._forward_one(tok, pos, sp, states)
        new_flat = [states[k][n] for k in self.keys for n in STATE_NAMES]
        return (logits, *new_flat)

    def _advance(self, token: int, pos: int) -> np.ndarray:
        if pos >= self.max_context:
            raise ValueError("context is full")
        out = self._jit(Tensor([token], dtype=dtypes.int32), Tensor([float(pos)]), self._pos.bind(pos),
                        *self._flat_states())
        logits = out[0].realize().numpy()
        new_flat = [t.realize() for t in out[1:]]
        for k, n, t in zip((k for k in self.keys for _ in STATE_NAMES), STATE_NAMES * len(self.keys), new_flat):
            self.conv[k][n].assign(t).realize()
        return logits

    def generate(self, tokens: list[int], temperature: float = 0.0):
        """Yield one token id at a time, reusing the caches for a prefix shared with the previous call."""
        tokens = list(tokens)
        rng = np.random.default_rng()
        if not (self.cached and tokens[:len(self.cached)] == self.cached) or len(self.cached) >= len(tokens):
            self._reset()
        logits = None
        for p in range(len(self.cached), len(tokens)):
            logits = self._advance(tokens[p], p)
            self.cached.append(tokens[p])
        while len(tokens) < self.max_context:
            if temperature <= 0:
                nxt = int(np.argmax(logits))
            else:
                z = logits / temperature
                z = np.exp(z - z.max())
                nxt = int(rng.choice(z.size, p=z / z.sum()))
            yield nxt
            tokens.append(nxt)
            if len(tokens) >= self.max_context:
                break
            logits = self._advance(nxt, len(tokens) - 1)
            self.cached.append(nxt)

    def close(self) -> None:
        self.kv = {}
        self.conv = {}



def _linear_weight(raw: SafetensorsFiles, key: str) -> Tensor:
    return Tensor(raw.get(key).astype(np.float16)).realize()


def _f32(raw: SafetensorsFiles, key: str) -> Tensor:
    return Tensor(raw.get(key).astype(np.float32)).realize()


def load_inkling2(model_dir: Path, max_context: int) -> Inkling2Model:
    """Read the checkpoint into an Inkling2Model. Vision and MTP tensors are skipped."""
    cfg = json.loads((model_dir / "config.json").read_text())
    c = build_config(cfg["text_config"], max_context)
    raw = SafetensorsFiles(model_dir)
    P = "model.llm."
    H = c.hidden

    layers: list[_Layer] = []
    for i in range(c.num_layers):
        L = _Layer()
        p = f"{P}layers.{i}."
        L.full = c.is_full[i]
        L.boundary = i % c.block_every == 0
        L.loop = c.loop_start <= i < c.loop_end
        L.in_norm = None
        L.q_norm = L.k_norm = L.v_norm = None
        if L.full:
            L.q_norm = _f32(raw, p + "q_input_norm.weight")
            L.k_norm = _f32(raw, p + "k_input_norm.weight")
            L.v_norm = _f32(raw, p + "v_input_norm.weight")
        else:
            L.in_norm = _f32(raw, p + "attn_norm.weight")
        L.post_norm = _f32(raw, p + "mlp_norm.weight")
        L.post_attn_conv = _f32(raw, p + "attn_sconv.weight").reshape(H, c.conv_k)
        L.post_mlp_conv = _f32(raw, p + "mlp_sconv.weight").reshape(H, c.conv_k)
        L.attn_query = _f32(raw, f"{P}attn_res.attn_queries.{i - 1}") if i > 0 else None
        L.mlp_query = _f32(raw, f"{P}attn_res.mlp_queries.{i}").reshape(1, H)
        if L.attn_query is not None:
            L.attn_query = L.attn_query.reshape(-1, H)

        a = p + "attn."
        A = {
            "wq": _linear_weight(raw, a + "wq_du.weight"),
            "wk": _linear_weight(raw, a + "wk_dv.weight"),
            "wv": _linear_weight(raw, a + "wv_dv.weight"),
            "wo": _linear_weight(raw, a + "wo_ud.weight"),
            "gate": _linear_weight(raw, a + "gate_attn.weight"),
            "sink": _linear_weight(raw, a + "attn_sink_proj.weight"),
            "wr": _linear_weight(raw, a + "wr_du.weight"),
            "rel_proj": _f32(raw, a + "rel_logits_proj.proj"),
            "q_scale": _f32(raw, a + "q_l2_clip.scale"),
            "rel_scale": _f32(raw, a + "rel_l2_clip.scale"),
        }
        if L.full:
            A["k_sconv"] = _f32(raw, a + "k_sconv.static_w")
            A["k_wproj"] = _linear_weight(raw, a + "k_sconv.weight_proj")
            A["v_sconv"] = _f32(raw, a + "v_sconv.static_w")
            A["v_wproj"] = _linear_weight(raw, a + "v_sconv.weight_proj")
        else:
            A["k_sconv"] = _f32(raw, a + "k_sconv.weight").reshape(-1, c.conv_k)
            A["v_sconv"] = _f32(raw, a + "v_sconv.weight").reshape(-1, c.conv_k)
        L.attn = A

        if L.loop:
            ctl = {"attn": "attn", "k": "k", "v": "v", "mlp": "mlp"}
            L.msg = {name: {"down": _f32(raw, f"{p}controllers.{src}.down_weight"),
                            "forget": _f32(raw, f"{p}controllers.{src}.forget_weight"),
                            "gain": _f32(raw, f"{p}controllers.{src}.gain_weight")}
                     for name, src in ctl.items()}
        else:
            L.msg = None

        # MoE: NVFP4 experts dequantized, gate/up rows interleaved in the checkpoint
        moe = p + "mlp."
        w13 = dequant_experts(raw, moe, "w13")
        w2 = dequant_experts(raw, moe, "w2")
        gate = Tensor(np.ascontiguousarray(w13[:, 0::2, :])).realize()
        up = Tensor(np.ascontiguousarray(w13[:, 1::2, :])).realize()
        down = Tensor(w2).realize()
        del w13, w2
        L.moe = {
            "router": _f32(raw, moe + "gate.weight"),
            "bias": _f32(raw, moe + "gate.bias"),
            "gate": gate, "up": up, "down": down,
        }
        layers.append(L)

    # loop message queries: checkpoint stores (query, mlp) and (key, value) pairs per loop layer
    queries = raw.get(f"{P}middle_cycle_cross_pass_queries").reshape(-1, 2, H)
    kv = raw.get(f"{P}middle_cycle_cross_pass_kv_queries").reshape(-1, 2, H)
    loop_queries = np.concatenate([queries[:, :1], kv, queries[:, 1:]], axis=1)
    # the decoder uses (1, H) queries per layer for the final block residual
    w = {
        "emb": Tensor(raw.get(f"{P}embed.weight").astype(np.float16)).realize(),
        "embed_norm": _f32(raw, f"{P}embed_norm.weight"),
        "norm": _f32(raw, f"{P}norm.weight"),
        "lm_head": Tensor(raw.get(f"{P}unembed.weight")[: c.unpadded_vocab].astype(np.float16)).realize(),
        "final_query": _f32(raw, f"{P}attn_res.output_query"),
        "loop_queries": Tensor(loop_queries.astype(np.float32)).realize(),
    }
    model = Inkling2Model(c, layers, w)
    return model
