"""Qwen3.5 text decoder (Qwen3_5ForConditionalGeneration) for tinygrad. Text chat only.

Qwen3.5 is a hybrid. Three layers in four are Gated DeltaNet (linear attention with a fixed-size
recurrent state), and every fourth layer is softmax attention with an output gate. The vision tower
and the multi-token-prediction head are not loaded.

The math follows transformers' modeling_qwen3_5.py:
- RMSNorm is zero-centred: (1 + w) * x / rms(x). The gated RMSNorm in linear attention is plain (w).
- The q/k/v input is a causal depthwise conv over the last `conv_kernel` tokens, then SiLU.
- The delta rule runs one token at a time: decay the state by exp(g), read it with k, write back
  beta * (v - read) * k, then read it with q.
- Text-only positions are the same on all three MRoPE axes, so MRoPE reduces to partial RoPE over the
  first head_dim * 0.25 dimensions.

Every call handles one token, prompt tokens included. That keeps one compiled graph (TinyJit). The
graph is pure: the recurrent and conv states go in as inputs and come out as outputs, and the caller
writes them back after each step. Prefill is therefore slower than the dense models'.
"""
from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path

from tinygrad import Device, Tensor, TinyJit, UOp, dtypes, nn
from llm_model import apply_rope
import numpy as np

ARCHITECTURE = "Qwen3_5ForConditionalGeneration"
TEXT_PREFIX = "model.language_model."
FULL_ATTENTION = "full_attention"
LINEAR_ATTENTION = "linear_attention"


@dataclass(frozen=True)
class Qwen35Config:
    num_layers: int
    dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    rope_dim: int
    rope_theta: float
    norm_eps: float
    vocab_size: int
    layer_types: tuple[str, ...]
    k_heads: int       # linear attention: query/key heads
    v_heads: int       # linear attention: value heads (a multiple of k_heads)
    k_dim: int
    v_dim: int
    conv_kernel: int
    max_context: int

    @property
    def conv_dim(self) -> int:
        return 2 * self.k_heads * self.k_dim + self.v_heads * self.v_dim


def config_from_hf(cfg: dict, max_context: int) -> Qwen35Config:
    tc = cfg["text_config"]
    if not tc.get("attn_output_gate", True):
        raise ValueError("Qwen3.5 checkpoints without an attention output gate are not supported")
    if not cfg.get("tie_word_embeddings", tc.get("tie_word_embeddings", False)):
        raise ValueError("Qwen3.5 checkpoints with a separate LM head are not supported")
    rope = tc.get("rope_parameters") or {}
    head_dim = tc["head_dim"]
    return Qwen35Config(
        num_layers=tc["num_hidden_layers"],
        dim=tc["hidden_size"],
        hidden_dim=tc["intermediate_size"],
        n_heads=tc["num_attention_heads"],
        n_kv_heads=tc["num_key_value_heads"],
        head_dim=head_dim,
        rope_dim=int(head_dim * rope.get("partial_rotary_factor", 1.0)),
        rope_theta=float(rope.get("rope_theta", 10000.0)),
        norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
        vocab_size=tc["vocab_size"],
        layer_types=tuple(tc["layer_types"]),
        k_heads=tc["linear_num_key_heads"],
        v_heads=tc["linear_num_value_heads"],
        k_dim=tc["linear_key_head_dim"],
        v_dim=tc["linear_value_head_dim"],
        conv_kernel=tc["linear_conv_kernel_dim"],
        max_context=max_context,
    )


def rope_inv_freq(rope_dim: int, theta: float) -> np.ndarray:
    return (1.0 / (theta ** (np.arange(0, rope_dim, 2, dtype=np.float32) / rope_dim))).astype(np.float32)


@dataclass(frozen=True)
class Step:
    """One position of the sequence. `key` identifies it in the caches: the token id for text, or a tuple
    naming the image and the row for an image position, so equal keys mean equal cache contents."""
    key: object
    token: int                 # embedding row, used when vec is None
    vec: Tensor | None         # (1, 1, dim) float32 vision feature for an image position
    freq: Tensor               # (1, 1, 1, rope_dim): cos halves then sin halves, for this position


# ----- math helpers (activations are float32; weights are stored in the compute dtype) -----

def _linear(x: Tensor, w: Tensor) -> Tensor:
    return x.linear(w.T)  # checkpoint layout is [out, in]; tinygrad's linear takes [in, out]


def _rms(x: Tensor, w: Tensor, eps: float) -> Tensor:
    x = x.float()
    return x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt() * (1.0 + w.float())


def _rms_gated(x: Tensor, gate: Tensor, w: Tensor, eps: float) -> Tensor:
    x = x.float()
    return x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt() * w.float() * gate.float().silu()


def _l2norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * (x.pow(2).sum(-1, keepdim=True) + eps).rsqrt()


def _sample(logits: Tensor, temperature: Tensor) -> Tensor:
    # Gumbel-max: argmax(logits/T - log(-log(U))) samples softmax(logits/T); T=0 is greedy.
    return (logits / temperature.maximum(1e-12) - (Tensor.rand_like(logits).maximum(1e-12).log().neg()).log()).argmax(-1, keepdim=True)


# ----- layers -----

class FullAttention:
    """Softmax attention with per-head q/k norms, partial RoPE, GQA, and a sigmoid output gate."""

    def __init__(self, cfg: Qwen35Config, w: dict[str, Tensor], dtype):
        self.cfg, self.dtype = cfg, dtype
        self.q_proj, self.k_proj = w["self_attn.q_proj.weight"], w["self_attn.k_proj.weight"]
        self.v_proj, self.o_proj = w["self_attn.v_proj.weight"], w["self_attn.o_proj.weight"]
        self.q_norm, self.k_norm = w["self_attn.q_norm.weight"], w["self_attn.k_norm.weight"]
        # Keys and values for every position: [k/v, batch, kv head, position, head dim].
        self.cache_kv = Tensor.zeros(2, 1, cfg.n_kv_heads, cfg.max_context, cfg.head_dim, dtype=dtype).realize()

    def __call__(self, x: Tensor, start_pos, cos_sin: Tensor, mask: Tensor | None = None) -> Tensor:
        c = self.cfg
        B, T, _ = x.shape
        # q_proj packs [query | gate] for each head, so the view is per head, then split.
        qg = _linear(x, self.q_proj).reshape(B, T, c.n_heads, 2 * c.head_dim)
        q, gate = qg[..., :c.head_dim], qg[..., c.head_dim:].reshape(B, T, -1)
        q = _rms(q, self.q_norm, c.norm_eps)
        k = _rms(_linear(x, self.k_proj).reshape(B, T, c.n_kv_heads, c.head_dim), self.k_norm, c.norm_eps)
        v = _linear(x, self.v_proj).reshape(B, T, c.n_kv_heads, c.head_dim)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        rd = c.rope_dim
        q = apply_rope(q[..., :rd], cos_sin).cat(q[..., rd:], dim=-1)
        k = apply_rope(k[..., :rd], cos_sin).cat(k[..., rd:], dim=-1)

        store = self.cache_kv[:, :, :, start_pos:start_pos + T, :].uop.store(Tensor.stack(k, v).cast(self.dtype).uop)
        kv = Tensor(self.cache_kv.uop.after(store))
        if mask is None:
            # One token: every position up to this slot is visible, so no mask is needed.
            keys, values = kv[0, :, :, 0:start_pos + T, :], kv[1, :, :, 0:start_pos + T, :]
            attn = q.cast(self.dtype).scaled_dot_product_attention(keys, values, enable_gqa=True)
        else:
            # A chunk of T positions: each query sees the cache up to its own slot (causal mask over the whole cache).
            attn = q.cast(self.dtype).scaled_dot_product_attention(kv[0], kv[1], attn_mask=mask.cast(self.dtype),
                                                                   enable_gqa=True)
        out = attn.float().transpose(1, 2).reshape(B, T, -1) * gate.sigmoid()
        return _linear(out, self.o_proj)


class GatedDeltaNet:
    """Linear attention: causal conv over q/k/v, then the gated delta rule with a [k, v] state per head.

    Pure: the conv state and recurrent state come in as arguments and the new ones go out.
    """

    def __init__(self, cfg: Qwen35Config, w: dict[str, Tensor], dtype):
        self.cfg, self.dtype = cfg, dtype
        self.in_proj_qkv = w["linear_attn.in_proj_qkv.weight"]
        self.in_proj_z = w["linear_attn.in_proj_z.weight"]
        self.in_proj_b = w["linear_attn.in_proj_b.weight"]
        self.in_proj_a = w["linear_attn.in_proj_a.weight"]
        self.conv_w = w["linear_attn.conv1d.weight"]     # float32, [conv_dim, conv_kernel]
        self.dt_bias = w["linear_attn.dt_bias"]          # float32, [v_heads]
        self.A = w["linear_attn.A"]                      # float32, exp(A_log), [v_heads]
        self.norm_w = w["linear_attn.norm.weight"]       # float32, [v_dim]
        self.out_proj = w["linear_attn.out_proj.weight"]

    def __call__(self, x: Tensor, conv_state: Tensor, state: Tensor):
        """x [B, T, dim]; conv_state [B, conv_kernel-1, conv_dim]; state [B, v_heads, k_dim, v_dim].
        Returns (output [B, T, dim], new conv_state, new state). T is 1 for decoding, or a chunk of prompt tokens."""
        c = self.cfg
        B, T = x.shape[0], x.shape[1]
        K = c.conv_kernel
        qkv = _linear(x, self.in_proj_qkv).float()                         # [B, T, conv_dim]
        z = _linear(x, self.in_proj_z).reshape(B, T, c.v_heads, c.v_dim)
        beta = _linear(x, self.in_proj_b).float().sigmoid()                # [B, T, v_heads]
        a = _linear(x, self.in_proj_a).float()
        g = -self.A * (a + self.dt_bias).softplus()                        # log decay, <= 0, [B, T, v_heads]

        # Causal depthwise conv over [conv state | these tokens]; the last K-1 rows carry over.
        window = conv_state.cat(qkv, dim=1)                                # [B, K-1+T, conv_dim]
        new_conv = window[:, T:T + K - 1]
        mixed = functools.reduce(lambda p, q: p + q,
                                 (window[:, i:i + T] * self.conv_w[:, i] for i in range(K))).silu()   # [B, T, conv_dim]

        kd = c.k_heads * c.k_dim
        q = mixed[..., :kd].reshape(B, T, c.k_heads, c.k_dim)
        k = mixed[..., kd:2 * kd].reshape(B, T, c.k_heads, c.k_dim)
        v = mixed[..., 2 * kd:].reshape(B, T, c.v_heads, c.v_dim)
        # Each key head serves v_heads / k_heads consecutive value heads (repeat_interleave).
        rep = c.v_heads // c.k_heads
        q = q.unsqueeze(3).expand(B, T, c.k_heads, rep, c.k_dim).reshape(B, T, c.v_heads, c.k_dim)
        k = k.unsqueeze(3).expand(B, T, c.k_heads, rep, c.k_dim).reshape(B, T, c.v_heads, c.k_dim)
        q = _l2norm(q) * (c.k_dim ** -0.5)
        k = _l2norm(k)

        # Gated delta rule, one position at a time: decay, read with k, write the correction, read with q.
        S = state
        outs = []
        for t in range(T):
            S = S * g[:, t].exp()[:, :, None, None]
            kv_mem = (S * k[:, t].unsqueeze(-1)).sum(-2)                   # [B, v_heads, v_dim]
            delta = (v[:, t] - kv_mem) * beta[:, t].unsqueeze(-1)
            S = S + k[:, t].unsqueeze(-1) * delta.unsqueeze(-2)
            outs.append((S * q[:, t].unsqueeze(-1)).sum(-2))              # [B, v_heads, v_dim]
        out = Tensor.stack(*outs, dim=1) if T > 1 else outs[0].unsqueeze(1)

        out = _rms_gated(out, z, self.norm_w, c.norm_eps).reshape(B, T, -1)
        return _linear(out, self.out_proj), new_conv, S


class Block:
    def __init__(self, cfg: Qwen35Config, layer: int, w: dict[str, Tensor], dtype):
        self.kind = cfg.layer_types[layer]
        self.cfg = cfg
        self.input_norm = w["input_layernorm.weight"]
        self.post_norm = w["post_attention_layernorm.weight"]
        self.mixer = (FullAttention(cfg, w, dtype) if self.kind == FULL_ATTENTION
                      else GatedDeltaNet(cfg, w, dtype))
        self.gate_proj = w["mlp.gate_proj.weight"]
        self.up_proj = w["mlp.up_proj.weight"]
        self.down_proj = w["mlp.down_proj.weight"]

    def __call__(self, x: Tensor, start_pos, cos_sin: Tensor, conv_state=None, state=None, mask=None):
        """Returns (x, new conv_state, new state). The states are None for full-attention layers."""
        h = _rms(x, self.input_norm, self.cfg.norm_eps)
        new_conv = new_state = None
        if self.kind == FULL_ATTENTION:
            mix = self.mixer(h, start_pos, cos_sin, mask)
        else:
            mix, new_conv, new_state = self.mixer(h, conv_state, state)
        x = x + mix
        h = _rms(x, self.post_norm, self.cfg.norm_eps)
        x = x + _linear(_linear(h, self.gate_proj).silu() * _linear(h, self.up_proj), self.down_proj)
        return x, new_conv, new_state


MAX_CHUNK = 32  # prompt positions per JIT call


class Qwen35Model:
    """Takes `w` keyed without the `model.language_model.` prefix, e.g. `layers.0.mlp.up_proj.weight`.

    Weights should be in the compute dtype (float16 in serving). Norms, A and dt_bias are float32.
    """

    def __init__(self, cfg: Qwen35Config, w: dict[str, Tensor], dtype=dtypes.float16,
                 checkpoint_every: int = 32, max_checkpoints: int = 8):
        self.cfg = cfg
        self.dtype = dtype
        # Snapshots of the recurrent state, taken every `checkpoint_every` tokens. A new request restores the
        # newest snapshot that matches its prompt, so only the tokens after it are fed again. KV entries need
        # no snapshot: positions past the restore point are simply overwritten.
        self.checkpoint_every = checkpoint_every
        self.max_checkpoints = max_checkpoints
        self._checkpoints: list[tuple[list[int], list[Tensor]]] = []
        self.embed = w["embed_tokens.weight"]
        self.norm = w["norm.weight"]
        self.lm_head = self.embed  # tied embeddings
        # Rotary rows for every text position, as numpy: [cos halves | sin halves], as apply_rope expects.
        inv_freq = rope_inv_freq(cfg.rope_dim, cfg.rope_theta)
        angle = np.outer(np.arange(cfg.max_context, dtype=np.float32), inv_freq)
        self._freq_table = np.concatenate([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)
        self.blocks = [Block(cfg, i, {k[len(f"layers.{i}."):]: v for k, v in w.items() if k.startswith(f"layers.{i}.")}, dtype)
                       for i in range(cfg.num_layers)]
        # Recurrent state for every linear-attention layer, flat: [conv_0, state_0, conv_1, state_1, ...].
        self.states: list[Tensor] = []
        for kind in cfg.layer_types:
            if kind == LINEAR_ATTENTION:
                self.states.append(Tensor.zeros(1, cfg.conv_kernel - 1, cfg.conv_dim, dtype=dtypes.float32).realize())
                self.states.append(Tensor.zeros(1, cfg.v_heads, cfg.k_dim, cfg.v_dim, dtype=dtypes.float32).realize())
        self._cached_tokens: list[object] = []  # cache keys (see Step) whose keys, values and recurrent state are stored
        self.steps_run = 0  # model steps executed, for tests and benchmarks
        self._pos = UOp.variable("start_pos", 0, cfg.max_context - 1)
        self._jit = TinyJit(self._step)
        self._chunk_jits: dict[int, TinyJit] = {}  # one compiled graph per chunk length

    def _run_blocks(self, x: Tensor, freq: Tensor, start_pos, states: list[Tensor], mask: Tensor | None):
        new_states: list[Tensor] = []
        j = 0
        for block in self.blocks:
            if block.kind == LINEAR_ATTENTION:
                x, conv, state = block(x, start_pos, freq, states[j], states[j + 1], mask)
                new_states += [conv, state]
                j += 2
            else:
                x, _, _ = block(x, start_pos, freq, mask=mask)
        return x, new_states

    def forward(self, x: Tensor, freq: Tensor, start_pos, states: list[Tensor]) -> tuple[Tensor, list[Tensor]]:
        """Logits [1, vocab] for one position: `x` is its embedding (1, 1, dim), `freq` its rotary row.
        `start_pos` is the cache slot. Returns the new recurrent states (same layout)."""
        x, new_states = self._run_blocks(x, freq, start_pos, states, None)
        x = _rms(x, self.norm, self.cfg.norm_eps)
        return _linear(x, self.lm_head)[:, -1, :], new_states

    def _step(self, x: Tensor, freq: Tensor, start_pos, temperature: Tensor, *states: Tensor):
        logits, new_states = self.forward(x, freq, start_pos, list(states))
        return (_sample(logits, temperature), *new_states)

    def _chunk_step(self, x: Tensor, freq: Tensor, mask: Tensor, start_pos, *states: Tensor):
        """A chunk of prompt positions: updates the caches and states, no logits. The hidden state is returned
        too: the KV writes only run if something in the output depends on them, and the last layer's write
        feeds nothing else."""
        h, new_states = self._run_blocks(x, freq, start_pos, list(states), mask)
        return (h, *new_states)

    def _text_freq(self, pos: int) -> Tensor:
        """Rotary row for a text position. Text positions are the same on all three MRoPE axes, so this is
        the plain partial RoPE table."""
        # A fresh tensor per call: the JIT needs every input to have the same structure from step to step.
        return Tensor(self._freq_table[pos].reshape(1, 1, 1, self.cfg.rope_dim)).realize()

    def _embed_token(self, token: int) -> Tensor:
        return self.embed[Tensor([[token]], dtype=dtypes.int32)].float().realize()

    def text_step(self, token: int, pos: int) -> Step:
        return Step(token, token, None, self._text_freq(pos).realize())

    def reset(self) -> None:
        for s in self.states:
            s.assign(Tensor.zeros_like(s)).realize()
        self._cached_tokens = []

    def _checkpoint_if_due(self) -> None:
        n = len(self._cached_tokens)
        if n % self.checkpoint_every == 0 and not any(toks == self._cached_tokens for toks, _ in self._checkpoints):
            self._checkpoints.append((list(self._cached_tokens), [s.clone().realize() for s in self.states]))
            del self._checkpoints[:-self.max_checkpoints]

    def _advance_chunk(self, steps: list[Step], start: int) -> None:
        """Feed a run of prompt positions in one JIT call. They are keyed and placed at `start`, `start+1`, ..."""
        c = self.cfg
        n = len(steps)
        x = np.zeros((n, c.dim), dtype=np.float32)
        text = [i for i, st in enumerate(steps) if st.vec is None]
        if text:
            ids = Tensor([[steps[i].token for i in text]], dtype=dtypes.int32)
            x[text] = self.embed[ids].float().realize().numpy()[0]
        for i, st in enumerate(steps):
            if st.vec is not None:
                x[i] = st.vec.numpy().reshape(-1)
        freq = np.concatenate([st.freq.numpy().reshape(1, -1) for st in steps], axis=0)
        mask = np.full((1, 1, n, c.max_context), -np.inf, dtype=np.float32)
        for j in range(n):
            mask[0, 0, j, :start + j + 1] = 0.0
        jit = self._chunk_jits.get(n)
        if jit is None:
            jit = self._chunk_jits[n] = TinyJit(self._chunk_step)
        out = jit(Tensor(x.reshape(1, n, -1)).realize(), Tensor(freq.reshape(1, 1, n, c.rope_dim)).realize(),
                  Tensor(mask).realize(), self._pos.bind(start), *self.states)
        new_states = [t.realize() for t in out[1:]]
        for s, t in zip(self.states, new_states):
            s.assign(t).realize()
        self._cached_tokens.extend(st.key for st in steps)
        self.steps_run += n
        self._checkpoint_if_due()

    def _prefill(self, steps: list[Step], start: int) -> None:
        """Feed `steps` (positions start, start+1, ...) without sampling. Chunks are powers of two, up to
        MAX_CHUNK, and never cross a checkpoint boundary, so snapshots land exactly where they would per token."""
        i = 0
        while i < len(steps):
            pos = start + i
            to_boundary = self.checkpoint_every - pos % self.checkpoint_every
            size = min(len(steps) - i, to_boundary, MAX_CHUNK)
            size = 1 << (size.bit_length() - 1)  # largest power of two <= size
            if size == 1:
                self._advance(steps[i], pos, Tensor([0.0]))  # the sample is discarded
            else:
                self._advance_chunk(steps[i:i + size], pos)
            i += size

    def _advance(self, step: Step, pos: int, temperature: Tensor) -> Tensor:
        self._cached_tokens.append(step.key)
        x = step.vec if step.vec is not None else self._embed_token(step.token)
        out = self._jit(x, step.freq, self._pos.bind(pos), temperature, *self.states)
        sampled, new_states = out[0].realize(), [n.realize() for n in out[1:]]
        for s, n in zip(self.states, new_states):
            s.assign(n).realize()
        self.steps_run += 1
        self._checkpoint_if_due()
        return sampled

    def _prepare(self, tokens: list[object]) -> None:
        """Put the caches in the state for `tokens`: keep the live state, restore a snapshot, or start over."""
        if not self._cached_tokens:
            self._checkpoints.clear()  # nothing cached: a fresh start, e.g. after the benchmark's cache drop
            self.reset()
            return
        shared = 0
        for a, b in zip(self._cached_tokens, tokens):
            if a != b:
                break
            shared += 1
        shared = min(shared, len(tokens) - 1)  # at least the last token is always fed
        if shared == len(self._cached_tokens):
            return  # the live state is a prefix of this prompt: keep it
        best = None
        for toks, snap in self._checkpoints:
            if len(toks) <= shared and tokens[:len(toks)] == toks and (best is None or len(toks) > len(best[0])):
                best = (toks, snap)
        if best is None:
            self.reset()
            return
        for s, c in zip(self.states, best[1]):
            s.assign(c.clone()).realize()
        self._cached_tokens = list(best[0])

    def logits(self, token: int, pos: int) -> Tensor:
        """Unjitted, for tests. The caller must feed positions in order, starting at 0 after reset()."""
        self._cached_tokens.append(token)
        logits, new_states = self.forward(self._embed_token(token), self._text_freq(pos),
                                          self._pos.bind(pos), self.states)
        # Realize everything into fresh buffers first: a new state can be a view of the old one, and writing
        # it back in place while it is still being computed would read values that are already overwritten.
        logits = logits.realize()
        new_states = [n.realize() for n in new_states]
        for s, n in zip(self.states, new_states):
            s.assign(n).realize()
        return logits

    def generate_steps(self, steps: list[Step], next_pos: int, temperature: float = 0.0):
        """Feed the prompt `steps` (skipping whatever the caches already hold), then yield generated token ids.

        `next_pos` is the rotary position of the first generated token. Generation stops when the cache is full.
        """
        self._prepare([s.key for s in steps])
        temp = Tensor([temperature])
        done = len(self._cached_tokens)
        self._prefill(steps[done:len(steps) - 1], done)
        out = self._advance(steps[-1], len(steps) - 1, temp)
        length = len(steps)
        while length < self.cfg.max_context:
            token = int(out.item())
            yield token
            length += 1
            if length >= self.cfg.max_context:
                break
            out = self._advance(self.text_step(token, next_pos), length - 1, temp)
            next_pos += 1

    def generate(self, tokens: list[int], temperature: float = 0.0):
        """Text generation. Yields token ids after `tokens` and appends them to the list."""
        steps = [self.text_step(t, i) for i, t in enumerate(tokens)]
        for token in self.generate_steps(steps, len(tokens), temperature):
            tokens.append(token)
            yield token


# ----- loading -----

_NORM_KEYS = ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight",
              "self_attn.k_norm.weight", "norm.weight", "linear_attn.norm.weight")
_FP32_KEYS = ("linear_attn.dt_bias",)


def _text_files(model_dir: Path) -> list[str]:
    """Checkpoint files that hold text weights. Shards that only hold vision or MTP weights are skipped."""
    index = model_dir / "model.safetensors.index.json"
    if not index.exists():
        return ["model.safetensors"]
    weight_map = json.loads(index.read_text())["weight_map"]
    return sorted({f for name, f in weight_map.items() if name.startswith(TEXT_PREFIX)})


def load_qwen35(model_dir: Path, max_context: int) -> Qwen35Model:
    cfg = config_from_hf(json.loads((model_dir / "config.json").read_text()), max_context)
    raw: dict[str, Tensor] = {}
    for name in _text_files(model_dir):
        for key, tensor in nn.state.safe_load(str(model_dir / name)).items():
            if key.startswith(TEXT_PREFIX):
                raw[key[len(TEXT_PREFIX):]] = tensor.to(Device.DEFAULT).realize()

    w: dict[str, Tensor] = {}
    for key, tensor in raw.items():
        if key.endswith("linear_attn.conv1d.weight"):
            w[key] = tensor.reshape(tensor.shape[0], tensor.shape[-1]).float().realize()
        elif key.endswith("linear_attn.A_log"):
            w[key[:-len("A_log")] + "A"] = tensor.float().exp().realize()
        elif key.endswith(_NORM_KEYS) or key.endswith(_FP32_KEYS):
            w[key] = tensor.float().realize()
        else:
            w[key] = tensor.cast(dtypes.float16).realize()
    if "embed_tokens.weight" not in w:
        raise KeyError("checkpoint has no model.language_model.embed_tokens.weight")
    return Qwen35Model(cfg, w, dtype=dtypes.float16)
