"""Reader for whisper.cpp GGML model files (the legacy "ggml" magic), Whisper weights only.

Tensor types handled: F32, F16 and Q8_0 (blocks of 32 int8 values, each block with an FP16 scale).
Tensors are returned as float32 with the Hugging Face attribute names used by whisper_model.py, so
they load with the same strict load_state_dict as the safetensors files.
The GGML header and vocabulary are skipped: the config and tokenizer come from the Hugging Face files.
"""
from __future__ import annotations

import re
import struct
from pathlib import Path

import numpy as np

MAGIC = 0x67676D6C  # "ggml"
TYPE_F32, TYPE_F16, TYPE_Q8_0 = 0, 1, 8
Q8_BLOCK = 32
Q8_BYTES = 2 + Q8_BLOCK  # FP16 scale + 32 int8


class GgmlError(ValueError):
    pass


def read_ggml(path: Path) -> dict[str, np.ndarray]:
    """Return {ggml_name: float32 array} with numpy shapes (ggml stores the innermost dim first)."""
    out: dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        magic, = struct.unpack("<i", f.read(4))
        if magic != MAGIC:
            raise GgmlError("not a whisper.cpp GGML file")
        f.seek(4 + 11 * 4, 0)  # hyperparameters: n_vocab .. ftype (11 int32)
        n_mels, n_fft = struct.unpack("<ii", f.read(8))
        f.seek(n_mels * n_fft * 4, 1)  # mel filters (we compute our own)
        n_vocab, = struct.unpack("<i", f.read(4))
        for _ in range(n_vocab):
            length, = struct.unpack("<i", f.read(4))
            f.seek(length, 1)

        while True:
            head = f.read(12)
            if not head:
                break
            if len(head) != 12:
                raise GgmlError("truncated tensor header")
            n_dims, name_len, ttype = struct.unpack("<iii", head)
            ne = struct.unpack(f"<{n_dims}i", f.read(4 * n_dims))
            name = f.read(name_len).decode("utf-8")
            shape = tuple(reversed(ne))
            count = int(np.prod(shape))
            if ttype == TYPE_F32:
                arr = np.frombuffer(f.read(count * 4), dtype="<f4").astype(np.float32)
            elif ttype == TYPE_F16:
                arr = np.frombuffer(f.read(count * 2), dtype="<f2").astype(np.float32)
            elif ttype == TYPE_Q8_0:
                if count % Q8_BLOCK:
                    raise GgmlError(f"{name}: size is not a multiple of {Q8_BLOCK}")
                raw = np.frombuffer(f.read(count // Q8_BLOCK * Q8_BYTES), dtype=np.uint8).reshape(-1, Q8_BYTES)
                scale = np.ascontiguousarray(raw[:, :2]).view("<f2").astype(np.float32)
                qs = np.ascontiguousarray(raw[:, 2:]).view(np.int8).astype(np.float32)
                arr = (qs * scale).reshape(-1)
            else:
                raise GgmlError(f"{name}: unsupported tensor type {ttype}")
            out[name] = arr.reshape(shape)
    return out


_BLOCK_SUBS = [
    (r"attn_ln\.", "self_attn_layer_norm."),
    (r"attn\.query\.", "self_attn.q_proj."),
    (r"attn\.key\.", "self_attn.k_proj."),
    (r"attn\.value\.", "self_attn.v_proj."),
    (r"attn\.out\.", "self_attn.out_proj."),
    (r"cross_attn_ln\.", "encoder_attn_layer_norm."),
    (r"cross_attn\.query\.", "encoder_attn.q_proj."),
    (r"cross_attn\.key\.", "encoder_attn.k_proj."),
    (r"cross_attn\.value\.", "encoder_attn.v_proj."),
    (r"cross_attn\.out\.", "encoder_attn.out_proj."),
    (r"mlp_ln\.", "final_layer_norm."),
    (r"mlp\.0\.", "fc1."),
    (r"mlp\.2\.", "fc2."),
]


def to_hf_name(name: str) -> str:
    """ggml tensor name -> attribute name under WhisperForConditionalGeneration (prefix 'model.')."""
    simple = {
        "encoder.positional_embedding": "model.encoder.embed_positions.weight",
        "decoder.positional_embedding": "model.decoder.embed_positions.weight",
        "decoder.token_embedding.weight": "model.decoder.embed_tokens.weight",
        "encoder.ln_post.weight": "model.encoder.layer_norm.weight",
        "encoder.ln_post.bias": "model.encoder.layer_norm.bias",
        "decoder.ln.weight": "model.decoder.layer_norm.weight",
        "decoder.ln.bias": "model.decoder.layer_norm.bias",
    }
    if name in simple:
        return simple[name]
    m = re.fullmatch(r"(encoder|decoder)\.(conv[12]|blocks\.\d+\..*)\.(weight|bias)", name)
    if m:
        side, rest, leaf = m.groups()
        if rest.startswith("conv"):
            return f"model.{side}.{rest}.{leaf}"
        m2 = re.fullmatch(r"blocks\.(\d+)\.(.*)", rest)
        layer, sub = m2.groups()
        sub += "."  # patterns in _BLOCK_SUBS end with a dot
        for pat, rep in _BLOCK_SUBS:
            if re.match(pat, sub):
                sub = re.sub(pat, rep, sub, count=1)
                break
        else:
            raise GgmlError(f"unmapped tensor {name}")
        return f"model.{side}.layers.{layer}.{sub}{leaf}"
    raise GgmlError(f"unmapped tensor {name}")


def hf_weights(path: Path) -> dict[str, np.ndarray]:
    """GGML file -> {hugging face key: float32 array} ready for load_state_dict."""
    out: dict[str, np.ndarray] = {}
    for name, arr in read_ggml(path).items():
        if arr.ndim == 2 and arr.shape[1] == 1:  # conv biases are stored as (C, 1) after the shape reversal
            arr = arr.reshape(-1)
        out[to_hf_name(name)] = arr
    return out
