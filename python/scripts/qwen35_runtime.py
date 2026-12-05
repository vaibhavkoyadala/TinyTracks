"""Qwen3.5 with images: the text model from llm_qwen35 plus the Qwen3-VL vision tower.

The vision tower is the same design as Qwen3-VL's (learned position grid, LayerNorm blocks, merger). Qwen3.5's
checkpoint has no DeepStack levels, so the tower is built with none. Images are merged into the text stream by
replacing each image position's embedding with its vision feature, and every position gets its rotary row from
interleaved MRoPE (vl_image.mrope_positions), which for text is the plain RoPE.

Cache keys: a text position is keyed by its token id, an image position by ("img", digest, row). Two requests
share cache only where both the tokens and the image pixels match.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tinygrad import Device, Tensor, dtypes, nn

from llm_runtime import LoadedModel
from llm_qwen35 import Step, rope_inv_freq
from qwen3vl_model import VisionConfig, VisionTower, mrope_cos_sin
from vl_image import ImageInput, decode_data_url, mrope_positions, preprocess, QWEN3_SPEC
from vl_runtime import MAX_IMAGES
from kernel_cache import tuned_kernels

VISUAL_PREFIX = "model.visual."
IMAGE_PAD = "<|image_pad|>"


@dataclass
class Qwen35Prompt:
    """Token ids with image placeholders expanded, and what each position needs."""
    ids: list[int]
    images: list[ImageInput]
    slots: list[tuple[int, int] | None]   # per position: (image number, row) for image positions, else None
    digests: list[str]                    # per image: sha256 of its pixels, for cache keys
    positions: np.ndarray                 # (3, len(ids)) MRoPE positions


def _visual_weights(model_dir: Path) -> dict[str, Tensor]:
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    files = sorted({f for name, f in index.items() if name.startswith(VISUAL_PREFIX)})
    weights: dict[str, Tensor] = {}
    for name in files:
        for key, tensor in nn.state.safe_load(str(model_dir / name)).items():
            if key.startswith(VISUAL_PREFIX):
                weights[key[len(VISUAL_PREFIX):]] = tensor.to(Device.DEFAULT).cast(dtypes.float16).realize()
    return weights


def vision_config(raw: dict) -> VisionConfig:
    v = raw["vision_config"]
    return VisionConfig(
        depth=v["depth"], hidden=v["hidden_size"], heads=v["num_heads"], intermediate=v["intermediate_size"],
        out_hidden=v["out_hidden_size"], patch=v["patch_size"], temporal_patch=v["temporal_patch_size"],
        merge=v["spatial_merge_size"], deepstack=tuple(v.get("deepstack_visual_indexes", [])),
        num_grid=math.isqrt(v["num_position_embeddings"]),
    )


class LoadedQwen35(LoadedModel):
    """A chat model that also takes images. Text requests work exactly as with LoadedModel."""

    accepts_images = True

    def __init__(self, model_id: str, model_dir: Path, max_context: int, tuned_width: int | None = None):
        super().__init__(model_id, model_dir, max_context, tuned_width=tuned_width)
        raw = json.loads((model_dir / "config.json").read_text())
        self.vision = VisionTower(vision_config(raw), _visual_weights(model_dir))
        self.spec = QWEN3_SPEC
        self.image_pad = self.tokenizer.token_to_id(IMAGE_PAD)
        if self.image_pad is None:
            raise ValueError("this tokenizer has no image placeholder token")
        text = raw["text_config"]
        rope = text["rope_parameters"]
        self.rope_dim = self.model.cfg.rope_dim
        self.inv_freq = rope_inv_freq(self.rope_dim, float(rope["rope_theta"]))
        self.mrope_section = tuple(rope["mrope_section"])

    # ----- prompts -------------------------------------------------------------

    def prepare_prompt(self, messages: list[dict], images: list[str]) -> Qwen35Prompt:
        """`messages` may hold {"type": "image"} parts; `images` are data URLs in the same order."""
        if len(images) > MAX_IMAGES:
            raise ValueError(f"at most {MAX_IMAGES} images per request")
        decoded = [preprocess(decode_data_url(url), self.spec) for url in images]
        text = self.template.render(messages=messages, add_generation_prompt=True)
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids

        expanded: list[int] = []
        slots: list[tuple[int, int] | None] = []
        image_no = 0
        for tid in ids:
            if tid == self.image_pad:
                if image_no >= len(decoded):
                    raise ValueError("the prompt has more image placeholders than images")
                for row in range(decoded[image_no].llm_tokens):
                    expanded.append(self.image_pad)
                    slots.append((image_no, row))
                image_no += 1
            else:
                expanded.append(tid)
                slots.append(None)
        if image_no != len(decoded):
            raise ValueError("the prompt has fewer image placeholders than images")
        if len(expanded) >= self.max_context:
            raise ValueError(f"prompt has {len(expanded)} tokens, but the model context is {self.max_context}")
        positions = mrope_positions(expanded, [img.grid for img in decoded], self.image_pad, self.spec.merge)
        digests = [hashlib.sha256(img.pixels.tobytes()).hexdigest() for img in decoded]
        return Qwen35Prompt(expanded, decoded, slots, digests, positions)

    def _rotary_rows(self, positions: np.ndarray) -> np.ndarray:
        """(3, N) MRoPE positions -> (N, rope_dim) rows laid out as [cos halves | sin halves]."""
        cos, sin = mrope_cos_sin(positions, self.inv_freq, self.mrope_section)
        half = self.rope_dim // 2
        return np.concatenate([cos[:, :half], sin[:, :half]], axis=1).astype(np.float32)

    def _steps(self, prompt: Qwen35Prompt) -> list[Step]:
        rows = self._rotary_rows(prompt.positions)
        # Host copies, so every image step gets a fresh input tensor with the same structure (see Qwen35Model.reset).
        features = [self.vision(img)[0].float().realize().numpy() for img in prompt.images]
        steps: list[Step] = []
        for i, token in enumerate(prompt.ids):
            freq = Tensor(rows[i].reshape(1, 1, 1, self.rope_dim)).realize()
            slot = prompt.slots[i]
            if slot is None:
                steps.append(Step(token, token, None, freq))
            else:
                image_no, row = slot
                vec = Tensor(features[image_no][row].reshape(1, 1, -1)).realize()
                key = ("img", prompt.digests[image_no], row)
                steps.append(Step(key, token, vec, freq))
        return steps

    # ----- generation ----------------------------------------------------------

    def generate(self, prompt, max_new_tokens: int, temperature: float, info: dict):
        """Yield token ids. A Qwen35Prompt may hold images; a plain id list is a text prompt."""
        if not isinstance(prompt, Qwen35Prompt):
            yield from super().generate(prompt, max_new_tokens, temperature, info)
            return
        info.update(finish_reason="length", completion_tokens=0, prefill_s=None, decode_s=None)
        start = time.perf_counter()
        steps = self._steps(prompt)
        next_pos = int(prompt.positions.max()) + 1
        first_at = None
        produced = 0
        last = start
        with tuned_kernels(self.tuned_width):
            for token in self.model.generate_steps(steps, next_pos, temperature):
                last = time.perf_counter()
                if first_at is None:
                    first_at = last
                    info["prefill_s"] = last - start
                if token in self.stop_ids:
                    info["finish_reason"] = "stop"
                    break
                yield token
                produced += 1
                info["completion_tokens"] = produced
                if produced >= max_new_tokens:
                    break
        if first_at is not None:
            info["decode_s"] = last - first_at
        info["total_s"] = time.perf_counter() - start

    def warmup(self) -> None:
        prompt = self.prepare_prompt([{"role": "user", "content": "Hello"}], [])
        list(self.generate(prompt, 3, 0.0, {}))
