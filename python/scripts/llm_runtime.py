"""A loaded language model: weights, tokenizer, chat template and stop tokens.

tinygrad runs on one device and its global state (JIT, BEAM settings) is not thread-safe,
so callers must hold the inference lock in serving.py while they use a LoadedModel.
"""
from __future__ import annotations

import gc
import json
import time
from collections.abc import Iterator
from pathlib import Path

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from tokenizers import Tokenizer

from kernel_cache import tuned_kernels
from llm_loader import load_transformer

STOP_TOKEN_NAMES = ("<|im_end|>", "<|endoftext|>", "</s>", "<|end_of_text|>", "<|return|>")

HARMONY_SYSTEM = "You are a helpful assistant.\n\nReasoning: low"


class ContextTooLong(ValueError):
    pass


class LoadedModel:
    kind = "chat"

    def __init__(self, model_id: str, model_dir: Path, max_context: int, tuned_width: int | None = None):
        self.model_id = model_id
        self.tuned_width = tuned_width  # BEAM width whose cached kernels to serve with (None: defaults)
        self.model_dir = model_dir
        self.max_context = max_context
        self.model, self.config = load_transformer(model_dir, max_context)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

        # Models without a chat template in tokenizer_config (GPT-OSS) use the Harmony format.
        tok_cfg = json.loads((model_dir / "tokenizer_config.json").read_text())
        # Some checkpoints keep the template in chat_template.jinja instead of tokenizer_config.json.
        template_text = tok_cfg.get("chat_template")
        if template_text is None and (model_dir / "chat_template.jinja").exists():
            template_text = (model_dir / "chat_template.jinja").read_text()
        self.harmony = template_text is None
        self.template = None
        if not self.harmony:
            env = jinja2.Environment(extensions=[GenerationTag])
            env.globals["raise_exception"] = _raise
            self.template = env.from_string(template_text)

        self.stop_ids = self._stop_ids(model_dir)

    def _stop_ids(self, model_dir: Path) -> set[int]:
        ids: set[int] = set()
        gen_path = model_dir / "generation_config.json"
        if gen_path.exists():
            eos = json.loads(gen_path.read_text()).get("eos_token_id")
            ids.update(eos if isinstance(eos, list) else [eos] if eos is not None else [])
        config_path = model_dir / "config.json"
        if config_path.exists():
            eos = json.loads(config_path.read_text()).get("eos_token_id")
            ids.update(eos if isinstance(eos, list) else [eos] if eos is not None else [])
        for name in STOP_TOKEN_NAMES:
            tid = self.tokenizer.token_to_id(name)
            if tid is not None:
                ids.add(tid)
        return ids

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        if self.harmony:
            text = harmony_prompt(messages)
        else:
            text = self.template.render(messages=messages, add_generation_prompt=True)
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) >= self.max_context:
            raise ContextTooLong(
                f"prompt has {len(ids)} tokens, but the model context is {self.max_context}")
        return ids

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def generate(self, ids: list[int], max_new_tokens: int, temperature: float, info: dict) -> Iterator[int]:
        """Yield generated token ids. `info` receives finish_reason and timings when done."""
        info.update(finish_reason="length", completion_tokens=0, prefill_s=None, decode_s=None)
        start = time.perf_counter()
        first_at = None
        produced = 0
        final_only = HarmonyFilter(self.tokenizer) if self.harmony else None
        # Cached BEAM kernels for this model (if a benchmark found any) are applied while generating.
        with tuned_kernels(self.tuned_width):
            for token in self.model.generate(list(ids), temperature=temperature):
                now = time.perf_counter()
                if first_at is None:
                    first_at = now
                    info["prefill_s"] = now - start
                if token in self.stop_ids:
                    info["finish_reason"] = "stop"
                    break
                if final_only is not None and not final_only.feed(token):
                    continue  # reasoning (analysis channel) or channel markers: not shown
                yield token
                produced += 1
                info["completion_tokens"] = produced
                if produced >= max_new_tokens:
                    break
        if first_at is not None:
            info["decode_s"] = time.perf_counter() - first_at
        info["total_s"] = time.perf_counter() - start

    def close(self) -> None:
        self.model = None
        gc.collect()


def harmony_prompt(messages: list[dict]) -> str:
    """Render chat messages in OpenAI's Harmony format, ending where the assistant's reply begins."""
    parts = [f"<|start|>system<|message|>{HARMONY_SYSTEM}<|end|>"]
    for m in messages:
        role, content = m["role"], m["content"]
        if role == "system":
            parts.append(f"<|start|>developer<|message|>{content}<|end|>")
        elif role == "assistant":
            parts.append(f"<|start|>assistant<|channel|>final<|message|>{content}<|end|>")
        else:
            parts.append(f"<|start|>user<|message|>{content}<|end|>")
    parts.append("<|start|>assistant")
    return "".join(parts)


class HarmonyFilter:
    """Passes only the final-channel tokens of a Harmony reply. The analysis channel (the model's
    reasoning) and the channel markers are dropped, so the user sees just the answer."""

    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer
        self.channel = tokenizer.token_to_id("<|channel|>")
        self.message = tokenizer.token_to_id("<|message|>")
        self.in_name = False
        self.name_ids: list[int] = []
        self.final = False

    def feed(self, token: int) -> bool:
        """Return True if this token belongs in the visible reply."""
        if token == self.channel:
            self.in_name, self.name_ids = True, []
            return False
        if self.in_name:
            if token == self.message:
                self.in_name = False
                self.final = self.tokenizer.decode(self.name_ids).strip() == "final"
            else:
                self.name_ids.append(token)
            return False
        return self.final


class TextStreamer:
    """Turns a stream of token ids into text deltas, holding back incomplete UTF-8."""

    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.emitted = ""

    def push(self, token: int, final: bool = False) -> str:
        self.ids.append(token)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        if not final and text.endswith("�"):
            return ""
        if not text.startswith(self.emitted):
            return ""
        delta = text[len(self.emitted):]
        self.emitted = text
        return delta

    def flush(self) -> str:
        """Emit whatever is still held back at the end of generation."""
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)
        if not text.startswith(self.emitted):
            return ""
        delta = text[len(self.emitted):]
        self.emitted = text
        return delta


class GenerationTag(Extension):
    """Transformers' `{% generation %}...{% endgeneration %}` marks assistant tokens for training masks.
    It changes nothing in the rendered prompt, so the body is rendered as-is."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.Scope(body, lineno=lineno)


def _raise(message: str):
    raise jinja2.TemplateError(message)
