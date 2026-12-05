"""External upstreams for the local OpenAI-compatible API: Photon Tap, OpenAI and Inkling 2.

Each upstream is configured from the environment and speaks the OpenAI chat API:
  Photon Tap  PHOTON_TAP_BASE_URL (e.g. http://127.0.0.1:8090/api/v1) and PHOTON_TAP_API_KEY (sk-pt-v1-...)
  OpenAI      OPENAI_API_KEY, and optionally OPENAI_BASE_URL (default https://api.openai.com/v1)
  Inkling 2   INKLING_BASE_URL (any OpenAI-compatible host that serves Inkling 2) and INKLING_API_KEY.
              Only Inkling 2 models are listed (ids containing "inkling-2", "inkling 2" or "inkling2").

An upstream is on when its variables are set. Its models are listed with a prefix, so ids never clash:
  photon-tap/anthropic/claude-sonnet-4-5    openai/gpt-4o    inkling/thinkingmachines/inkling-2-small
Requests are forwarded with only the model id changed, and the key stays in this process.
Streaming (stream: true) is passed through as server-sent events as the upstream produces them.
Calls block, so callers run them on a worker thread.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Iterator, Mapping

CONNECT_TIMEOUT = 15
READ_TIMEOUT = 600  # reasoning models can think for minutes before they answer
LIST_TTL = 300      # seconds to reuse a model list

# OpenAI's /models lists embeddings, speech, image and other non-chat models too. Keep chat models only.
OPENAI_CHAT = re.compile(r"^(gpt-|o\d)")
OPENAI_NOT_CHAT = re.compile(r"(audio|realtime|tts|transcribe|image|embedding|moderation|search|instruct|dall-e|whisper|davinci|babbage)")

# Inkling 2 hosts name it differently (inkling-2-small, Inkling-2-Mini, inkling 2), so match loosely.
INKLING_2 = re.compile(r"inkling[-_ ]?2", re.IGNORECASE)


class UpstreamError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class Config:
    prefix: str            # "photon-tap/" or "openai/"
    label: str             # shown in messages
    base_url: str
    api_key: str
    chat_only: bool = False  # filter the model list down to chat models (OpenAI)
    only: re.Pattern | None = None  # keep only the models whose upstream id matches (Inkling 2)


def _warn(text: str) -> None:
    print(f"[upstream] {text}", file=sys.stderr, flush=True)


def _valid_base(base: str, name: str) -> str | None:
    if not base.startswith(("http://", "https://")):
        _warn(f"{name} must start with http:// or https://; that upstream is off")
        return None
    return base


def configs_from_env(env: Mapping[str, str] | None = None) -> list[Config]:
    env = os.environ if env is None else env
    found: list[Config] = []

    photon_base = (env.get("PHOTON_TAP_BASE_URL") or "").strip().rstrip("/")
    photon_key = (env.get("PHOTON_TAP_API_KEY") or "").strip()
    if photon_base and photon_key:
        if _valid_base(photon_base, "PHOTON_TAP_BASE_URL"):
            found.append(Config("photon-tap/", "Photon Tap", photon_base, photon_key))
    elif photon_base or photon_key:
        _warn("Photon Tap is off: set both PHOTON_TAP_BASE_URL and PHOTON_TAP_API_KEY")

    openai_key = (env.get("OPENAI_API_KEY") or "").strip()
    if openai_key:
        openai_base = (env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/")
        if _valid_base(openai_base, "OPENAI_BASE_URL"):
            found.append(Config("openai/", "OpenAI", openai_base, openai_key, chat_only=True))

    inkling_base = (env.get("INKLING_BASE_URL") or "").strip().rstrip("/")
    inkling_key = (env.get("INKLING_API_KEY") or "").strip()
    if inkling_base and inkling_key:
        if _valid_base(inkling_base, "INKLING_BASE_URL"):
            found.append(Config("inkling/", "Inkling 2", inkling_base, inkling_key, only=INKLING_2))
    elif inkling_base or inkling_key:
        _warn("Inkling 2 is off: set both INKLING_BASE_URL and INKLING_API_KEY")
    return found


def config_for_model(configs: list[Config], model_id: object) -> Config | None:
    if not isinstance(model_id, str):
        return None
    for cfg in configs:
        if model_id.startswith(cfg.prefix):
            return cfg
    return None


def upstream_model(cfg: Config, model_id: str) -> str:
    return model_id[len(cfg.prefix):]


def _message(raw: bytes) -> str:
    try:
        data = json.loads(raw)
        err = data.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return err["message"][:500]
        if isinstance(data.get("message"), str):
            return data["message"][:500]
    except (ValueError, AttributeError):
        pass
    return raw.decode("utf-8", "replace")[:300] or "The upstream returned an error"


def _open(cfg: Config, path: str, body: dict | None, timeout: float):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        cfg.base_url + path,
        data=data,
        method="POST" if body is not None else "GET",
        headers={
            "Authorization": f"Bearer {cfg.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        exc.close()
        raise UpstreamError(exc.code, _message(raw)) from None
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise UpstreamError(502, f"{cfg.label} is not reachable: {reason}") from None


_list_cache: dict[tuple[str, str], tuple[float, list[dict]]] = {}


def list_models(cfg: Config) -> list[dict]:
    """Models from one upstream as OpenAI model entries with its prefix. Cached briefly."""
    now = time.monotonic()
    key = (cfg.base_url, cfg.prefix)
    hit = _list_cache.get(key)
    if hit and now - hit[0] < LIST_TTL:
        return hit[1]
    with _open(cfg, "/models", None, CONNECT_TIMEOUT) as resp:
        data = json.load(resp)
    models = []
    for item in data.get("data", []):
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            continue
        raw_id = item["id"]
        if cfg.chat_only and not (OPENAI_CHAT.match(raw_id) and not OPENAI_NOT_CHAT.search(raw_id)):
            continue
        if cfg.only is not None and not cfg.only.search(raw_id):
            continue
        models.append({
            "id": cfg.prefix + raw_id,
            "object": "model",
            "created": int(now),
            "owned_by": cfg.label,
            "name": item.get("name") or raw_id,
        })
    models.sort(key=lambda m: m["id"])
    _list_cache[key] = (now, models)
    return models


def chat(cfg: Config, body: dict) -> dict:
    payload = dict(body, model=upstream_model(cfg, body["model"]), stream=False)
    with _open(cfg, "/chat/completions", payload, READ_TIMEOUT) as resp:
        return json.load(resp)


def chat_stream(cfg: Config, body: dict) -> Iterator[bytes]:
    """Server-sent event lines from the upstream, as they arrive. The request is opened here, so an
    error (bad key, unknown model, unreachable) raises UpstreamError before anything is streamed."""
    payload = dict(body, model=upstream_model(cfg, body["model"]), stream=True)
    resp = _open(cfg, "/chat/completions", payload, READ_TIMEOUT)

    def lines() -> Iterator[bytes]:
        try:
            for line in resp:
                yield line
        finally:
            resp.close()

    return lines()
