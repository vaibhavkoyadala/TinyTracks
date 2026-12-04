"""Realtime transcription over a WebSocket, with the event shapes of OpenAI's Realtime API for transcription.

Client -> server:  transcription_session.update, input_audio_buffer.append, input_audio_buffer.commit,
                   input_audio_buffer.clear
Server -> client:  transcription_session.created, transcription_session.updated, input_audio_buffer.committed,
                   input_audio_buffer.cleared, conversation.item.input_audio_transcription.delta,
                   conversation.item.input_audio_transcription.completed, error

Audio is 16-bit little-endian mono PCM at 24 kHz, base64 in the `audio` field, as in OpenAI's API.
Only manual commit is supported (turn_detection null), which is what push-to-talk needs.

Whisper runs on pockets of audio. Each full pocket of POCKET_SECONDS is decoded on its own and its text is
sent as a delta straight away, so a decode never grows with the utterance. On commit only the unfinished
tail is decoded, and the transcript (all pockets joined) is sent as `completed`.

This module has no I/O. The WebSocket endpoint in openai_api.py runs `handle` on a worker thread.
"""
from __future__ import annotations

import base64
import json
import secrets
from typing import Callable

import numpy as np

from audio import SAMPLE_RATE, resample

INPUT_RATE = 24000        # OpenAI's pcm16 rate
POCKET_SECONDS = 3.0      # one decode per pocket; each decode costs about the same, whatever the utterance length
MIN_TAIL_SECONDS = 0.2    # a shorter tail at commit is too little speech to decode


def _id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(12)}"


def _error(code: str, message: str, kind: str = "invalid_request_error") -> dict:
    return {"type": "error", "error": {"type": kind, "code": code, "message": message}}


class RealtimeSession:
    def __init__(
        self,
        transcribe: Callable[[str, np.ndarray, str | None], str],
        models: list[str],
    ):
        """transcribe(model_id, samples_16k, language) -> text. models: the live transcription models."""
        if not models:
            raise ValueError("no transcription model is live")
        self._transcribe = transcribe
        self._models = list(models)
        self.session_id = _id("sess")
        self.model = self._models[0]
        self.language: str | None = None
        self._reset_utterance()

    # ----- helpers

    def _reset_utterance(self) -> None:
        self.item_id: str | None = None
        self.audio = np.zeros(0, dtype=np.float32)
        self._decoded = 0          # samples already covered by a pocket
        self._texts: list[str] = []  # text of each decoded pocket, in order

    def _session_json(self) -> dict:
        return {
            "id": self.session_id,
            "object": "realtime.transcription_session",
            "input_audio_format": "pcm16",
            "input_audio_transcription": {"model": self.model, "language": self.language},
            "turn_detection": None,
        }

    def created(self) -> dict:
        return {"type": "transcription_session.created", "session": self._session_json()}

    # ----- events

    def handle(self, event: object) -> list[dict]:
        if not isinstance(event, dict):
            return [_error("invalid_event", "Each event must be a JSON object.")]
        kind = event.get("type")
        if kind == "transcription_session.update":
            return self._update(event)
        if kind == "input_audio_buffer.append":
            return self._append(event)
        if kind == "input_audio_buffer.commit":
            return self._commit()
        if kind == "input_audio_buffer.clear":
            self._reset_utterance()
            return [{"type": "input_audio_buffer.cleared"}]
        return [_error("unknown_event", f"Unknown event type '{kind}'.")]

    def _update(self, event: dict) -> list[dict]:
        session = event.get("session") or {}
        if not isinstance(session, dict):
            return [_error("invalid_session", "session must be an object.")]
        fmt = session.get("input_audio_format", "pcm16")
        if fmt != "pcm16":
            return [_error("unsupported_format", "input_audio_format must be pcm16.")]
        if session.get("turn_detection") is not None:
            return [_error("unsupported_turn_detection", "Only manual commit is supported: send turn_detection null.")]
        trans = session.get("input_audio_transcription") or {}
        if not isinstance(trans, dict):
            return [_error("invalid_session", "input_audio_transcription must be an object.")]
        model = trans.get("model", self.model)
        if model not in self._models:
            return [_error("model_not_live", f"{model} is not a live transcription model.", "invalid_request_error")]
        language = trans.get("language")
        if language is not None and not isinstance(language, str):
            return [_error("invalid_session", "language must be a string.")]
        self.model = model
        self.language = language or None
        return [{"type": "transcription_session.updated", "session": self._session_json()}]

    def handle_batch(self, messages: list[str]) -> list[dict]:
        """Handles raw JSON messages that arrived together. Consecutive audio appends are merged into one
        append, so a backlog costs one decode instead of one per message."""
        out: list[dict] = []
        audio = bytearray()

        def flush() -> None:
            if audio:
                out.extend(self._append_pcm(bytes(audio)))
                audio.clear()

        for raw in messages:
            try:
                event = json.loads(raw)
            except ValueError:
                flush()
                out.append(_error("invalid_json", "The event is not valid JSON."))
                continue
            if isinstance(event, dict) and event.get("type") == "input_audio_buffer.append":
                pcm, err = self._decode_audio(event)
                if err:
                    flush()
                    out.append(err)
                else:
                    audio.extend(pcm)
                continue
            flush()
            out.extend(self.handle(event))
        flush()
        return out

    def _decode_audio(self, event: dict) -> tuple[bytes, dict | None]:
        try:
            raw = base64.b64decode(event.get("audio", ""), validate=True)
        except (ValueError, TypeError):
            return b"", _error("invalid_audio", "audio must be base64 PCM16.")
        if len(raw) % 2:
            return b"", _error("invalid_audio", "audio must hold whole 16-bit samples.")
        return raw, None

    def _append(self, event: dict) -> list[dict]:
        raw, err = self._decode_audio(event)
        if err:
            return [err]
        return self._append_pcm(raw)

    def _append_pcm(self, raw: bytes) -> list[dict]:
        if not raw:
            return []
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        chunk = resample(pcm, INPUT_RATE, SAMPLE_RATE)
        if self.item_id is None:
            self.item_id = _id("item")
        self.audio = np.concatenate([self.audio, chunk])
        pocket = int(POCKET_SECONDS * SAMPLE_RATE)
        events: list[dict] = []
        while len(self.audio) - self._decoded >= pocket:
            events.extend(self._pocket(self.audio[self._decoded:self._decoded + pocket]))
            self._decoded += pocket
        return events

    def _pocket(self, samples: np.ndarray) -> list[dict]:
        text = self._transcribe(self.model, samples, self.language).strip()
        self._texts.append(text)
        if not text:
            return []
        delta = (" " if len(self._texts) > 1 and any(self._texts[:-1]) else "") + text
        return [{
            "type": "conversation.item.input_audio_transcription.delta",
            "item_id": self.item_id,
            "content_index": 0,
            "delta": delta,
        }]

    def _commit(self) -> list[dict]:
        if self.item_id is None:
            return [_error("empty_buffer", "The audio buffer is empty.")]
        item_id = self.item_id
        events: list[dict] = []
        tail = self.audio[self._decoded:]
        if len(tail) >= MIN_TAIL_SECONDS * SAMPLE_RATE:
            tail_text = self._transcribe(self.model, tail, self.language).strip()
            self._texts.append(tail_text)
            if tail_text:
                delta = (" " if any(self._texts[:-1]) else "") + tail_text
                events.append({
                    "type": "conversation.item.input_audio_transcription.delta",
                    "item_id": item_id,
                    "content_index": 0,
                    "delta": delta,
                })
        transcript = " ".join(t for t in self._texts if t)
        self._reset_utterance()
        return events + [
            {"type": "input_audio_buffer.committed", "item_id": item_id, "previous_item_id": None},
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": item_id,
                "content_index": 0,
                "transcript": transcript,
            },
        ]
