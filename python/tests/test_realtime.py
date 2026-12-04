"""Realtime transcription session logic, with a scripted transcriber (no model needed).

Run with: python/venv/bin/python -m unittest discover -s python/tests -v
"""
from __future__ import annotations

import base64
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from realtime import RealtimeSession  # noqa: E402

DELTA = "conversation.item.input_audio_transcription.delta"
COMPLETED = "conversation.item.input_audio_transcription.completed"


def pcm24k(seconds: float) -> str:
    """Base64 PCM16 at 24 kHz, the format the client sends."""
    samples = np.zeros(int(24000 * seconds), dtype="<i2")
    return base64.b64encode(samples.tobytes()).decode()


class Scripted:
    """A transcriber that returns the next scripted text, and records how much audio it was given."""

    def __init__(self, *texts: str):
        self.texts = list(texts)
        self.lengths: list[int] = []

    def __call__(self, model: str, samples: np.ndarray, language: str | None) -> str:
        self.lengths.append(len(samples))
        return self.texts.pop(0) if self.texts else ""


class RealtimeSessionTest(unittest.TestCase):
    def make(self, *texts: str) -> tuple[RealtimeSession, Scripted]:
        scripted = Scripted(*texts)
        return RealtimeSession(scripted, ["whisper-base-en-q8"]), scripted

    def test_created_and_update(self):
        s, _ = self.make()
        created = s.created()
        self.assertEqual(created["type"], "transcription_session.created")
        self.assertEqual(created["session"]["input_audio_format"], "pcm16")
        out = s.handle({"type": "transcription_session.update", "session": {
            "input_audio_format": "pcm16",
            "input_audio_transcription": {"model": "whisper-base-en-q8", "language": "en"},
            "turn_detection": None,
        }})
        self.assertEqual(out[0]["type"], "transcription_session.updated")
        self.assertEqual(s.language, "en")

    def test_update_rejects_what_it_cannot_do(self):
        s, _ = self.make()
        cases = [
            {"input_audio_format": "g711_ulaw"},
            {"turn_detection": {"type": "server_vad"}},
            {"input_audio_transcription": {"model": "not-live"}},
        ]
        for session in cases:
            with self.subTest(session=session):
                out = s.handle({"type": "transcription_session.update", "session": session})
                self.assertEqual(out[0]["type"], "error")

    def test_unknown_event_and_bad_audio_are_errors(self):
        s, _ = self.make()
        self.assertEqual(s.handle({"type": "nope"})[0]["type"], "error")
        self.assertEqual(s.handle({"type": "input_audio_buffer.append", "audio": "!!!"})[0]["type"], "error")
        odd = base64.b64encode(b"\x00\x00\x00").decode()
        self.assertEqual(s.handle({"type": "input_audio_buffer.append", "audio": odd})[0]["error"]["code"], "invalid_audio")
        self.assertEqual(s.handle("not an object")[0]["type"], "error")

    def test_each_full_pocket_is_decoded_and_sent_as_a_delta(self):
        s, scripted = self.make("hello there", "general kenobi")
        self.assertEqual(s.handle({"type": "input_audio_buffer.append", "audio": pcm24k(2.0)}), [])
        first = s.handle({"type": "input_audio_buffer.append", "audio": pcm24k(1.0)})
        self.assertEqual([e["delta"] for e in first], ["hello there"])
        second = s.handle({"type": "input_audio_buffer.append", "audio": pcm24k(3.0)})
        self.assertEqual([e["delta"] for e in second], [" general kenobi"])
        self.assertEqual(scripted.lengths, [48000, 48000])  # 3 s pockets at 16 kHz, each decoded alone

    def test_a_decode_does_not_grow_with_the_utterance(self):
        s, scripted = self.make(*["word"] * 5)
        for _ in range(5):
            s.handle({"type": "input_audio_buffer.append", "audio": pcm24k(3.0)})
        self.assertEqual(scripted.lengths, [48000] * 5)

    def test_no_decode_before_a_full_pocket(self):
        s, scripted = self.make("unused")
        self.assertEqual(s.handle({"type": "input_audio_buffer.append", "audio": pcm24k(2.5)}), [])
        self.assertEqual(scripted.lengths, [])

    def test_commit_decodes_only_the_tail_and_joins_the_pockets(self):
        s, scripted = self.make("hello there", "general", "kenobi")
        s.handle({"type": "input_audio_buffer.append", "audio": pcm24k(3.0)})
        s.handle({"type": "input_audio_buffer.append", "audio": pcm24k(1.0)})
        out = s.handle({"type": "input_audio_buffer.commit"})
        self.assertEqual([e["type"] for e in out], [DELTA, "input_audio_buffer.committed", COMPLETED])
        self.assertEqual(out[0]["delta"], " general")
        self.assertEqual(out[2]["transcript"], "hello there general")
        self.assertEqual(scripted.lengths, [48000, 16000])  # the 1 s tail, not the whole utterance
        self.assertEqual(out[1]["item_id"], out[2]["item_id"])
        self.assertEqual(s.handle({"type": "input_audio_buffer.commit"})[0]["error"]["code"], "empty_buffer")

    def test_a_tiny_tail_is_not_decoded(self):
        s, scripted = self.make("hello")
        s.handle({"type": "input_audio_buffer.append", "audio": pcm24k(3.0)})
        s.handle({"type": "input_audio_buffer.append", "audio": pcm24k(0.05)})
        out = s.handle({"type": "input_audio_buffer.commit"})
        self.assertEqual(scripted.lengths, [48000])
        self.assertEqual(out[-1]["transcript"], "hello")

    def test_clear_drops_the_audio(self):
        s, _ = self.make()
        s.handle({"type": "input_audio_buffer.append", "audio": pcm24k(0.5)})
        self.assertEqual(s.handle({"type": "input_audio_buffer.clear"}), [{"type": "input_audio_buffer.cleared"}])
        self.assertEqual(s.handle({"type": "input_audio_buffer.commit"})[0]["error"]["code"], "empty_buffer")

    def test_a_batch_of_appends_costs_one_decode(self):
        s, scripted = self.make("one two three")
        batch = [json.dumps({"type": "input_audio_buffer.append", "audio": pcm24k(0.5)}) for _ in range(4)]
        out = s.handle_batch(batch)
        self.assertEqual(out, [])  # 2 s is below one pocket
        self.assertEqual(scripted.lengths, [])
        out = s.handle_batch([json.dumps({"type": "input_audio_buffer.append", "audio": pcm24k(1.0)})])
        self.assertEqual(scripted.lengths, [48000])  # the merged batch fills one pocket: one decode

    def test_bad_json_in_a_batch_is_reported_and_the_rest_still_runs(self):
        s, _ = self.make("hello")
        out = s.handle_batch(["not json", json.dumps({"type": "input_audio_buffer.clear"})])
        self.assertEqual([e["type"] for e in out], ["error", "input_audio_buffer.cleared"])
        self.assertEqual(out[0]["error"]["code"], "invalid_json")

    def test_no_models_is_an_error(self):
        with self.assertRaises(ValueError):
            RealtimeSession(Scripted(), [])


if __name__ == "__main__":
    unittest.main()
