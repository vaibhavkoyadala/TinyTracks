"""External upstreams (Photon Tap, OpenAI), against a small stub server that answers like them.

Run with: python/venv/bin/python -m unittest discover -s python/tests -v
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import upstream  # noqa: E402

KEY = "sk-pt-v1-test-key-for-unit-tests-0123456789"
OPENAI_IDS = ["gpt-4o", "text-embedding-3-small", "whisper-1", "o3-mini", "tts-1", "gpt-4o-realtime-preview"]


class Stub(BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *args):  # keep test output quiet
        pass

    def _send(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _auth_ok(self) -> bool:
        return self.headers.get("Authorization") == f"Bearer {KEY}"

    def do_GET(self):
        if not self._auth_ok():
            return self._send(401, {"error": {"message": "Invalid API key"}})
        if self.path.endswith("/models"):
            if self.path.startswith("/api/v1"):  # Photon Tap's catalog
                return self._send(200, {"object": "list", "data": [
                    {"id": "photontap/echo", "name": "Echo"},
                    {"id": "anthropic/claude-sonnet-4-5"},
                ]})
            if self.path.startswith("/inkling/"):  # a host that serves Inkling 2 next to other models
                return self._send(200, {"object": "list", "data": [
                    {"id": "thinkingmachines/Inkling-2-Mini"},
                    {"id": "inkling-2-small"},
                    {"id": "inkling 1"},
                    {"id": "meta/llama-3-70b"},
                ]})
            return self._send(200, {"object": "list", "data": [{"id": i} for i in OPENAI_IDS]})
        self._send(404, {"error": {"message": "not found"}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        Stub.seen.append((self.path, dict(self.headers), body))
        if not self._auth_ok():
            return self._send(401, {"error": {"message": "Invalid API key"}})
        if body.get("model") in ("photontap/missing", "gpt-missing"):
            return self._send(404, {"error": {"message": f"unknown model {body['model']}"}})
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")
            return
        self._send(200, {"id": "x", "model": body["model"], "choices": [{"message": {"role": "assistant", "content": "hi"}}]})


class UpstreamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.root = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.photon = upstream.Config("photon-tap/", "Photon Tap", cls.root + "/api/v1", KEY)
        cls.inkling = upstream.Config("inkling/", "Inkling 2", cls.root + "/inkling/v1", KEY, only=upstream.INKLING_2)
        cls.openai = upstream.Config("openai/", "OpenAI", cls.root + "/v1", KEY, chat_only=True)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        upstream._list_cache.clear()
        Stub.seen.clear()

    # --- configuration

    def test_nothing_configured(self):
        self.assertEqual(upstream.configs_from_env({}), [])

    def test_openai_alone_uses_the_default_base(self):
        cfgs = upstream.configs_from_env({"OPENAI_API_KEY": KEY})
        self.assertEqual([c.label for c in cfgs], ["OpenAI"])
        self.assertEqual(cfgs[0].base_url, "https://api.openai.com/v1")
        self.assertTrue(cfgs[0].chat_only)

    def test_openai_base_can_be_overridden(self):
        cfgs = upstream.configs_from_env({"OPENAI_API_KEY": KEY, "OPENAI_BASE_URL": "https://example.test/v1/"})
        self.assertEqual(cfgs[0].base_url, "https://example.test/v1")

    def test_photon_alone(self):
        cfgs = upstream.configs_from_env({"PHOTON_TAP_BASE_URL": "https://x/api/v1/", "PHOTON_TAP_API_KEY": f" {KEY} "})
        self.assertEqual(cfgs, [upstream.Config("photon-tap/", "Photon Tap", "https://x/api/v1", KEY)])

    def test_both_can_be_on_together(self):
        env = {"PHOTON_TAP_BASE_URL": "http://127.0.0.1:8090/api/v1", "PHOTON_TAP_API_KEY": KEY, "OPENAI_API_KEY": KEY}
        self.assertEqual([c.prefix for c in upstream.configs_from_env(env)], ["photon-tap/", "openai/"])

    def test_partial_or_invalid_settings_are_off(self):
        self.assertEqual(upstream.configs_from_env({"PHOTON_TAP_BASE_URL": "http://x/api/v1"}), [])
        self.assertEqual(upstream.configs_from_env({"PHOTON_TAP_API_KEY": KEY}), [])
        self.assertEqual(upstream.configs_from_env({"PHOTON_TAP_BASE_URL": "ftp://x", "PHOTON_TAP_API_KEY": KEY}), [])
        self.assertEqual(upstream.configs_from_env({"OPENAI_API_KEY": KEY, "OPENAI_BASE_URL": "not-a-url"}), [])

    def test_routing_by_prefix(self):
        cfgs = [self.photon, self.openai]
        self.assertIs(upstream.config_for_model(cfgs, "photon-tap/photontap/echo"), self.photon)
        self.assertIs(upstream.config_for_model(cfgs, "openai/gpt-4o"), self.openai)
        self.assertIsNone(upstream.config_for_model(cfgs, "qwen2.5-0.5b-instruct"))
        self.assertIsNone(upstream.config_for_model(cfgs, None))

    # --- model lists

    def test_photon_lists_everything_with_its_prefix(self):
        models = upstream.list_models(self.photon)
        self.assertEqual([m["id"] for m in models], ["photon-tap/anthropic/claude-sonnet-4-5", "photon-tap/photontap/echo"])
        echo = next(m for m in models if m["id"].endswith("echo"))
        self.assertEqual(echo["name"], "Echo")
        self.assertEqual(echo["owned_by"], "Photon Tap")

    def test_openai_lists_only_chat_models(self):
        models = upstream.list_models(self.openai)
        self.assertEqual([m["id"] for m in models], ["openai/gpt-4o", "openai/o3-mini"])

    # --- requests

    def test_chat_strips_prefix_and_sends_the_key(self):
        out = upstream.chat(self.photon, {"model": "photon-tap/photontap/echo", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(out["choices"][0]["message"]["content"], "hi")
        _, headers, sent = Stub.seen[-1]
        self.assertEqual(sent["model"], "photontap/echo")
        self.assertEqual(sent["stream"], False)
        self.assertEqual(headers["Authorization"], f"Bearer {KEY}")

    def test_openai_chat_sends_the_bare_model_name(self):
        upstream.chat(self.openai, {"model": "openai/gpt-4o", "messages": []})
        _, _, sent = Stub.seen[-1]
        self.assertEqual(sent["model"], "gpt-4o")

    def test_stream_passes_lines_through(self):
        lines = list(upstream.chat_stream(self.openai, {"model": "openai/gpt-4o", "messages": [], "stream": True}))
        self.assertIn(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n', lines)
        self.assertIn(b"data: [DONE]\n", lines)

    def test_bad_key_is_an_error_with_the_upstream_message(self):
        bad = upstream.Config("openai/", "OpenAI", self.openai.base_url, "sk-wrong")
        with self.assertRaises(upstream.UpstreamError) as ctx:
            upstream.chat(bad, {"model": "openai/gpt-4o", "messages": []})
        self.assertEqual(ctx.exception.status, 401)
        self.assertEqual(ctx.exception.message, "Invalid API key")

    def test_stream_errors_are_raised_before_streaming(self):
        with self.assertRaises(upstream.UpstreamError) as ctx:
            upstream.chat_stream(self.openai, {"model": "openai/gpt-missing", "messages": [], "stream": True})
        self.assertEqual(ctx.exception.status, 404)

    def test_inkling_lists_only_inkling_2_models(self):
        models = upstream.list_models(self.inkling)
        self.assertEqual([m["id"] for m in models], [
            "inkling/inkling-2-small",
            "inkling/thinkingmachines/Inkling-2-Mini",
        ])
        self.assertEqual(models[0]["owned_by"], "Inkling 2")

    def test_inkling_streams_with_the_bare_model_name(self):
        lines = list(upstream.chat_stream(self.inkling, {
            "model": "inkling/thinkingmachines/Inkling-2-Mini", "messages": [], "stream": True,
        }))
        self.assertIn(b"data: [DONE]\n", lines)
        _, headers, sent = Stub.seen[-1]
        self.assertEqual(sent["model"], "thinkingmachines/Inkling-2-Mini")
        self.assertEqual(sent["stream"], True)
        self.assertEqual(headers["Authorization"], f"Bearer {KEY}")

    def test_inkling_config_from_env(self):
        env = {"INKLING_BASE_URL": "https://host.test/v1/", "INKLING_API_KEY": f" {KEY} "}
        cfgs = upstream.configs_from_env(env)
        self.assertEqual([c.prefix for c in cfgs], ["inkling/"])
        self.assertEqual(cfgs[0].base_url, "https://host.test/v1")
        self.assertIs(upstream.config_for_model(cfgs, "inkling/inkling-2-small"), cfgs[0])

    def test_inkling_partial_or_invalid_settings_are_off(self):
        self.assertEqual(upstream.configs_from_env({"INKLING_BASE_URL": "https://host.test/v1"}), [])
        self.assertEqual(upstream.configs_from_env({"INKLING_API_KEY": KEY}), [])
        self.assertEqual(upstream.configs_from_env({"INKLING_BASE_URL": "host.test", "INKLING_API_KEY": KEY}), [])

    def test_unreachable_is_a_502(self):
        dead = upstream.Config("openai/", "OpenAI", "http://127.0.0.1:9/v1", KEY, chat_only=True)
        with self.assertRaises(upstream.UpstreamError) as ctx:
            upstream.list_models(dead)
        self.assertEqual(ctx.exception.status, 502)


if __name__ == "__main__":
    unittest.main()
