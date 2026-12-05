"""The bundled OpenAPI specs match the routes in the code. Regenerate with python/scripts/export_openapi.py.

Run with: python/venv/bin/python -m unittest discover -s python/tests -v
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import export_openapi  # noqa: E402

OUT = export_openapi.OUT


class OpenApiSpecTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generated = export_openapi.specs()

    def test_committed_specs_match_the_code(self):
        for name, spec in self.generated.items():
            with self.subTest(spec=name):
                committed = (OUT / f"{name}.json").read_text()
                self.assertEqual(committed, export_openapi.render(spec),
                                 f"renderer/openapi/{name}.json is stale: run python/scripts/export_openapi.py")

    def test_internal_api_has_no_load_route(self):
        paths = self.generated["internal"]["paths"]
        self.assertFalse([p for p in paths if p.endswith("/load")])
        self.assertIn("/api/models/{model_id}/play", paths)
        self.assertIn("/api/models/{model_id}/pause", paths)

    def test_openai_api_lists_the_compatible_routes(self):
        paths = self.generated["openai"]["paths"]
        for route in ("/v1/models", "/v1/chat/completions", "/v1/audio/transcriptions"):
            self.assertIn(route, paths)

    def test_specs_are_valid_json_with_info(self):
        for name in ("internal", "openai"):
            spec = json.loads((OUT / f"{name}.json").read_text())
            self.assertTrue(spec["info"]["title"])
            self.assertTrue(spec["openapi"].startswith("3."))


if __name__ == "__main__":
    unittest.main()
