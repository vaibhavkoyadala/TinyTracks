"""Writes the OpenAPI specs for the two backend servers into renderer/openapi/.

  internal.json  the app's own API (/api/..., token-gated), used by the Menu
  openai.json    the OpenAI-compatible API (/v1/...), used by other apps

Run after changing a route: python/venv/bin/python python/scripts/export_openapi.py
python/tests/test_openapi.py fails when the committed files are out of date.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "renderer" / "openapi"


def specs() -> dict[str, dict]:
    # Importing the API builds its download manager and database. Point it at a scratch
    # directory so exporting never touches the real data.
    os.environ.setdefault("TINYTRACKS_DATA_DIR", tempfile.mkdtemp(prefix="tt-openapi-"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import api  # noqa: E402
    import openai_api  # noqa: E402

    # build_app only reads serving.store while building its middleware; the schema needs no serving.
    openai_app = openai_api.build_app(SimpleNamespace(store=None))
    return {"internal": api.app.openapi(), "openai": openai_app.openapi()}


def render(spec: dict) -> str:
    return json.dumps(spec, indent=2, sort_keys=True) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, spec in specs().items():
        (OUT / f"{name}.json").write_text(render(spec))
        print(f"wrote {OUT / (name + '.json')}")


if __name__ == "__main__":
    main()
