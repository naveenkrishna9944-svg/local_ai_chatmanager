"""Friendly Web UI launcher for Gemma Notes Assistant.

    python -m assistant.ui
    python -m assistant.ui --model gemma3n:e2b --port 8000
"""
from __future__ import annotations

import argparse
import os
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from .api import create_app
from .llm import DEFAULT_MODEL
from .mcp_client import ROOT


def _open_when_ready(url: str) -> None:
    """Wait briefly for uvicorn to start listening, then open the browser."""
    health_url = f"{url}/health"
    for _ in range(40):
        try:
            with urllib.request.urlopen(health_url, timeout=0.5) as r:
                if r.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.15)


def main() -> None:
    import uvicorn

    p = argparse.ArgumentParser(description="Start the friendly Web UI for Gemma Notes Assistant.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--fresh", action="store_true", help="ignore the saved conversation")
    p.add_argument("--no-browser", action="store_true", help="do not automatically open a browser tab")
    args = p.parse_args()

    if args.host != "127.0.0.1" and not os.environ.get("ASSISTANT_TOKEN"):
        print("WARNING: listening beyond localhost without ASSISTANT_TOKEN - anyone on your network can use it.")

    browse_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{browse_host}:{args.port}"
    print(f"Gemma Notes Web UI -> {url}  (model: {args.model})")
    if not args.no_browser:
        threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()

    app = create_app(model=args.model, data_dir=Path(args.data_dir), fresh=args.fresh)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
