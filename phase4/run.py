"""Phase 4 CLI runner: Start local FastAPI + Tiny UI server (or Streamlit)."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from typing import List

import uvicorn


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 4 local FastAPI + Tiny UI server."
    )
    parser.add_argument(
        "--mode",
        choices=("api", "streamlit"),
        default="api",
        help="Run built-in FastAPI + HTML Tiny UI ('api') or Streamlit UI ('streamlit').",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)

    if args.mode == "streamlit":
        port = args.port or 8501
        ui_path = Path(__file__).resolve().parent / "ui.py"
        return subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(ui_path),
                "--server.address",
                args.host,
                "--server.port",
                str(port),
            ]
        )

    uvicorn.run("phase4.api:app", host=args.host, port=args.port or 8000, reload=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
