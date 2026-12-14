#!/usr/bin/env python3
"""
Option Architect v2.0 — Unified Workstation Launcher (`start.py`).

Automatically installs/builds the React + TypeScript 60 FPS frontend if needed,
then launches the FastAPI + DXLink + SQLite server on http://127.0.0.1:8000.

Usage:
  python start.py              # Build frontend if missing & start workstation on :8000
  python start.py --rebuild    # Force fresh frontend production build before starting
  python start.py --port 8080  # Custom port
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "frontend"
DIST_INDEX = FRONTEND_DIR / "dist" / "index.html"


def ensure_frontend_built(force_rebuild: bool = False) -> None:
    if DIST_INDEX.is_file() and not force_rebuild:
        return

    npm_bin = shutil.which("npm")
    if not npm_bin:
        print(
            "[WARN] `npm` not found on PATH; skipping frontend build. API will still run.",
            file=sys.stderr,
        )
        return

    if not (FRONTEND_DIR / "node_modules").is_dir():
        print("[Option Architect] Installing frontend dependencies...")
        subprocess.run([npm_bin, "install"], cwd=str(FRONTEND_DIR), check=True)

    print("[Option Architect] Building 60 FPS TypeScript Payoff Lab bundle...")
    subprocess.run([npm_bin, "run", "build"], cwd=str(FRONTEND_DIR), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Option Architect v2.0 Workstation Launcher")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--rebuild", action="store_true", help="Force frontend rebuild")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload")
    args = parser.parse_args()

    ensure_frontend_built(force_rebuild=args.rebuild)
    print(f"\nOption Architect v2.0 Workstation ready -> http://{args.host}:{args.port}\n")
    uvicorn.run("backend.main:app", host=args.host, port=args.port, reload=args.reload, loop="asyncio")


if __name__ == "__main__":
    main()
