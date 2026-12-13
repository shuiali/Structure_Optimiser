#!/usr/bin/env python3
"""
Entrypoint compatibility wrapper for Option Architect v2.0.
Supports both `python main.py`, `python start.py`, and `uvicorn main:app`.
"""

from backend.main import app  # noqa: F401
from start import main

if __name__ == "__main__":
    main()
