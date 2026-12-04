"""Convenience launcher delegating to nexus-vision/run.py from workspace root."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parent / "nexus-vision" / "run.py"
if not TARGET.is_file():
    raise FileNotFoundError(f"Expected service entrypoint at {TARGET}")

sys.argv[0] = str(TARGET)
runpy.run_path(str(TARGET), run_name="__main__")
