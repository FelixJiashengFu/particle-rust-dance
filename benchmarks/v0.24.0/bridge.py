"""Keep the frame pipe separate from third-party native diagnostics."""

import io
import os
import runpy
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "module"))
out = os.dup(1)
os.dup2(2, 1)
sys.stdout = io.TextIOWrapper(open(out, "wb", buffering=0), encoding="utf-8", write_through=True)
runpy.run_path(str(root / "worker.py"), run_name="__main__")
