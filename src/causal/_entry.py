"""Launch a package command from a source checkout, including its child processes."""

import os
import runpy
import sys
from pathlib import Path


def run(command: str) -> None:
    src = str(Path(__file__).resolve().parents[1])
    sys.path.insert(0, src)
    if command == "run_all":
        existing = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = src + (os.pathsep + existing if existing else "")
    runpy.run_module(f"epidemic_contact.causal.{command}", run_name="__main__")
