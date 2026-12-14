"""Record the requested experiment grid independently of any reusable model outputs."""

import json
import os
import platform
import subprocess
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

from epidemic_contact.config import PROJECT_ROOT, RUNS_DIR


def _revision() -> dict | None:
    # A wheel can be launched inside an unrelated Git checkout.
    if not (PROJECT_ROOT / ".git").exists():
        return None
    if not Path(__file__).resolve().is_relative_to(PROJECT_ROOT / "src" / "epidemic_contact"):
        return None

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args], cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()

    try:
        return {"commit": git("rev-parse", "HEAD"),
                "tracked_changes": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.SubprocessError):
        return None


def _versions() -> dict:
    versions = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "networkit",
                    "lightgbm", "torch", "torch-geometric"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


@contextmanager
def record_run(plan, steps, args):
    """Keep a distinct record for each launch, even for failed or repeated runs."""
    start = datetime.now(timezone.utc)
    directory = RUNS_DIR / "causal" / "manifests"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{start:%Y%m%dT%H%M%SZ}-{uuid4().hex[:12]}.json"
    record = {
        "started_utc": start.isoformat(),
        "status": "running",
        "git": _revision(),
        "versions": _versions(),
        "data_version": os.getenv("SAMOVAR_DATA_VERSION"),
        "options": {**vars(args), "config": args.config.name if args.config else None},
        "plan": asdict(plan),
        "experiment_keys": [spec.key() for spec in plan.specs],
        "stages": steps,
    }

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    save()
    print(f"  Run manifest: {path}", flush=True)
    try:
        yield
    except BaseException as exc:
        record.update(status="failed", error_type=type(exc).__name__)
        raise
    else:
        record["status"] = "completed"
    finally:
        record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
