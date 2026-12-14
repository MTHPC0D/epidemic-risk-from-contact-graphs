"""Build the inputs required by a selection of temporal experiments and run them."""

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from epidemic_contact.causal.registry import GROUPS, required_tdlg_configs, resolve
from epidemic_contact.causal.spec import (
    CUTOFF_DATES,
    FOLDS,
    HORIZON_MAIN,
    OBS_DAYS,
    TDLG_DEFAULTS,
    Spec,
    embedding_path,
    snapshot_path,
)


@dataclass
class Plan:
    specs: list[Spec]
    folds: list[int]  # One-based in the CLI and saved directories.
    cutoffs: list[str]
    durations: list[float]
    embeddings: list[dict]
    exposure_horizons: list[int]


def make_plan(args: argparse.Namespace) -> Plan:
    """Resolve the same experiment grid for the preview and the actual run."""
    groups = [name for name in args.groups if name.upper() != "P2"]
    specs = resolve(groups) if groups else []
    folds = args.folds or list(range(1, len(FOLDS) + 1))
    durations = {s.d_min for s in specs}
    horizons = []
    if any(name.upper() in ("P2", "ALL") for name in args.groups):
        horizons = sorted({s.horizon for s in specs} or {HORIZON_MAIN})
        durations.add(TDLG_DEFAULTS["d_min"])

    # P2 uses validation and test snapshots only. Shared dates are built once.
    dates = set()
    for fold in folds:
        indices = FOLDS[fold - 1]
        dates.update(CUTOFF_DATES[i] for i in (indices if specs else indices[1:]))

    embeddings = required_tdlg_configs(specs)
    for cfg in embeddings:
        required = cfg["k_max_needed"]
        cfg["k_max"] = args.k_max if args.k_max_force else required
        if cfg["k_max"] < required:
            raise SystemExit(f"{cfg['key']} requires at least {required} embedding dimensions.")
    return Plan(specs, folds, sorted(dates), sorted(durations), embeddings, horizons)


def stage_commands(plan: Plan, args: argparse.Namespace) -> list[list[str]]:
    """Inspect saved inputs and construct commands without writing any files."""
    steps = []
    print(f"\nPlan — groups {', '.join(args.groups)}")
    print(f"  cutoffs: {', '.join(plan.cutoffs)}")
    missing = [
        (d, date) for d in plan.durations for date in plan.cutoffs
        if not (snapshot_path(d, OBS_DAYS, date) / "snapshot.npz").is_file()
    ]
    n_dates = len(plan.cutoffs)
    print(f"  required snapshots: {len(plan.durations) * n_dates}  (missing: {len(missing)})")
    if missing and not args.skip_build:
        # The builder skips completed combinations and reads the contact table once.
        steps.append(["snapshot", "--d-min", *[str(int(d)) for d in plan.durations],
                      "--obs-days", str(OBS_DAYS), "--bc-samples", str(args.bc_samples),
                      "--cutoffs", *plan.cutoffs])

    print(f"  TDLG configurations: {len(plan.embeddings)} × {n_dates} snapshots")
    for cfg in plan.embeddings:
        key = cfg["key"]
        dates = [d for d in plan.cutoffs if not (embedding_path(key, d) / "emb.npz").is_file()]
        print(f"      {key}  — {len(dates)} to build (k_max={cfg['k_max']})")
        if dates and not args.skip_build:
            steps.append([
                "tdlg", "--d-min", str(int(cfg["d_min"])), "--obs-days", str(cfg["obs_days"]),
                "--sigma", str(int(cfg["sigma"])), "--variant", cfg["variant"],
                "--max-degree", str(cfg["max_degree"]), "--normalize", cfg["normalize"],
                "--k-max", str(cfg["k_max"]), "--tol", str(args.tol), "--cutoffs", *dates,
            ])

    counts = [(len(plan.specs), "spec"), (len(plan.folds), "fold"), (len(args.seeds), "seed")]
    grid = " × ".join(f"{n} {label}{'s' if n != 1 else ''}" for n, label in counts)
    print(f"  GNN/baseline runs: {grid} = {len(plan.specs) * len(plan.folds) * len(args.seeds)}")
    for horizon in plan.exposure_horizons:
        print(f"  P2 exposure baseline: H={horizon}, folds={plan.folds}")
        steps.append(["baselines", "--horizon", str(horizon),
                      "--d-min", str(int(TDLG_DEFAULTS["d_min"])),
                      "--folds", *map(str, plan.folds)])
    return steps


def execute(plan: Plan, steps: list[list[str]], args: argparse.Namespace) -> None:
    for stage, *options in steps:
        cmd = [sys.executable, "-m", f"epidemic_contact.causal.{stage}", *options]
        print(f"\n$ {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    if plan.specs:
        import torch

        from epidemic_contact.causal.train import run_spec

        device = torch.device("cuda" if not args.cpu and torch.cuda.is_available() else "cpu")
        print(f"\nExperiments — device={device}")
        indices = [f - 1 for f in plan.folds]
        for spec in plan.specs:
            run_spec(spec, args.seeds, device, indices, args.force)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Plan and run temporal prediction experiments")
    p.add_argument("--config", type=Path,
                   help="YAML experiment grid. Explicit groups, folds and seeds take precedence.")
    p.add_argument("--groups", nargs="+",
                   help=f"Select from {', '.join(GROUPS)}, P2, ALL or experiment keys")
    p.add_argument("--seeds", type=int, nargs="+", help="Training seeds (default: 0 through 4)")
    p.add_argument("--folds", type=int, nargs="+", choices=range(1, len(FOLDS) + 1),
                   help="One-based fold numbers (default: all)")
    p.add_argument("--bc-samples", type=int, default=500)
    p.add_argument("--k-max", type=int, default=32)
    p.add_argument("--k-max-force", action="store_true",
                   help="Use --k-max for every configuration instead of the required dimensions")
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--plan", action="store_true", help="Preview the plan without starting jobs")
    p.add_argument("--skip-build", action="store_true", help="Reuse snapshots and embeddings")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--force", action="store_true", help="Repeat completed training jobs")
    args = p.parse_args(argv)
    grid = {}
    if args.config:
        try:
            from epidemic_contact.config_loader import load_grid
        except ModuleNotFoundError as exc:
            p.error(f"{exc}. Install the test or training environment to use --config.")
        try:
            grid = load_grid(args.config)
        except (ValueError, OSError) as exc:
            p.error(str(exc))
    args.groups = args.groups or grid.get("groups", ["P1"])
    args.seeds = args.seeds or grid.get("seeds", [0, 1, 2, 3, 4])
    args.folds = args.folds or grid.get("folds")
    if args.folds and not all(1 <= f <= len(FOLDS) for f in args.folds):
        p.error(f"Fold numbers must be between 1 and {len(FOLDS)}.")
    if args.folds and len(set(args.folds)) != len(args.folds):
        p.error("Specify each fold once.")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        p.error("Specify distinct nonnegative seeds.")
    return args


def main():
    args = parse_args()
    plan = make_plan(args)
    steps = stage_commands(plan, args)
    if args.plan:
        print("\n(--plan: no jobs started)")
        return

    from epidemic_contact.causal.provenance import record_run

    start = time.perf_counter()
    with record_run(plan, steps, args):
        execute(plan, steps, args)
    print(f"\n✓ Finished in {(time.perf_counter()-start)/3600:.2f} h")
    print("  → uv run python -m epidemic_contact.causal.report")


if __name__ == "__main__":
    main()
