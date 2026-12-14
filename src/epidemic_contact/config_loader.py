# Load YAML experiment configurations.

from pathlib import Path

import yaml


def load_yaml(config_path: str | Path) -> dict:
    path = Path(config_path)
    if not path.is_file():
        message = f"YAML configuration file not found: {path}"
        if Path("configs").is_dir():
            message += "\nAvailable configurations under configs/:\n"
            message += "\n".join(f"  {p}" for p in sorted(Path("configs").glob("**/*.yaml")))
        raise FileNotFoundError(message)
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_grid(path: Path) -> dict:
    """Read the temporal launcher's selection without flattening legacy YAML files."""
    try:
        grid = load_yaml(path)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(grid, dict) or "groups" not in grid:
        raise ValueError("An experiment grid must specify groups.")
    fields = {"groups": str, "folds": int, "seeds": int}
    for key, items in grid.items():
        if key not in fields:
            raise ValueError(f"Unknown grid option: {key!r}")
        # YAML booleans are subclasses of int in Python. Reject them as fold or seed IDs.
        if not isinstance(items, list) or not items or any(type(i) is not fields[key] for i in items):
            raise ValueError(f"{key} must be a nonempty list of {fields[key].__name__} values.")
    return grid


def flatten_config(cfg: dict) -> dict:
    flat = {}
    for key, val in cfg.items():
        if isinstance(val, dict):
            flat.update(val)
        else:
            flat[key] = val
    return flat


def apply_yaml_defaults(parser, config_path: str) -> None:
    cfg = load_yaml(config_path)
    flat = flatten_config(cfg)
    parser.set_defaults(**flat)


def save_run_config(cfg: dict, run_dir: Path) -> None:
    out = run_dir / "config.yaml"
    with open(out, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
