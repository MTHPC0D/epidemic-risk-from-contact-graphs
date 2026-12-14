# Summarize computational cost for the causal protocol (P12).
#
# Aggregate measurements saved by each stage without rerunning the profiler.
#   snapshot.py  → loading, filtering and feature extraction (build_seconds)
#   tdlg.py      → sparse adjacency, eigsh, pooling, nnz, peak RAM and disk usage
#   train.py     → alignment, training, inference and peak GPU memory
#
# Usage
#   uv run python -m epidemic_contact.causal.runtime
#   uv run python -m epidemic_contact.causal.runtime --spec G5_H7_dmin900_sig7200_k16_full_deg500

import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np

from epidemic_contact.causal.results import read_result
from epidemic_contact.config import RUNS_DIR

CAUSAL = RUNS_DIR / "causal"


def hardware() -> dict:
    def _sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except Exception:
            return "?"

    import torch
    return {
        "cpu":        _sh("lscpu | grep 'Model name' | head -1 | cut -d: -f2 | xargs"),
        "cpu_threads": _sh("nproc"),
        "ram_total_gb": _sh("free -g | awk 'NR==2{print $2}'"),
        "gpu":        (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        "gpu_vram_gb": (round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
                        if torch.cuda.is_available() else None),
        "python":     platform.python_version(),
        "torch":      torch.__version__,
        "scipy":      __import__("scipy").__version__,
        "numpy":      np.__version__,
    }


def snapshot_costs() -> list[dict]:
    out = []
    for p in sorted((CAUSAL / "snapshots").glob("*/T*/meta.json")):
        m = read_result(p)
        out.append({
            "config":    p.parent.parent.name,
            "T":         m["T_date"],
            "n_contacts": m["n_contacts_win"],
            "n_users":   m["n_users"],
            "n_pairs":   m["n_pairs"],
            "seconds":   round(m.get("build_seconds", 0), 1),
        })
    return out


def tdlg_costs() -> list[dict]:
    out = []
    for p in sorted((CAUSAL / "tdlg").glob("*/T*/meta.json")):
        m = read_result(p)
        out.append({
            "config":     m["key"],
            "T":          m["T"],
            "tdlg_nodes": m["n_tdlg_nodes"],
            "tdlg_nnz":   m["n_tdlg_nnz"],
            "density":    m["density"],
            "adjacency_s": m["adjacency_seconds"],
            "eigsh_s":    m["eigsh_seconds"],
            "pooling_s":  m.get("pooling_seconds"),
            "peak_rss_gb": m.get("peak_rss_gb"),
            "disk_mb":  m.get("disk_mb"),
        })
    return out


def train_costs(spec_filter: str | None) -> list[dict]:
    out = []
    for p in sorted((CAUSAL / "experiments").glob("*/fold*/seed*/metrics.json")):
        m = read_result(p)
        if spec_filter and m["spec_key"] != spec_filter:
            continue
        t = m["timings"]
        out.append({
            "spec":       m["spec_key"],
            "fold":       m["fold"],
            "seed":       m["seed"],
            "loading_s": t["load_seconds"],
            "alignment_s": t.get("alignment_seconds"),
            "train_s":    t["train_seconds"],
            "inference_s": t["inference_seconds"],
            "peak_vram_gb": (m.get("memory") or {}).get("peak_vram_gb"),
            "peak_rss_gb":  (m.get("memory") or {}).get("peak_rss_gb"),
            "n_params":   m.get("n_params"),
        })
    return out


def _fmt(rows: list[dict], cols: list[tuple[str, str, int]]) -> None:
    print("  " + "".join(f"{h:>{w}}" for _, h, w in cols))
    for r in rows:
        line = ""
        for k, _, w in cols:
            v = r.get(k)
            if v is None:
                line += f"{'—':>{w}}"
            elif isinstance(v, float):
                line += f"{v:>{w}.4g}" if abs(v) < 1e-3 else f"{v:>{w}.1f}"
            elif isinstance(v, int):
                line += f"{v:>{w},}"
            else:
                line += f"{str(v)[:w-1]:>{w}}"
        print("  " + line)


def parse_args():
    p = argparse.ArgumentParser(description="Computational cost of the causal protocol (P12)")
    p.add_argument("--spec", type=str, default=None)
    p.add_argument("--out",  type=str, default=str(CAUSAL / "runtime.json"))
    return p.parse_args()


def main():
    args = parse_args()
    hw   = hardware()
    snaps, tdlgs, trains = snapshot_costs(), tdlg_costs(), train_costs(args.spec)

    print(f"\n{'='*72}\nHardware\n{'='*72}")
    for k, v in hw.items():
        print(f"  {k:<14}: {v}")

    if snaps:
        print(f"\n{'='*96}\n1–2. Loading, filtering and feature extraction per snapshot\n{'='*96}")
        _fmt(snaps, [("config", "config", 26), ("T", "T", 12),
                     ("n_contacts", "contacts", 13), ("n_users", "users", 10),
                     ("n_pairs", "pairs", 12), ("seconds", "s", 8)])

    if tdlgs:
        print(f"\n{'='*118}\n3–4. Sparse TDLG, eigsh and pooling per snapshot\n{'='*118}")
        _fmt(tdlgs, [("T", "T", 12), ("tdlg_nodes", "L(G) nodes", 13),
                     ("tdlg_nnz", "nnz", 14), ("density", "density", 11),
                     ("adjacency_s", "adj s", 9), ("eigsh_s", "eigsh s", 10),
                     ("pooling_s", "pool s", 9), ("peak_rss_gb", "RAM GB", 9),
                     ("disk_mb", "disk MB", 11)])
        tot = sum(t["adjacency_s"] + t["eigsh_s"] + (t["pooling_s"] or 0) for t in tdlgs)
        print(f"\n  Total TDLG time: {tot/3600:.2f} h across {len(tdlgs)} snapshots "
              f"— median eigsh time {np.median([t['eigsh_s'] for t in tdlgs])/60:.1f} min")

    if trains:
        print(f"\n{'='*104}\n5–9. Alignment, training and inference per run\n{'='*104}")
        _fmt(trains, [("spec", "spec", 34), ("fold", "F", 4), ("seed", "s", 4),
                      ("loading_s", "load s", 11), ("alignment_s", "align s", 10),
                      ("train_s", "train s", 10), ("inference_s", "infer s", 11),
                      ("peak_vram_gb", "VRAM GB", 10), ("peak_rss_gb", "RAM GB", 9)])
        tt = sum(t["train_s"] for t in trains)
        print(f"\n  Total training time: {tt/3600:.2f} h across {len(trains)} runs "
              f"— median {np.median([t['train_s'] for t in trains])/60:.1f} min")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"hardware": hw, "snapshots": snaps,
                               "tdlg": tdlgs, "training": trains},
                              indent=2, default=str))
    print(f"\n✓ {out}")


if __name__ == "__main__":
    main()
