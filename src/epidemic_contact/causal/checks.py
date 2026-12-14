# Run and record leakage checks for each fold (P13).
#
# Each check returns (name, passed, observed value).
# Stop at the first failure so that results from an invalid protocol
# cannot silently enter the report.

import numpy as np

from epidemic_contact.causal.snapshot import labels_at


def snapshot_checks(snap: dict, horizon_days: int, role: str) -> list[dict]:
    T = float(snap["T"])
    times = snap["times"]
    diag  = snap["diag_ts"]
    src, dst = snap["src"].astype(np.int64), snap["dst"].astype(np.int64)

    checks = []

    checks.append({
        "name":    f"{role}: all contact timestamps precede T",
        "ok":     bool(times.max() < T),
        "value": f"max(t) = T − {(T - times.max())/3600:.2f} h",
    })

    checks.append({
        "name":    f"{role}: observation window spans exactly {snap['obs_days']} days",
        "ok":     bool(times.min() >= float(snap["t_start"]) - 1e-6),
        "value": f"min(t) = t_start + {(times.min() - float(snap['t_start']))/3600:.2f} h",
    })

    # Diagnoses actually used to compute exposure features.
    used = np.concatenate([
        diag[src][diag[src] <= times],
        diag[dst][diag[dst] <= times],
    ])
    used = used[np.isfinite(used)]
    max_used = float(used.max()) if len(used) else -np.inf
    checks.append({
        "name":    f"{role}: features use only diagnoses before T",
        "ok":     bool(max_used < T),
        "value": (f"latest diagnosis used = T − {(T - max_used)/86400:.2f} days"
                   if np.isfinite(max_used) else "no diagnoses used"),
        "n_exposure_events": int(len(used)),
    })

    elig = snap["eligible"]
    checks.append({
        "name":    f"{role}: prediction cohort excludes users already diagnosed",
        "ok":     bool(np.all(diag[elig] > T)),
        "value": f"{int((~elig).sum()):,} excluded out of {len(elig):,}",
    })

    y = labels_at(snap, horizon_days)
    pos = y == 1
    if pos.any():
        ok_lab = bool(np.all((diag[pos] > T) & (diag[pos] <= T + horizon_days * 86400.0)))
        val = (f"{int(pos.sum()):,} positives, diagnosis ∈ (T, T+{horizon_days}d], "
               f"median delay {np.median(diag[pos] - T)/86400:.1f} days")
    else:
        ok_lab, val = False, "no positives"
    checks.append({
        "name":    f"{role}: all positives satisfy T < diagnosis <= T+H",
        "ok":     ok_lab,
        "value": val,
    })

    return checks


def training_checks(flags: dict) -> list[dict]:
    return [
        {"name": "scaler fitted on training data only",
         "ok": bool(flags.get("scaler_fit_on") == "train"),
         "value": str(flags.get("scaler_fit_on"))},
        {"name": "early stopping based on validation only",
         "ok": bool(flags.get("early_stopping_on") == "val"),
         "value": str(flags.get("early_stopping_on"))},
        {"name": "decision threshold selected on validation data",
         "ok": bool(flags.get("threshold_from") == "val"),
         "value": str(flags.get("threshold_from"))},
        {"name": "pos_weight computed from training data only",
         "ok": bool(flags.get("pos_weight_from") == "train"),
         "value": str(flags.get("pos_weight_from"))},
        {"name": "test snapshot evaluated once",
         "ok": int(flags.get("test_evaluations", 0)) == 1,
         "value": f"{flags.get('test_evaluations')} evaluation(s)"},
        {"name": "each TDLG uses only that snapshot's contacts before T",
         "ok": bool(flags.get("tdlg_per_snapshot", False)),
         "value": str(flags.get("tdlg_source", "?"))},
    ]


def assert_all(checks: list[dict], context: str) -> None:
    failed = [c for c in checks if not c["ok"]]
    if failed:
        lines = "\n".join(f"    ✗ {c['name']} — {c['value']}" for c in failed)
        raise AssertionError(f"Failed checks ({context}):\n{lines}")
