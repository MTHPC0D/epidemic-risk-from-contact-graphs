# Tune sigma_t, emb_size and min_duration with Optuna.

import argparse
import json

import optuna

from epidemic_contact.config import OUTPUT_DIR
from epidemic_contact.config_loader import load_yaml
from epidemic_contact.legacy.gnn.build_graph import run as run_build_graph
from epidemic_contact.legacy.gnn.train import run as run_train
from epidemic_contact.legacy.tdlg.embed import run as run_embed

OPTUNA_DIR = OUTPUT_DIR / "optuna" / "tdlg"


def _embed_args(trial_name: str, cfg: dict, sigma_t: int, emb_size: int, min_duration: int):
    base = cfg["base"]
    return argparse.Namespace(
        config=None,
        experiment=trial_name,
        date_start=base["date_start"],
        date_end=base["date_end"],
        emb_size=emb_size,
        sigma_t=float(sigma_t),
        max_degree=base.get("max_degree", 500),
        sigmoid_threshold=base.get("sigmoid_threshold", 900.0),
        sigmoid_scale=base.get("sigmoid_scale", 300.0),
        min_duration=float(min_duration),
        train_ratio=base.get("train_ratio", 0.7),
        no_plot=True,
    )


def _graph_args(trial_name: str, cfg: dict, min_duration: int):
    base = cfg["base"]
    return argparse.Namespace(
        config=None,
        experiment=trial_name,
        date_start=base["date_start"],
        date_end=base["date_end"],
        sigmoid_threshold=base.get("sigmoid_threshold", 900.0),
        sigmoid_scale=base.get("sigmoid_scale", 300.0),
        min_duration=float(min_duration),
        bc_samples=base.get("bc_samples", 500),
        tdlg_run=trial_name,
    )


def _train_args(trial_name: str, cfg: dict):
    gnn  = cfg.get("gnn", {})
    base = cfg["base"]
    return argparse.Namespace(
        config=None,
        run=None,
        experiment=trial_name,
        graph_run=trial_name,
        hidden_dim=gnn.get("hidden_dim", 64),
        n_layers=gnn.get("n_layers", 2),
        conv_type=gnn.get("conv_type", "gcn"),
        dropout=gnn.get("dropout", 0.1),
        lr=gnn.get("lr", 1e-3),
        epochs=gnn.get("epochs", 50),
        batch_size=gnn.get("batch_size", 2048),
        train_ratio=base.get("train_ratio", 0.7),
        cv_folds=gnn.get("cv_folds", 4),
        patience=gnn.get("patience", 10),
        focal_gamma=0.0,
        warm_start=False,
        no_plot=True,
        cpu=False,
        n_heads=4,
        edge_dim=0,
        window_days=0,
        initial_train_days=14,
    )


def objective(trial: optuna.Trial, cfg: dict) -> float:
    ss    = cfg["search_space"]
    fixed = cfg.get("fixed", {})

    sigma_t = trial.suggest_int(
        "sigma_t", ss["sigma_t"]["low"], ss["sigma_t"]["high"],
        step=ss["sigma_t"]["step"],
    )

    if "emb_size" in ss:
        emb_size = trial.suggest_categorical("emb_size", ss["emb_size"]["choices"])
    else:
        emb_size = fixed.get("emb_size", 16)

    if "min_duration" in ss:
        min_duration = trial.suggest_int(
            "min_duration", ss["min_duration"]["low"], ss["min_duration"]["high"],
            step=ss["min_duration"]["step"],
        )
    else:
        min_duration = fixed.get("min_duration", 900)

    trial_name = f"optuna_trial_{trial.number:03d}"

    print(f"\n{'='*65}")
    print(f"Trial {trial.number:3d} — sigma_t={sigma_t}s ({sigma_t/3600:.1f}h)  "
          f"emb_size={emb_size}  min_duration={min_duration}s")
    print(f"{'='*65}")

    print("\n[1/3] TDLG embed ...")
    run_embed(_embed_args(trial_name, cfg, sigma_t, emb_size, min_duration))

    print("\n[2/3] build_graph ...")
    run_build_graph(_graph_args(trial_name, cfg, min_duration))

    print("\n[3/3] GNN train ...")
    mean_ap = run_train(_train_args(trial_name, cfg))

    print(f"\n✓ Trial {trial.number} complete — mean AP = {mean_ap:.6f}")
    return mean_ap


def parse_args():
    p = argparse.ArgumentParser(
        description="Tune TDLG hyperparameters with Optuna",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config",   type=str, default="configs/optuna/tdlg_search.yaml")
    p.add_argument("--n-trials", type=int, default=None,
                   help="Trial count (overrides optuna.n_trials in the configuration)")
    p.add_argument("--cpu",      action="store_true")
    return p.parse_args()


def main():
    args    = parse_args()
    cfg     = load_yaml(args.config)

    n_trials   = args.n_trials or cfg.get("optuna", {}).get("n_trials", 30)
    study_name = cfg.get("optuna", {}).get("study_name", "tdlg_search")

    study_dir = OPTUNA_DIR.parent / study_name
    study_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{study_dir / study_name}.db"

    print(f"\n{'='*65}")
    print("Optuna — TDLG optimization")
    print(f"  Study    : {study_name}")
    print(f"  Storage  : {storage}")
    print(f"  Trials   : {n_trials}")
    print("  Objective: maximize mean AP")
    print(f"{'='*65}\n")

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        storage=storage,
        load_if_exists=True,
    )

    study.optimize(
        lambda trial: objective(trial, cfg),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    best = study.best_trial
    print(f"\n{'='*65}")
    print(f"✓ Optimization complete — {len(study.trials)} trials")
    print(f"  Best trial: #{best.number}")
    print(f"  Mean AP:    {best.value:.6f}")
    print("  Parameters:")
    for k, v in best.params.items():
        print(f"    {k:20s} = {v}")

    result = {
        "best_trial":  best.number,
        "best_ap":     best.value,
        "best_params": best.params,
        "all_trials":  [
            {"number": t.number, "ap": t.value, "params": t.params}
            for t in study.trials
            if t.value is not None
        ],
    }
    out = study_dir / "best_params.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"\n✓ Saved results to {out}")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
