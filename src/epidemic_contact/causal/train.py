# Training and evaluation for the causal protocol (P0/P1/P10/P13).
#
# Each run is identified by its experiment specification, fold and seed.
#   train  = snapshot T_train, val = snapshot T_val, test = snapshot T_test
#   Fit the scaler and class weights on training data.
#   Use validation for early stopping and threshold selection.
#   Evaluate the test snapshot once at the end.
#
# Save individual labels and scores (y_true, y_score) so that bootstrap
# intervals, paired ΔAP, precision–recall curves and top-k metrics
# can be computed without retraining.

import argparse
import json
import time
from dataclasses import asdict

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

from epidemic_contact.causal.align import align_fold
from epidemic_contact.causal.checks import assert_all, snapshot_checks, training_checks
from epidemic_contact.causal.metrics import best_threshold, compute_metrics, topk_table
from epidemic_contact.causal.protocol import CUTOFFS
from epidemic_contact.causal.results import read_result
from epidemic_contact.causal.snapshot import FEATURE_IDX_6, labels_at, load_snapshot
from epidemic_contact.causal.spec import CUTOFF_DATES, FOLDS, Spec
from epidemic_contact.causal.tdlg import load_embeddings
from epidemic_contact.config import RUNS_DIR
from epidemic_contact.models.gnn import InfectionGNN

EXP_DIR = RUNS_DIR / "causal" / "experiments"
ROLES = ("train", "val", "test")


# Assemble features

def assemble_features(spec: Spec, snaps: dict, embs: dict | None,
                      seed: int) -> dict[str, np.ndarray]:
    out = {}
    for role in ROLES:
        blocks = []
        for block in spec.inputs:
            if block == "manual11":
                blocks.append(snaps[role]["feats_raw"])
            elif block == "manual6":
                blocks.append(snaps[role]["feats_raw"][:, list(FEATURE_IDX_6)])
            elif block == "tdlg":
                blocks.append(embs[role])
            elif block == "tdlg_shuffled":
                rng  = np.random.default_rng(seed + 9973)
                perm = rng.permutation(embs[role].shape[0])
                blocks.append(embs[role][perm])
            else:
                raise ValueError(f"unknown input block: {block!r}")
        out[role] = np.concatenate(blocks, axis=1).astype(np.float32)
    return out


def load_fold(spec: Spec, fold_idx: int, seed: int) -> tuple[dict, dict, dict, dict]:
    i_tr, i_va, i_te = FOLDS[fold_idx]
    snaps = {
        "train": load_snapshot(spec.d_min, spec.obs_days, CUTOFFS[i_tr]),
        "val":   load_snapshot(spec.d_min, spec.obs_days, CUTOFFS[i_va]),
        "test":  load_snapshot(spec.d_min, spec.obs_days, CUTOFFS[i_te]),
    }
    align_info = {}
    embs = None
    t_align = 0.0
    if spec.needs_tdlg():
        key = spec.tdlg_key()
        raw = {}
        for role, i in zip(ROLES, (i_tr, i_va, i_te)):
            Z, users = load_embeddings(key, CUTOFFS[i], spec.k)
            raw[role] = (Z, users)
        t0 = time.perf_counter()
        if spec.align:
            embs, align_info = align_fold(raw, reference="train")
        else:
            embs = {r: raw[r][0] for r in ROLES}
            align_info = {r: {"aligned": False, "reason": "disabled for diagnostics"}
                          for r in ROLES}
        t_align = time.perf_counter() - t0
    align_info["_alignment_seconds"] = round(t_align, 2)

    X = assemble_features(spec, snaps, embs, seed)
    y = {r: labels_at(snaps[r], spec.horizon) for r in ROLES}

    scaler = StandardScaler()
    scaler.fit(X["train"][snaps["train"]["eligible"]])
    X = {r: scaler.transform(X[r]).astype(np.float32) for r in ROLES}

    return snaps, X, y, align_info


def to_pyg(snap: dict, x: np.ndarray, y: np.ndarray) -> Data:
    ei = torch.from_numpy(snap["edge_index"].astype(np.int64))
    return Data(
        x=torch.from_numpy(x),
        edge_index=ei,
        edge_attr=torch.from_numpy(snap["edge_attr"]),
        y=torch.from_numpy(y).float(),
        num_nodes=len(snap["users"]),
    )


# Evaluation

@torch.no_grad()
def full_forward(model: InfectionGNN, data: Data, device: torch.device) -> np.ndarray:
    model.eval()
    try:
        m = model.to(device)
        d = data.to(device)
        logits = m(d.x, d.edge_index, None)
        out = torch.sigmoid(logits).cpu().numpy()
        data.to("cpu")
        return out
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        data.to("cpu")
        m = model.to("cpu")
        return torch.sigmoid(m(data.x, data.edge_index, None)).numpy()


# ---------------------------------------------------------------- GNN

def run_gnn(spec: Spec, fold_idx: int, seed: int, snaps: dict, X: dict,
            Y: dict, device: torch.device) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    data = {r: to_pyg(snaps[r], X[r], Y[r]) for r in ROLES}

    y_tr = Y["train"][snaps["train"]["eligible"]]
    n_pos = int(y_tr.sum())
    n_neg = len(y_tr) - n_pos

    # Select seed nodes for training. Subsample negatives only during training.
    # Validation and testing use the entire eligible population.
    seed_mask = snaps["train"]["eligible"].copy()
    if spec.neg_per_pos > 0:
        pos_idx = np.flatnonzero(seed_mask & (Y["train"] == 1))
        neg_idx = np.flatnonzero(seed_mask & (Y["train"] == 0))
        n_keep  = min(len(neg_idx), spec.neg_per_pos * max(len(pos_idx), 1))
        keep    = np.random.default_rng(seed).choice(neg_idx, size=n_keep, replace=False)
        seed_mask = np.zeros_like(seed_mask)
        seed_mask[pos_idx] = True
        seed_mask[keep] = True
        n_neg = n_keep
        print(f"      training nodes: {len(pos_idx):,} positives + "
              f"{n_keep:,} negatives (out of {len(neg_idx):,})", flush=True)

    pos_weight = torch.tensor(n_neg / max(n_pos, 1), dtype=torch.float32)
    seeds_t = torch.from_numpy(seed_mask)

    model = InfectionGNN(
        in_channels=X["train"].shape[1], hidden_dim=spec.hidden_dim,
        n_layers=spec.n_layers, conv_type=spec.model, dropout=spec.dropout,
        bidir=True,
    ).to(device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=spec.lr)

    mode = "full_batch" if spec.full_batch else "minibatch"
    loader = None
    if not spec.full_batch:
        loader = NeighborLoader(
            data["train"], num_neighbors=[15, 10], batch_size=spec.batch_size,
            input_nodes=seeds_t, shuffle=True,
            num_workers=spec.num_workers,
            persistent_workers=spec.num_workers > 0,
        )

    def _train_epoch_minibatch() -> float:
        tot, nb = 0.0, 0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, None)
            loss = criterion(logits[:batch.batch_size],
                             batch.y[:batch.batch_size].float())
            loss.backward()
            optimizer.step()
            tot += loss.item(); nb += 1
        return tot / max(nb, 1)

    def _train_epoch_full(d, mask) -> float:
        optimizer.zero_grad()
        logits = model(d.x, d.edge_index, None)
        loss = criterion(logits[mask], d.y[mask])
        loss.backward()
        optimizer.step()
        return float(loss.item())

    d_train = mask_train = None
    if spec.full_batch:
        try:
            d_train = data["train"].to(device)
            mask_train = seeds_t.to(device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            data["train"].to("cpu")
            mode = "minibatch (out of memory while loading)"
            spec.full_batch = False
            loader = NeighborLoader(
                data["train"], num_neighbors=[15, 10], batch_size=spec.batch_size,
                input_nodes=seeds_t, shuffle=True,
                num_workers=spec.num_workers, persistent_workers=spec.num_workers > 0,
            )

    y_val = Y["val"][snaps["val"]["eligible"]]
    best_ap, best_epoch, best_state = -1.0, 0, None
    curve = []
    t0 = time.perf_counter()

    for epoch in range(1, spec.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        model = model.to(device)
        if spec.full_batch:
            try:
                train_loss = _train_epoch_full(d_train, mask_train)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                data["train"].to("cpu")
                mode = f"minibatch (out of memory at epoch {epoch})"
                spec.full_batch = False
                loader = NeighborLoader(
                    data["train"], num_neighbors=[15, 10],
                    batch_size=spec.batch_size, input_nodes=seeds_t,
                    shuffle=True, num_workers=spec.num_workers,
                    persistent_workers=spec.num_workers > 0,
                )
                train_loss = _train_epoch_minibatch()
        else:
            train_loss = _train_epoch_minibatch()
        ep_seconds = time.perf_counter() - t_ep

        if epoch % spec.eval_every == 0 or epoch == 1:
            t_ev = time.perf_counter()
            proba = full_forward(model, data["val"], device)
            ap = compute_metrics(y_val, proba[snaps["val"]["eligible"]], 0.5)["ap"]
            ev_seconds = time.perf_counter() - t_ev
            if spec.verbose_epochs:
                print(f"      ep{epoch:>3}  loss={train_loss:.4f}  val_AP={ap:.5f}  "
                      f"[{mode}, train {ep_seconds:.1f}s, eval {ev_seconds:.1f}s]",
                      flush=True)
            curve.append({"epoch": epoch, "loss": train_loss, "val_ap": float(ap),
                          "train_seconds": round(ep_seconds, 1),
                          "eval_seconds": round(ev_seconds, 1)})
            if not np.isnan(ap) and ap > best_ap:
                best_ap, best_epoch = float(ap), epoch
                best_state = {k: v.detach().clone().cpu()
                              for k, v in model.state_dict().items()}
            elif spec.patience > 0 and (epoch - best_epoch) >= spec.patience:
                break
            model = model.to(device)

    if best_state is not None:
        model.load_state_dict(best_state)
    train_seconds = time.perf_counter() - t0

    # Release the training graph from GPU memory before validation and testing.
    if d_train is not None:
        data["train"].to("cpu")
        del d_train, mask_train
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Select the decision threshold on validation data.
    t1 = time.perf_counter()
    proba_val = full_forward(model, data["val"], device)[snaps["val"]["eligible"]]
    thr = best_threshold(y_val, proba_val)
    m_val = compute_metrics(y_val, proba_val, thr)

    # Evaluate the test set once.
    proba_te = full_forward(model, data["test"], device)[snaps["test"]["eligible"]]
    y_te = Y["test"][snaps["test"]["eligible"]]
    m_test = compute_metrics(y_te, proba_te, thr)
    infer_seconds = time.perf_counter() - t1

    return {
        "y_true": y_te, "y_score": proba_te,
        "y_true_val": y_val, "y_score_val": proba_val,
        "metrics_test": m_test, "metrics_val": m_val,
        "topk_test": topk_table(y_te, proba_te),
        "best_epoch": best_epoch, "best_val_ap": best_ap, "curve": curve,
        "mode": mode,
        "n_epochs_run": epoch,
        "train_seconds": round(train_seconds, 1),
        "inference_seconds": round(infer_seconds, 1),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "peak_vram_gb": (round(torch.cuda.max_memory_allocated() / 1e9, 2)
                         if device.type == "cuda" else None),
        "peak_rss_gb": round(
            __import__("resource").getrusage(
                __import__("resource").RUSAGE_SELF).ru_maxrss / 1e6, 1),
        "test_evaluations": 1,
    }


# ---------------------------------------------------------------- baselines

def run_sklearn(spec: Spec, seed: int, snaps: dict, X: dict, Y: dict) -> dict:
    tr, va, te = (snaps[r]["eligible"] for r in ROLES)
    y_tr, y_va, y_te = Y["train"][tr], Y["val"][va], Y["test"][te]
    t0 = time.perf_counter()

    if spec.model == "logreg":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(class_weight="balanced", max_iter=1000,
                                 solver="lbfgs", random_state=seed)
        clf.fit(X["train"][tr], y_tr)
    elif spec.model == "lightgbm":
        import lightgbm as lgb
        n_pos = max(int(y_tr.sum()), 1)
        clf = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            scale_pos_weight=(len(y_tr) - n_pos) / n_pos,
            n_jobs=-1, verbose=-1, random_state=seed,
        )
        clf.fit(X["train"][tr], y_tr)
    else:
        raise ValueError(spec.model)

    train_seconds = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_va = clf.predict_proba(X["val"][va])[:, 1]
    thr  = best_threshold(y_va, p_va)
    p_te = clf.predict_proba(X["test"][te])[:, 1]

    return {
        "y_true": y_te, "y_score": p_te,
        "y_true_val": y_va, "y_score_val": p_va,
        "metrics_test": compute_metrics(y_te, p_te, thr),
        "metrics_val":  compute_metrics(y_va, p_va, thr),
        "topk_test":    topk_table(y_te, p_te),
        "best_epoch": None, "best_val_ap": None, "curve": [],
        "train_seconds": round(train_seconds, 1),
        "inference_seconds": round(time.perf_counter() - t1, 1),
        "n_params": None, "test_evaluations": 1,
    }


def run_prevalence(spec: Spec, seed: int, snaps: dict, Y: dict) -> dict:
    """Rank users at random for B0, preserving the historical model identifier."""
    te, va = snaps["test"]["eligible"], snaps["val"]["eligible"]
    y_te, y_va = Y["test"][te], Y["val"][va]
    rng = np.random.default_rng(seed)
    p_te = rng.random(len(y_te)).astype(np.float32)
    p_va = rng.random(len(y_va)).astype(np.float32)
    thr  = best_threshold(y_va, p_va)
    return {
        "y_true": y_te, "y_score": p_te,
        "y_true_val": y_va, "y_score_val": p_va,
        "metrics_test": compute_metrics(y_te, p_te, thr),
        "metrics_val":  compute_metrics(y_va, p_va, thr),
        "topk_test":    topk_table(y_te, p_te),
        "best_epoch": None, "best_val_ap": None, "curve": [],
        "train_seconds": 0.0, "inference_seconds": 0.0,
        "n_params": None, "test_evaluations": 1,
    }


# ---------------------------------------------------------------- orchestration

def run_one(spec: Spec, fold_idx: int, seed: int, device: torch.device,
            force: bool = False) -> dict | None:
    out_dir = EXP_DIR / spec.key() / f"fold{fold_idx+1}" / f"seed{seed}"
    if (out_dir / "metrics.json").exists() and not force:
        print(f"    fold{fold_idx+1} seed{seed} ✓ already present, skipping")
        return read_result(out_dir / "metrics.json")

    t0 = time.perf_counter()
    snaps, X, Y, align_info = load_fold(spec, fold_idx, seed)
    load_seconds = time.perf_counter() - t0

    # Check for data leakage before training to avoid spending compute
    # on folds that violate the protocol.
    checks = []
    for role in ROLES:
        checks += snapshot_checks(snaps[role], spec.horizon, role)
    assert_all(checks, f"{spec.key()} fold{fold_idx+1} seed{seed} (data)")

    if spec.model in ("gcn", "sage", "gat"):
        res = run_gnn(spec, fold_idx, seed, snaps, X, Y, device)
    elif spec.model in ("logreg", "lightgbm"):
        res = run_sklearn(spec, seed, snaps, X, Y)
    elif spec.model == "prevalence":
        res = run_prevalence(spec, seed, snaps, Y)
    else:
        raise ValueError(f"unknown model: {spec.model!r}")

    checks += training_checks({
        "scaler_fit_on": "train", "early_stopping_on": "val",
        "threshold_from": "val", "pos_weight_from": "train",
        "test_evaluations": res["test_evaluations"],
        "tdlg_per_snapshot": True,
        "tdlg_source": spec.tdlg_key() if spec.needs_tdlg() else "no TDLG",
    })
    assert_all(checks, f"{spec.key()} fold{fold_idx+1} seed{seed} (training)")

    i_tr, i_va, i_te = FOLDS[fold_idx]
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "preds.npz",
        y_true=res["y_true"], y_score=res["y_score"],
        y_true_val=res["y_true_val"], y_score_val=res["y_score_val"],
    )
    record = {
        "spec":        asdict(spec),
        "spec_key":    spec.key(),
        "fold":        fold_idx + 1,
        "seed":        seed,
        "cutoffs":     {"train": CUTOFF_DATES[i_tr], "val": CUTOFF_DATES[i_va],
                        "test": CUTOFF_DATES[i_te]},
        "n_features":  int(X["train"].shape[1]),
        "metrics_test": res["metrics_test"],
        "metrics_val":  res["metrics_val"],
        "topk_test":    res["topk_test"],
        "best_epoch":   res["best_epoch"],
        "best_val_ap":  res["best_val_ap"],
        "mode":         res.get("mode"),
        "n_epochs_run": res.get("n_epochs_run"),
        "timings": {
            "load_seconds":      round(load_seconds, 1),
            "alignment_seconds": align_info.get("_alignment_seconds", 0.0),
            "train_seconds":     res["train_seconds"],
            "inference_seconds": res["inference_seconds"],
        },
        "memory": {
            "peak_vram_gb": res.get("peak_vram_gb"),
            "peak_rss_gb":  res.get("peak_rss_gb"),
        },
        "n_params":    res["n_params"],
        "alignment":   align_info,
    }
    (out_dir / "metrics.json").write_text(json.dumps(record, indent=2, default=str))
    (out_dir / "checks.json").write_text(json.dumps(checks, indent=2, default=str))
    (out_dir / "curve.json").write_text(json.dumps(res["curve"], indent=2))

    m = res["metrics_test"]
    print(f"    fold{fold_idx+1} seed{seed}  AP={100*m['ap']:.3f}%  "
          f"AUC={100*m['auc']:.1f}%  lift={m['lift_ap']:.1f}×  "
          f"pos={m['n_positives']}  ({res['train_seconds']:.0f}s)", flush=True)
    return record


def run_spec(spec: Spec, seeds: list[int], device: torch.device,
             folds: list[int] | None = None, force: bool = False) -> None:
    folds = folds if folds is not None else list(range(len(FOLDS)))
    print(f"\n── {spec.key()}  [{spec.model}, {'+'.join(spec.inputs)}]", flush=True)
    for f in folds:
        for s in seeds:
            run_one(spec, f, s, device, force)


def parse_args():
    p = argparse.ArgumentParser(description="Train models under the causal protocol (P0/P1)")
    p.add_argument("--experiments", type=str, nargs="+", default=None,
                   help="Experiment names from the registry (default: all P1 experiments)")
    p.add_argument("--seeds",  type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--folds",  type=int, nargs="+", choices=range(1, len(FOLDS) + 1), default=None,
                   help="One-based fold numbers (default: all)")
    p.add_argument("--cpu",    action="store_true")
    p.add_argument("--force",  action="store_true")
    p.add_argument("--epochs", type=int, default=None,
                   help="Override the epoch limit for profiling")
    p.add_argument("--minibatch", action="store_true",
                   help="Sample neighbors instead of using the full graph")
    p.add_argument("--verbose-epochs", action="store_true")
    return p.parse_args()


def main():
    from epidemic_contact.causal.registry import resolve
    args = parse_args()
    device = torch.device("cpu" if args.cpu else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    folds = [f - 1 for f in args.folds] if args.folds else None
    specs = resolve(args.experiments)
    for s in specs:
        if args.epochs:
            s.epochs = args.epochs
        if args.minibatch:
            s.full_batch = False
        s.verbose_epochs = args.verbose_epochs

    print(f"\n{'='*72}")
    print(f"Causal protocol — {len(specs)} experiments × "
          f"{len(folds or FOLDS)} fold(s) × {len(args.seeds)} seed(s)")
    print(f"  device={device}")
    print(f"{'='*72}")

    for spec in specs:
        run_spec(spec, args.seeds, device, folds, args.force)


if __name__ == "__main__":
    main()
