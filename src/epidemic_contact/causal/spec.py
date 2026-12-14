"""Experiment definitions and cache paths shared by the planner and training code.

Keep this module free of scientific dependencies so a new checkout can run --plan.
"""

from dataclasses import dataclass
from pathlib import Path

from epidemic_contact.config import RUNS_DIR

OBS_DAYS = 15          # contact observation window in days
HORIZON_MAIN = 7       # primary horizon in days
HORIZON_ALT = 14       # alternative horizon (P3)
HORIZONS_DIAG = (3, 7, 14, 30)   # horizons for diagnostic counts (P3)

CUTOFF_DATES = (
    "2020-04-20",
    "2020-04-27",
    "2020-05-04",
    "2020-05-11",
    "2020-05-18",
    "2020-05-25",
    "2020-06-01",
)

# Each chronological fold indexes CUTOFF_DATES for training, validation and testing.
FOLDS = ((0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5), (4, 5, 6))

# Reference TDLG parameters (P0).
TDLG_DEFAULTS = {
    "d_min":             900.0,     # s
    "sigma_t":           7200.0,    # s (2 h)
    "cutoff_sigmas":     3.0,       # support = 3σ
    "k":                 16,
    "max_degree":        500,
    "sigmoid_threshold": 900.0,     # s
    "sigmoid_scale":     300.0,     # s
}


def snapshot_path(d_min: float, obs_days: int, date: str) -> Path:
    return RUNS_DIR / "causal" / "snapshots" / f"dmin{int(d_min)}s_obs{obs_days}d" / f"T{date}"


def embedding_path(key: str, date: str) -> Path:
    return RUNS_DIR / "causal" / "tdlg" / key / f"T{date}"


def tdlg_key(d_min: float, obs_days: int, sigma: float, variant: str,
             max_degree: int, cutoff_sigmas: float, normalize: str = "none") -> str:
    key = (f"dmin{int(d_min)}s_obs{obs_days}d_sig{int(sigma)}s"
           f"_cut{cutoff_sigmas:g}s_deg{max_degree}_{variant}")
    return key if normalize == "none" else f"{key}_norm{normalize}"


@dataclass
class Spec:
    name:       str
    inputs:     tuple = ("manual11",)      # manual11 | manual6 | tdlg | tdlg_shuffled
    model:      str = "gcn"                # gcn | sage | gat | logreg | lightgbm | prevalence
    horizon:    int = HORIZON_MAIN
    d_min:      float = TDLG_DEFAULTS["d_min"]
    sigma:      float = TDLG_DEFAULTS["sigma_t"]
    variant:    str = "full"
    max_degree: int = TDLG_DEFAULTS["max_degree"]
    normalize:  str = "none"   # "sym" applies D^-1/2 A D^-1/2 before eigsh
    k:          int = TDLG_DEFAULTS["k"]
    obs_days:   int = OBS_DAYS
    hidden_dim: int = 64
    n_layers:   int = 2
    dropout:    float = 0.1
    lr:         float = 1e-3
    epochs:     int = 200
    batch_size: int = 2048
    patience:   int = 20
    eval_every: int = 5
    align:      bool = True
    full_batch: bool = True    # use the full graph on GPU and fall back to mini-batches on memory exhaustion
    num_workers: int = 4       # sample neighbors in mini-batch mode
    neg_per_pos: int = 0       # 0 keeps all negatives, positive values enable subsampling
    verbose_epochs: bool = False

    def needs_tdlg(self) -> bool:
        return any(i.startswith("tdlg") for i in self.inputs)

    def tdlg_key(self) -> str:
        return tdlg_key(self.d_min, self.obs_days, self.sigma, self.variant,
                        self.max_degree, TDLG_DEFAULTS["cutoff_sigmas"], self.normalize)

    def key(self) -> str:
        parts = [self.name, f"H{self.horizon}", f"dmin{int(self.d_min)}"]
        if self.needs_tdlg():
            parts += [f"sig{int(self.sigma)}", f"k{self.k}", self.variant,
                      f"deg{self.max_degree}"]
            if self.normalize != "none":
                parts.append(f"norm{self.normalize}")
            if not self.align:
                parts.append("noalign")
        return "_".join(parts)
