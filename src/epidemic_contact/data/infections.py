# Load recorded diagnosis dates for SVD, GNN and TDLG experiments.

import pandas as pd

from epidemic_contact.config import INFECTION_FILE


def load_infections() -> dict:
    df = pd.read_csv(INFECTION_FILE, usecols=["anonymous_id", "date"])
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"])
    df["ts"] = df["date"].astype("int64") / 1e9
    id_to_ts = dict(zip(df["anonymous_id"].astype(str), df["ts"]))
    print(f"✓ Loaded {len(id_to_ts):,} users with recorded diagnoses")
    return id_to_ts
