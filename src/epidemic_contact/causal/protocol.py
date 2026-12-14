# Shared temporal evaluation settings and data loaders (P0).
#
# Each snapshot at cutoff T uses the following rules.
#   - Observe contacts in [T - OBS_DAYS, T), excluding T.
#   - Include active users without a known diagnosis at T in the prediction cohort.
#   - Assign a positive label when diagnosis_date ∈ (T, T + H days].
#
# The registry records the diagnosis or reporting date only.
# The prediction target is a future diagnosis. Infection time is unknown.

from pathlib import Path

import pandas as pd

from epidemic_contact.causal.spec import (
    CUTOFF_DATES,
    OBS_DAYS,
)
from epidemic_contact.config import CACHE_DIR, INFECTION_FILE

CACHE_START = "2020-04-05"
CACHE_END = "2020-06-05"

# All observation windows use this cache. Labels come from the separate diagnosis registry.
CONTACTS_CACHE = CACHE_DIR / f"contacts_{CACHE_START}_{CACHE_END}.parquet"


def to_ts(date_str: str) -> float:
    return float(pd.Timestamp(date_str, tz="UTC").timestamp())


def ts(t: float) -> str:
    return pd.Timestamp(t, unit="s", tz="UTC").strftime("%Y-%m-%d")


CUTOFFS = tuple(to_ts(d) for d in CUTOFF_DATES)


def load_diagnoses() -> dict[str, float]:
    """Map anonymous_id to the recorded diagnosis timestamp."""
    df = pd.read_csv(INFECTION_FILE, usecols=["anonymous_id", "date"])
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"])
    out = dict(zip(df["anonymous_id"].astype(str), df["date"].astype("int64") / 1e9))
    print(f"✓ Loaded {len(out):,} diagnoses "
          f"({df['date'].min().date()} → {df['date'].max().date()})")
    return out


def load_contacts_window(cache: Path = CONTACTS_CACHE) -> pd.DataFrame:
    """Load contacts for all snapshots with categorical IDs to save memory."""
    if not cache.exists():
        raise FileNotFoundError(
            f"Contact cache missing: {cache}\n"
            "Run `uv run python -m epidemic_contact.causal.prepare_data` first."
        )
    import pyarrow.parquet as pq

    print(f"→ Reading {cache.name} ...", flush=True)
    tbl = pq.read_table(
        cache,
        columns=["o_s", "contact_duration_sec", "src_device_id", "dst_device_id"],
    )
    tbl = tbl.set_column(
        tbl.schema.get_field_index("src_device_id"),
        "src_device_id",
        tbl.column("src_device_id").dictionary_encode(),
    )
    tbl = tbl.set_column(
        tbl.schema.get_field_index("dst_device_id"),
        "dst_device_id",
        tbl.column("dst_device_id").dictionary_encode(),
    )
    df = tbl.to_pandas()
    del tbl
    print(f"✓ {len(df):,} raw contacts "
          f"({ts(df['o_s'].min())} → {ts(df['o_s'].max())})", flush=True)
    return df


def snapshot_window(T: float, obs_days: int = OBS_DAYS) -> tuple[float, float]:
    return T - obs_days * 86400.0, T


def label_window(T: float, horizon_days: int) -> tuple[float, float]:
    return T, T + horizon_days * 86400.0
