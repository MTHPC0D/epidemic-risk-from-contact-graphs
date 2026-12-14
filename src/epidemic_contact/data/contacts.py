# Load and encode contact records for SVD, GNN and TDLG experiments.

from pathlib import Path

import numpy as np
import pandas as pd

from epidemic_contact.config import CACHE_DIR, contact_files


def _cache_path(date_start: str | None, date_end: str | None) -> Path | None:
    if not date_start or not date_end:
        return None
    return CACHE_DIR / f"contacts_{date_start}_{date_end}.parquet"


def _cache_is_valid(cache_file: Path, files: list[Path]) -> bool:
    if not cache_file.exists():
        return False
    cache_mtime = cache_file.stat().st_mtime
    return all(cache_mtime > f.stat().st_mtime for f in files)


def _load_from_csv(files: list[Path], date_start: str | None, date_end: str | None) -> pd.DataFrame:
    cols  = ["o_s", "contact_duration_sec", "src_device_id", "dst_device_id"]
    dtype = {"contact_duration_sec": "float64", "src_device_id": "str", "dst_device_id": "str"}

    parts = []
    for file_path in files:
        print(f"  → Reading {file_path.name}...", flush=True)
        df = pd.read_csv(file_path, usecols=cols, dtype=dtype)
        print(f"     {len(df):,} rows read")
        parts.append(df)

    print("\n→ Concatenating files...")
    df_all = pd.concat(parts, ignore_index=True)
    del parts
    print(f"✓ {len(df_all):,} contacts in total")

    print("→ Converting timestamps...")
    df_all["o_s"] = (
        pd.to_datetime(df_all["o_s"], utc=True, format="ISO8601", errors="coerce")
        .astype("int64") / 1e9
    )

    if date_start or date_end:
        ts_start = pd.Timestamp(date_start, tz="UTC").timestamp() if date_start else None
        ts_end = (
            (pd.Timestamp(date_end, tz="UTC") + pd.Timedelta(days=1)).timestamp()
            if date_end else None
        )
        mask = pd.Series(True, index=df_all.index)
        if ts_start is not None:
            mask &= df_all["o_s"] >= ts_start
        if ts_end is not None:
            mask &= df_all["o_s"] < ts_end
        df_all = df_all.loc[mask].dropna(subset=cols).reset_index(drop=True)
        print(f"✓ {len(df_all):,} contacts in the selected window")
    else:
        df_all = df_all.dropna(subset=cols).reset_index(drop=True)
        print(f"✓ Kept {len(df_all):,} contacts")

    return df_all


def load_all_contacts(date_start: str | None, date_end: str | None) -> pd.DataFrame:
    files = contact_files()
    if not files:
        raise FileNotFoundError("No contact archives found. Check SAMOVAR_DATA_DIR and the contact filenames.")

    if date_start or date_end:
        print(f"→ Time window: {date_start or '(start)'} → {date_end or '(end)'}")
    else:
        print("→ Loading all records without time limits")

    cache_file = _cache_path(date_start, date_end)

    if cache_file is not None and _cache_is_valid(cache_file, files):
        print(f"→ Found Parquet cache: {cache_file.name}")
        df_all = pd.read_parquet(cache_file)
        print(f"✓ Loaded {len(df_all):,} contacts from cache")
    else:
        if cache_file is not None and cache_file.exists():
            print("→ Source CSV files are newer than the Parquet cache. Rebuilding...")
        df_all = _load_from_csv(files, date_start, date_end)
        if cache_file is not None:
            print(f"→ Saving Parquet cache: {cache_file.name} ...")
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            df_all.to_parquet(cache_file, index=False)
            size_mb = cache_file.stat().st_size / 1e6
            print(f"✓ Saved cache ({size_mb:.0f} MB)")

    if len(df_all) == 0:
        raise ValueError("No contacts in this window. Check --date-start and --date-end.")

    return df_all


def encode_nodes(df: pd.DataFrame) -> tuple[np.ndarray, dict]:
    all_ids = pd.concat([df["src_device_id"], df["dst_device_id"]]).unique()
    id_to_idx = {dev: i for i, dev in enumerate(all_ids)}
    srcs = df["src_device_id"].map(id_to_idx).to_numpy(dtype=np.int32)
    dsts = df["dst_device_id"].map(id_to_idx).to_numpy(dtype=np.int32)
    print(f"✓ Encoded {len(id_to_idx):,} unique users")
    return np.column_stack([srcs, dsts]), id_to_idx


def sigmoid_weights(durations: np.ndarray, threshold: float, scale: float) -> np.ndarray:
    x = np.clip((durations - threshold) / scale, -500.0, 500.0)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)
