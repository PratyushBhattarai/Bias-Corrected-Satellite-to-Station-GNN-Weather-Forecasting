#!/usr/bin/env python
"""Step A3: extract the 72-station daily table from merged_df.csv.

Reads MLAI_PROJECT/data/raw/supervisor/additional/merged_df.csv in chunks,
keeps the 72 stations, normalizes dates to ISO YYYY-MM-DD, sorts by
stations.txt order then date, and writes MLAI_PROJECT/work/raw_72.csv.

Expected result: 72 stations x 15,825 days = 1,139,400 rows, zero duplicate
(Location, Date) pairs, no NaN/Inf in the 18 NASA POWER columns.

Usage (from any directory):
    python MLAI_PROJECT/gnn_ready_export/extract_daily.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = REPO_ROOT / "MLAI_PROJECT" / "data" / "raw" / "supervisor" / "additional" / "merged_df.csv"
WORK_DIR = REPO_ROOT / "MLAI_PROJECT" / "work"

NASA_COLUMNS = [
    "T2M", "T2MWET", "TS", "T2M_RANGE", "T2M_MAX", "T2M_MIN", "QV2M", "RH2M",
    "PRECTOTCORR", "PS", "WS10M", "WS10M_MAX", "WS10M_MIN", "WS10M_RANGE",
    "WS50M", "WS50M_MAX", "WS50M_MIN", "WS50M_RANGE",
]
TOTAL_DAYS = 15825


def main() -> None:
    parser = argparse.ArgumentParser(description="A3: extract 72-station daily table")
    parser.add_argument("--raw-csv", default=str(RAW_CSV))
    parser.add_argument("--stations-file", default=str(WORK_DIR / "stations.txt"))
    parser.add_argument("--out", default=str(WORK_DIR / "raw_72.csv"))
    parser.add_argument("--chunksize", type=int, default=250_000)
    args = parser.parse_args()

    stations = [line.strip() for line in Path(args.stations_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(stations) == 72, f"expected 72 stations, got {len(stations)}"

    # Case/whitespace-insensitive lookup for source data; output uses canonical names.
    canonical = {name.strip().lower(): name for name in stations}
    usecols = ["Date", "Location"] + NASA_COLUMNS

    chunks = []
    total = 0
    for i, chunk in enumerate(pd.read_csv(args.raw_csv, usecols=usecols, chunksize=args.chunksize,
                                          dtype={"Date": str, "Location": str})):
        key = chunk["Location"].str.strip().str.lower()
        filtered = chunk[key.isin(canonical)].copy()
        filtered["Location"] = key[key.isin(canonical)].map(canonical)
        chunks.append(filtered)
        total += len(filtered)
        if (i + 1) % 10 == 0:
            print(f"  chunks read: {i + 1}, rows kept: {total}")

    df = pd.concat(chunks, ignore_index=True)
    before = len(df)
    df = df.drop_duplicates(subset=["Location", "Date"], keep="first")
    print(f"rows kept before dedup: {before}, after dedup: {len(df)}")

    df["Date"] = pd.to_datetime(df["Date"]).dt.date.astype(str)
    order = {name: idx for idx, name in enumerate(stations)}
    df["_order"] = df["Location"].map(order)
    df = df.sort_values(["_order", "Date"], ascending=[True, True]).drop(columns=["_order"])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    # Validation
    assert len(df) == 72 * TOTAL_DAYS, f"expected {72 * TOTAL_DAYS} rows, got {len(df)}"
    assert not df.duplicated(subset=["Location", "Date"]).any(), "duplicate (Location, Date) pairs"
    assert not df.isna().any().any(), "NaN values found"
    vals = df[NASA_COLUMNS].to_numpy(dtype="float64")
    assert np.isfinite(vals).all(), "Inf values found"
    counts = df.groupby("Location")["Date"].nunique()
    assert all(counts.get(s, 0) == TOTAL_DAYS for s in stations), "a station does not have 15,825 unique days"

    print(f"wrote {out_path} shape={df.shape}")
    print(f"date range (source): {df['Date'].min()} .. {df['Date'].max()}")
    print("note: build_bundle.py maps these rows positionally onto the contract date grid")
    print("      1981-01-01 .. 2024-04-29 (same 15,825 consecutive days).")


if __name__ == "__main__":
    main()
