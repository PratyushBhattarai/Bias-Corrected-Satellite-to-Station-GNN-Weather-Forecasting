#!/usr/bin/env python
"""Step A5: build the Path B contract v1.2 data bundles (files 1-7 + manifest.json).

Builds two bundles side by side under MLAI_PROJECT/gnn_ready_export/:
  gnn_ready/              corrected (T2M_MAX / T2M_MIN from A4)
  gnn_ready_raw_baseline/ raw twin (original NASA POWER T2M_MAX / T2M_MIN)

Files 8-10 (graph + model) belong to Person B and are NOT created here; the
manifest records graph/model as {"status": "pending"}.

Usage (from repo root):
    python MLAI_PROJECT/gnn_ready_export/build_bundle.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Contract v1.2 constants
# --------------------------------------------------------------------------
FEATURE_ORDER = [
    "T2M", "T2MWET", "TS", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR",
    "PS", "WS10M", "WS10M_MAX", "WS10M_MIN", "WS50M", "WS50M_MAX", "WS50M_MIN",
]
TARGET_IDX = [3, 4]
TARGET_NAMES = ["T2M_MAX", "T2M_MIN"]
NASA_COLUMNS = [
    "T2M", "T2MWET", "TS", "T2M_RANGE", "T2M_MAX", "T2M_MIN", "QV2M", "RH2M",
    "PRECTOTCORR", "PS", "WS10M", "WS10M_MAX", "WS10M_MIN", "WS10M_RANGE",
    "WS50M", "WS50M_MAX", "WS50M_MIN", "WS50M_RANGE",
]
N_NODES = 72
TOTAL_DAYS = 15825          # 1981-01-01 .. 2024-04-29 (gnn_daily.csv)
SNAPSHOT_DAYS = 15685       # 1981-01-01 .. 2023-12-11 (snapshots.npy)
SPLITS = {
    "train": {"start": "1981-01-01", "end": "2022-12-31", "days": 15340},
    "val":   {"start": "2023-01-01", "end": "2023-06-30", "days": 181},
    "test":  {"start": "2023-07-01", "end": "2023-12-11", "days": 164},
}
TEST_DATA_DAYS = 45         # 2023-12-12 .. 2024-01-25
TEST_DATA_START = "2023-12-12"
INPUT_DAYS = 43
HORIZON_DAYS = 7
SEED = 42
SCHEMA_VERSION = "1.2"

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
WORK_DIR = REPO_ROOT / "MLAI_PROJECT" / "work"
OUT_ROOT = HERE


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def date_range(start_iso: str, days: int) -> list[str]:
    start = dt.date.fromisoformat(start_iso)
    return [(start + dt.timedelta(days=i)).isoformat() for i in range(days)]


def load_station_order(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == N_NODES, f"stations.txt has {len(lines)} lines, expected {N_NODES}"
    assert all(line.strip() == line and line for line in lines), "stations.txt has blank/padded lines"
    assert len(set(lines)) == N_NODES, "stations.txt has duplicates"
    return lines


def load_locations(path: Path, stations: list[str]) -> pd.DataFrame:
    loc = pd.read_csv(path)
    assert list(loc.columns) == ["Location", "Latitude", "Longitude", "Altitude"], list(loc.columns)
    assert len(loc) == N_NODES, f"locations.csv has {len(loc)} rows"
    assert list(loc["Location"]) == stations, "locations.csv order differs from stations.txt"
    assert loc[["Latitude", "Longitude", "Altitude"]].notna().all().all(), "locations.csv has blanks"
    assert np.isfinite(loc[["Latitude", "Longitude", "Altitude"]].to_numpy(dtype=float)).all()
    return loc


def load_daily(path: Path, stations: list[str], label: str) -> np.ndarray:
    """Load a daily CSV and return a (72, 15825, 18) float64 array in NASA_COLUMNS order.

    Both raw_72.csv and gnn_daily_corrected.csv are sorted by station order and
    date; the source date labels (1981-01-04..2024-05-02) are a 3-day offset from
    the contract date grid (1981-01-01..2024-04-29) with the same 15,825 days.
    The returned array is indexed by sequence position, so the contract date
    grid is assigned when the bundle CSV is written.
    """
    df = pd.read_csv(path)
    expected_cols = ["Date", "Location"] + NASA_COLUMNS
    assert list(df.columns) == expected_cols, f"{label}: unexpected columns {list(df.columns)}"
    assert len(df) == N_NODES * TOTAL_DAYS, f"{label}: {len(df)} rows"

    df["Date"] = pd.to_datetime(df["Date"])
    # Verify exact station-major order and gap-free consecutive dates per block
    for i, st in enumerate(stations):
        block = df.iloc[i * TOTAL_DAYS:(i + 1) * TOTAL_DAYS]
        assert (block["Location"] == st).all(), f"{label}: station block {i} is not {st}"
        d = block["Date"].to_numpy()
        diffs = np.diff(d).astype("timedelta64[D]").astype(int)
        assert (diffs == 1).all(), f"{label}: non-consecutive dates in block {st}"
        assert len(np.unique(d)) == TOTAL_DAYS, f"{label}: duplicate dates in block {st}"

    vals = df[NASA_COLUMNS].to_numpy(dtype=np.float64)
    assert np.isfinite(vals).all(), f"{label}: NaN or Inf found"
    arr = vals.reshape(N_NODES, TOTAL_DAYS, len(NASA_COLUMNS))
    # Global uniqueness on (Location, Date) per block already implies per-row uniqueness
    assert not df.duplicated(subset=["Location", "Date"]).any(), f"{label}: duplicate (Location, Date)"
    return arr


def write_stats_csv(path: Path, values: np.ndarray) -> None:
    df = pd.DataFrame([values], columns=FEATURE_ORDER)
    df.to_csv(path, index=False)


def build_bundle(
    name: str,
    role: str,
    arr: np.ndarray,
    stations: list[str],
    locations: pd.DataFrame,
    out_dir: Path,
    correction_meta: dict,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[{name}] building in {out_dir}")

    # ---- file 1: stations.txt -------------------------------------------
    (out_dir / "stations.txt").write_text("\n".join(stations) + "\n", encoding="utf-8")

    # ---- file 2: locations.csv ------------------------------------------
    locations.to_csv(out_dir / "locations.csv", index=False)

    # ---- file 3: gnn_daily.csv ------------------------------------------
    contract_dates = date_range("1981-01-01", TOTAL_DAYS)
    assert contract_dates[-1] == "2024-04-29"
    # Station-major: station 0 all dates, station 1 all dates, ...
    dates_station_major = np.tile(np.asarray(contract_dates, dtype=object), N_NODES)[:, None]
    loc_col = np.repeat(np.asarray(stations, dtype=object), TOTAL_DAYS)[:, None]
    flat = arr.reshape(N_NODES * TOTAL_DAYS, len(NASA_COLUMNS))
    gnn_daily = pd.DataFrame(flat, columns=NASA_COLUMNS)
    gnn_daily.insert(0, "Location", loc_col[:, 0])
    gnn_daily.insert(0, "Date", dates_station_major[:, 0])
    gnn_daily.to_csv(out_dir / "gnn_daily.csv", index=False)
    assert len(gnn_daily) == N_NODES * TOTAL_DAYS
    del gnn_daily

    # ---- files 4-5: train-only pooled stats (ddof=1) --------------------
    feat_idx = [NASA_COLUMNS.index(c) for c in FEATURE_ORDER]
    # (day, node, feature) for the snapshot span only
    snap_vals = arr[:, :SNAPSHOT_DAYS, :][:, :, feat_idx]   # (72, 15685, 14)
    snap_vals = np.transpose(snap_vals, (1, 0, 2))           # (15685, 72, 14)
    train_flat = snap_vals[: SPLITS["train"]["days"]].reshape(-1, len(FEATURE_ORDER))
    mean = train_flat.mean(axis=0, dtype=np.float64)
    std = train_flat.std(axis=0, ddof=1, dtype=np.float64)
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(std)) and np.all(std > 0)
    write_stats_csv(out_dir / "mean_values.csv", mean)
    write_stats_csv(out_dir / "std_values.csv", std)

    # ---- file 6: snapshots.npy ------------------------------------------
    snap = ((snap_vals - mean[None, None, :]) / std[None, None, :]).astype(np.float32)
    assert snap.shape == (SNAPSHOT_DAYS, N_NODES, len(FEATURE_ORDER))
    assert np.isfinite(snap).all()
    np.save(out_dir / "snapshots.npy", snap, allow_pickle=False)
    del snap_vals, snap

    # ---- file 7: test_data.csv (raw values; corrected targets in gnn_ready)
    test_idx = np.arange(SNAPSHOT_DAYS, SNAPSHOT_DAYS + TEST_DATA_DAYS)  # 15685..15729
    test_dates = date_range(TEST_DATA_START, TEST_DATA_DAYS)
    assert test_dates[-1] == "2024-01-25"
    assert contract_dates[test_idx[0]] == TEST_DATA_START
    test_vals = arr[:, test_idx, :]                          # (72, 45, 18)
    test_chunks = []
    for i, st in enumerate(stations):
        df_i = pd.DataFrame(test_vals[i], columns=NASA_COLUMNS)
        df_i.insert(0, "Longitude", float(locations.iloc[i]["Longitude"]))
        df_i.insert(0, "Latitude", float(locations.iloc[i]["Latitude"]))
        df_i.insert(0, "Location", st)
        df_i.insert(0, "Date", test_dates)
        test_chunks.append(df_i)
    test_data = pd.concat(test_chunks, ignore_index=True)
    assert list(test_data.columns) == ["Date", "Location", "Latitude", "Longitude"] + NASA_COLUMNS
    assert len(test_data) == N_NODES * TEST_DATA_DAYS
    test_data.to_csv(out_dir / "test_data.csv", index=False)
    del test_data

    # ---- manifest.json ---------------------------------------------------
    files_meta = [
        {"name": "stations.txt", "rows": N_NODES,
         "sha256": sha256_file(out_dir / "stations.txt")},
        {"name": "locations.csv", "rows": N_NODES, "columns": 4,
         "sha256": sha256_file(out_dir / "locations.csv")},
        {"name": "gnn_daily.csv", "rows": N_NODES * TOTAL_DAYS, "columns": 2 + len(NASA_COLUMNS),
         "days": TOTAL_DAYS, "date_start": "1981-01-01", "date_end": "2024-04-29",
         "sha256": sha256_file(out_dir / "gnn_daily.csv")},
        {"name": "mean_values.csv", "rows": 1, "columns": len(FEATURE_ORDER),
         "sha256": sha256_file(out_dir / "mean_values.csv")},
        {"name": "std_values.csv", "rows": 1, "columns": len(FEATURE_ORDER),
         "sha256": sha256_file(out_dir / "std_values.csv")},
        {"name": "snapshots.npy", "shape": [SNAPSHOT_DAYS, N_NODES, len(FEATURE_ORDER)],
         "dtype": "float32", "sha256": sha256_file(out_dir / "snapshots.npy")},
        {"name": "test_data.csv", "rows": N_NODES * TEST_DATA_DAYS, "columns": 4 + len(NASA_COLUMNS),
         "days": TEST_DATA_DAYS, "date_start": TEST_DATA_START, "date_end": "2024-01-25",
         "sha256": sha256_file(out_dir / "test_data.csv")},
    ]

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "bundle_name": name,
        "bundle_role": role,
        "synthetic": False,
        "not_for_science": False,
        "created": dt.date.today().isoformat(),
        "generator": "MLAI_PROJECT/gnn_ready_export/build_bundle.py",
        "seed": SEED,
        "node_count": N_NODES,
        "stations": stations,
        "feature_order": FEATURE_ORDER,
        "target_idx": TARGET_IDX,
        "target_names": TARGET_NAMES,
        "nasa_columns": NASA_COLUMNS,
        "date_range": {"start": "1981-01-01", "end": "2023-12-11", "days": SNAPSHOT_DAYS},
        "splits": SPLITS,
        "windows": {
            "input_days": INPUT_DAYS,
            "horizon_days": HORIZON_DAYS,
            "train": 15340 - INPUT_DAYS - HORIZON_DAYS + 1,
            "val": 181 - INPUT_DAYS - HORIZON_DAYS + 1,
            "test": 164 - INPUT_DAYS - HORIZON_DAYS + 1,
        },
        "stats": {
            "ddof": 1,
            "train_only": True,
            "pooled_nodes": N_NODES,
            "train_days": SPLITS["train"]["days"],
            "train_samples": N_NODES * SPLITS["train"]["days"],
        },
        "test_data": {
            "rows": N_NODES * TEST_DATA_DAYS,
            "days": TEST_DATA_DAYS,
            "start": TEST_DATA_START,
            "end": "2024-01-25",
        },
        "correction": correction_meta,
        "graph": {"status": "pending"},
        "model": {"status": "pending"},
        "validator": {
            "status": "pending",
            "tool": "MLAI_PROJECT/gnn_ready_export/validate_bundle.py",
            "checked": None,
        },
        "files": files_meta,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[{name}] wrote files 1-7 + manifest.json")
    for f in files_meta:
        print(f"    {f['name']:<18} sha256={f['sha256']}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Path B gnn_ready + raw baseline bundles (A5).")
    parser.add_argument("--work-dir", default=str(WORK_DIR))
    parser.add_argument("--out-root", default=str(OUT_ROOT))
    parser.add_argument("--only", choices=["corrected", "raw", "both"], default="both")
    args = parser.parse_args()

    work = Path(args.work_dir)
    out_root = Path(args.out_root)

    print("Loading station order, locations and daily tables...")
    stations = load_station_order(work / "stations.txt")
    locations = load_locations(work / "locations.csv", stations)
    raw_arr = load_daily(work / "raw_72.csv", stations, "raw_72.csv")
    corr_arr = load_daily(work / "gnn_daily_corrected.csv", stations, "gnn_daily_corrected.csv")

    # Only T2M_MAX and T2M_MIN may differ between raw and corrected tables.
    ci = {c: i for i, c in enumerate(NASA_COLUMNS)}
    changed = [c for c in NASA_COLUMNS
               if c not in ("T2M_MAX", "T2M_MIN")
               and not np.array_equal(raw_arr[:, :, ci[c]], corr_arr[:, :, ci[c]])]
    assert not changed, f"corrected table differs from raw in non-target columns: {changed}"
    assert np.all(corr_arr[:, :, ci["T2M_MAX"]] > corr_arr[:, :, ci["T2M_MIN"]]), \
        "corrected T2M_MAX <= T2M_MIN found"
    assert np.all(raw_arr[:, :, ci["T2M_MAX"]] > raw_arr[:, :, ci["T2M_MIN"]]), \
        "raw T2M_MAX <= T2M_MIN found"

    correction_meta = {
        "applied": True,
        "model": "LightGBMRegressor portable refit (no station_id)",
        "features": ["T2M", "PRECTOTCORR", "elevation", "month", "sin_doy", "cos_doy", "variable"],
        "params": {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 8,
            "num_leaves": 31,
            "random_state": 42,
        },
        "train_period": {
            "source_table": "MLAI_PROJECT/data/processed/corrected/corrected_temperature_all_stations.csv",
            "start": "1981-01-04",
            "end": "2020-12-31",
            "train_split": "<= 2014",
            "holdout_split": ">= 2015",
            "stations": 18,
            "rows": 525848,
        },
        "holdout_metrics": {
            "mae_c": 2.2127,
            "r2": 0.8433,
            "reference_csv_predicted_error_mae_c": 2.0873,
            "reference_csv_predicted_error_r2": 0.8651,
        },
        "targets": ["T2M_MAX", "T2M_MIN"],
        "note": (
            "Corrected T2M_MAX/T2M_MIN = raw daily-mean T2M minus predicted error. "
            "Only T2M_MAX and T2M_MIN are replaced; T2M, PRECTOTCORR and all other columns stay raw. "
            "Caveat: correction learned on 18 DHM stations (1981-2020); the 72 pilot stations have no "
            "ground-truth observations and 2023-24 is outside the training period - pilot extrapolation."
        ),
    }
    raw_meta = {
        "applied": False,
        "note": (
            "Raw twin: T2M_MAX and T2M_MIN retain original NASA POWER values; all other files are "
            "built identically with this bundle's own train-only stats."
        ),
    }

    if args.only in ("corrected", "both"):
        build_bundle("gnn_ready", "production", corr_arr, stations, locations,
                     out_root / "gnn_ready", correction_meta)
    if args.only in ("raw", "both"):
        build_bundle("gnn_ready_raw_baseline", "raw_baseline", raw_arr, stations, locations,
                     out_root / "gnn_ready_raw_baseline", raw_meta)

    print("\nA5 build complete.")


if __name__ == "__main__":
    main()
