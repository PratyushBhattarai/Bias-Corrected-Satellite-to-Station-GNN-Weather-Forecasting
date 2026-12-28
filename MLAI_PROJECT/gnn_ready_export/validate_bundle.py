#!/usr/bin/env python
"""A6 validator for Path B gnn_ready bundles (contract/GNN_READY_CONTRACT.md v1.2).

Validates files 1-7 + manifest.json against the frozen contract:
  * file presence, SHA-256 hashes and manifest metadata;
  * station order (stations.txt, locations.csv, gnn_daily, snapshots, test_data);
  * 18 NASA columns, 14 FEATURE_ORDER columns, no NaN/Inf, value ranges;
  * train-only pooled stats (ddof=1) recomputed from gnn_daily.csv;
  * snapshots.npy normalization recomputed from gnn_daily.csv;
  * test_data.csv layout, dates, Lat/Lon and raw values;
  * when the sibling bundle exists, corrected vs raw differ ONLY in
    T2M_MAX / T2M_MIN (all other columns including PRECTOTCORR identical).

The same code validates the committed synthetic fixture (manifest-driven counts).
Files 8-10 (graph + model) are Person B's; in A's initial bundle manifests they
are {"status": "pending"}. If B has appended files 8-10, their hashes are also
verified here.

Usage (from repo root):
    python MLAI_PROJECT/gnn_ready_export/validate_bundle.py --bundle MLAI_PROJECT/gnn_ready_export/gnn_ready
    python MLAI_PROJECT/gnn_ready_export/validate_bundle.py --bundle MLAI_PROJECT/gnn_ready_export/gnn_ready_raw_baseline
    python MLAI_PROJECT/gnn_ready_export/validate_bundle.py --bundle tests/fixtures/gnn_ready_fixture
Add --mark-verified to write manifest.validator = verified after a real-bundle pass.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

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
FILES_1_7 = [
    "stations.txt", "locations.csv", "gnn_daily.csv", "mean_values.csv",
    "std_values.csv", "snapshots.npy", "test_data.csv",
]
FILES_8_10 = ["edge_index.pt", "edge_weights.pt", "model_gnn.pth"]
FILES_ALL = FILES_1_7 + FILES_8_10
N_NODES = 72
INPUT_DAYS = 43
HORIZON_DAYS = 7
TEST_DAYS = 45

REAL_EXPECTED = {
    "date_range": {"start": "1981-01-01", "end": "2023-12-11", "days": 15685},
    "splits": {
        "train": {"start": "1981-01-01", "end": "2022-12-31", "days": 15340},
        "val": {"start": "2023-01-01", "end": "2023-06-30", "days": 181},
        "test": {"start": "2023-07-01", "end": "2023-12-11", "days": 164},
    },
    "windows": {"input_days": 43, "horizon_days": 7, "train": 15291, "val": 132, "test": 115},
    "test_data": {"rows": 3240, "days": 45, "start": "2023-12-12", "end": "2024-01-25"},
    "gnn_daily_days": 15825,
    "gnn_daily_rows": 72 * 15825,
    "gnn_daily_start": "1981-01-01",
    "gnn_daily_end": "2024-04-29",
}

REPO_ROOT = Path(__file__).resolve().parents[2]
STATION_MASTER = REPO_ROOT / "MLAI_PROJECT" / "data" / "processed" / "ground" / "station_master.csv"


class CheckError(AssertionError):
    """A contract violation in a bundle."""


def check(cond, msg):
    if not cond:
        raise CheckError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _date_span(start_iso: str, days: int) -> list[dt.date]:
    start = dt.date.fromisoformat(start_iso)
    return [start + dt.timedelta(days=i) for i in range(days)]


def _read_csv_rows(path: Path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    check(len(rows) >= 1, f"{path.name}: empty CSV")
    return rows[0], rows[1:]


def _columns_ok(meta_value, expected_names, expected_count, label):
    if isinstance(meta_value, list):
        check(meta_value == expected_names,
              f"manifest: {label} columns metadata mismatch")
    elif meta_value is not None:
        check(meta_value == expected_count,
              f"manifest: {label} columns metadata must be {expected_count} (got {meta_value!r})")


# --------------------------------------------------------------------------
# Fast CSV readers (pandas when available; pure csv fallback for numpy-only clones)
# --------------------------------------------------------------------------
def _load_daily(path: Path, stations: list[str], days: int, expected_dates: list[str]) -> np.ndarray:
    """Return (72, days, 18) float64 and verify header/order/dates."""
    header_expected = ["Date", "Location"] + NASA_COLUMNS
    try:
        import pandas as pd  # optional acceleration
    except Exception:
        pd = None

    if pd is not None:
        df = pd.read_csv(path, dtype={"Date": str, "Location": str})
        check(list(df.columns) == header_expected,
              f"gnn_daily.csv header must be Date,Location + 18 NASA columns (got {list(df.columns)})")
        check(len(df) == N_NODES * days, f"gnn_daily.csv must have {N_NODES * days} rows (got {len(df)})")
        loc = df["Location"].to_numpy()
        dates = df["Date"].to_numpy()
        exp_loc = np.repeat(np.asarray(stations, dtype=object), days)
        exp_dates = np.tile(np.asarray(expected_dates, dtype=object), N_NODES)
        check(len(loc) == len(exp_loc) and (loc == exp_loc).all(),
              "gnn_daily.csv stations/order do not match stations.txt (station-major blocks)")
        check(len(dates) == len(exp_dates) and (dates == exp_dates).all(),
              "gnn_daily.csv dates are not ascending, gap-free ISO dates in contract range")
        try:
            vals = df[NASA_COLUMNS].to_numpy(dtype=np.float64)
        except Exception as exc:
            raise CheckError(f"gnn_daily.csv: non-numeric or missing NASA values ({exc})")
        check(np.isfinite(vals).all(), "gnn_daily.csv: NaN or Inf found")
        return vals.reshape(N_NODES, days, len(NASA_COLUMNS))

    # pure csv/numpy fallback
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        check(header == header_expected,
              f"gnn_daily.csv header must be Date,Location + 18 NASA columns (got {header})")
        total = N_NODES * days
        vals = np.empty((total, len(NASA_COLUMNS)), dtype=np.float64)
        i = 0
        for row in reader:
            check(i < total, f"gnn_daily.csv has more than {total} rows")
            check(len(row) == 20, f"gnn_daily.csv: row {i + 2} must have 20 fields")
            check(row[1] == stations[i // days],
                  f"gnn_daily.csv: station block order mismatch at row {i + 2}")
            check(row[0] == expected_dates[i % days],
                  f"gnn_daily.csv: date mismatch at row {i + 2} (expected {expected_dates[i % days]}, got {row[0]})")
            try:
                vals[i] = [float(x) for x in row[2:]]
            except ValueError:
                raise CheckError(f"gnn_daily.csv: non-numeric value at row {i + 2}")
            i += 1
        check(i == total, f"gnn_daily.csv must have {total} rows (got {i})")
    check(np.isfinite(vals).all(), "gnn_daily.csv: NaN or Inf found")
    return vals.reshape(N_NODES, days, len(NASA_COLUMNS))


def _load_test_data(path: Path, stations: list[str], test_dates: list[str],
                    loc_lat: np.ndarray, loc_lon: np.ndarray) -> np.ndarray:
    """Return (72, 45, 18) float64 and verify header/order/dates/Lat-Lon."""
    header_expected = ["Date", "Location", "Latitude", "Longitude"] + NASA_COLUMNS
    try:
        import pandas as pd
    except Exception:
        pd = None

    if pd is not None:
        df = pd.read_csv(path, dtype={"Date": str, "Location": str})
        check(list(df.columns) == header_expected,
              f"test_data.csv header must be Date,Location,Latitude,Longitude + 18 NASA columns (got {list(df.columns)})")
        check(len(df) == N_NODES * TEST_DAYS, f"test_data.csv must have {N_NODES * TEST_DAYS} rows (got {len(df)})")
        loc = df["Location"].to_numpy()
        dates = df["Date"].to_numpy()
        exp_loc = np.repeat(np.asarray(stations, dtype=object), TEST_DAYS)
        exp_dates = np.tile(np.asarray(test_dates, dtype=object), N_NODES)
        check((loc == exp_loc).all(), "test_data.csv station blocks/order do not match stations.txt")
        check((dates == exp_dates).all(), "test_data.csv dates are not the 45 consecutive expected dates per station")
        try:
            lat = df["Latitude"].to_numpy(dtype=np.float64)
            lon = df["Longitude"].to_numpy(dtype=np.float64)
            vals = df[NASA_COLUMNS].to_numpy(dtype=np.float64)
        except Exception as exc:
            raise CheckError(f"test_data.csv: non-numeric or missing values ({exc})")
        check(np.allclose(lat, np.repeat(loc_lat, TEST_DAYS), rtol=0.0, atol=1e-9) and
              np.allclose(lon, np.repeat(loc_lon, TEST_DAYS), rtol=0.0, atol=1e-9),
              "test_data.csv Latitude/Longitude do not match locations.csv")
        check(np.isfinite(vals).all(), "test_data.csv: NaN or Inf found")
        return vals.reshape(N_NODES, TEST_DAYS, len(NASA_COLUMNS))

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        check(header == header_expected, f"test_data.csv header mismatch: {header}")
        rows = list(reader)
    check(len(rows) == N_NODES * TEST_DAYS, f"test_data.csv must have {N_NODES * TEST_DAYS} rows (got {len(rows)})")
    vals = np.empty((N_NODES * TEST_DAYS, len(NASA_COLUMNS)), dtype=np.float64)
    for i, row in enumerate(rows):
        check(len(row) == 22, f"test_data.csv: row {i + 2} must have 22 fields")
        si, di = i // TEST_DAYS, i % TEST_DAYS
        check(row[1] == stations[si], f"test_data.csv: station block mismatch at row {i + 2}")
        check(row[0] == test_dates[di], f"test_data.csv: date mismatch at row {i + 2}")
        try:
            lat, lon = float(row[2]), float(row[3])
            vals[i] = [float(x) for x in row[4:]]
        except ValueError:
            raise CheckError(f"test_data.csv: non-numeric value at row {i + 2}")
        check(abs(lat - loc_lat[si]) < 1e-9 and abs(lon - loc_lon[si]) < 1e-9,
              f"test_data.csv: Lat/Lon mismatch for {stations[si]}")
    check(np.isfinite(vals).all(), "test_data.csv: NaN or Inf found")
    return vals.reshape(N_NODES, TEST_DAYS, len(NASA_COLUMNS))


def _check_ranges(vals: np.ndarray, label: str, role: str) -> None:
    """Contract value checks. vals shape (..., 18) in NASA_COLUMNS order."""
    ci = {c: i for i, c in enumerate(NASA_COLUMNS)}
    check(np.isfinite(vals).all(), f"{label}: NaN or Inf found")
    check(np.all(vals[..., ci["T2M_MAX"]] > vals[..., ci["T2M_MIN"]]),
          f"{label}: found T2M_MAX <= T2M_MIN")
    check(np.all(vals[..., ci["PRECTOTCORR"]] >= 0.0), f"{label}: negative PRECTOTCORR")
    check(np.all((vals[..., ci["RH2M"]] >= 0.0) & (vals[..., ci["RH2M"]] <= 100.0)),
          f"{label}: RH2M outside [0, 100]")
    # Range columns:
    #  - fixture: within <= 0.01 as contract says (tolerance 0.011)
    #  - real NASA values are rounded to 2 decimals, so the difference between
    #    a range column and max-min can reach 0.02 (tolerance 0.021)
    #  - corrected bundle: T2M_MAX/T2M_MIN are replaced by contract while
    #    T2M_RANGE stays raw, so T2M_RANGE equality is intentionally not
    #    required here; compare_bundles() proves T2M_RANGE is unchanged from
    #    the raw twin.
    range_tol = 0.011 if role == "fixture" else 0.021
    for hi, lo, rng in [("WS10M_MAX", "WS10M_MIN", "WS10M_RANGE"),
                        ("WS50M_MAX", "WS50M_MIN", "WS50M_RANGE")]:
        diff = vals[..., ci[hi]] - vals[..., ci[lo]]
        check(np.allclose(vals[..., ci[rng]], diff, rtol=0.0, atol=range_tol),
              f"{label}: {rng} does not equal {hi} - {lo}")
    if role in ("fixture", "raw_baseline"):
        diff = vals[..., ci["T2M_MAX"]] - vals[..., ci["T2M_MIN"]]
        check(np.allclose(vals[..., ci["T2M_RANGE"]], diff, rtol=0.0, atol=range_tol),
              f"{label}: T2M_RANGE does not equal T2M_MAX - T2M_MIN")


def _read_stats_csv(path: Path, label: str) -> np.ndarray:
    header, rows = _read_csv_rows(path)
    check(header == FEATURE_ORDER, f"{label}: header must be the 14 FEATURE_ORDER names")
    check(len(rows) == 1 and len(rows[0]) == len(FEATURE_ORDER),
          f"{label}: must have 1 row x 14 columns")
    try:
        vals = np.array([float(v) for v in rows[0]], dtype=np.float64)
    except ValueError:
        raise CheckError(f"{label}: non-numeric value")
    check(np.isfinite(vals).all(), f"{label}: NaN/Inf found")
    return vals


def _master_order_note(stations: list[str]) -> dict:
    """Optional: verify station order matches station_master.csv when available."""
    if not STATION_MASTER.is_file():
        return {"checked": False, "reason": "station_master.csv not present"}
    header, rows = _read_csv_rows(STATION_MASTER)
    check("station_name" in header, "station_master.csv has no station_name column")
    i_name = header.index("station_name")
    order = {}
    for idx, r in enumerate(rows):
        if len(r) > i_name and r[i_name] not in order:
            order[r[i_name]] = idx
    missing = [s for s in stations if s not in order]
    check(not missing, f"stations.txt names missing from station_master.csv: {missing[:5]}")
    pos = [order[s] for s in stations]
    check(all(pos[i] < pos[i + 1] for i in range(len(pos) - 1)),
          "stations.txt is not in station_master.csv order")
    return {"checked": True, "positions": [pos[0], pos[-1]]}


# --------------------------------------------------------------------------
# Cross-bundle check: corrected vs raw differ ONLY in the two target columns
# --------------------------------------------------------------------------
def compare_bundles(corrected_dir, raw_dir) -> dict:
    corrected = Path(corrected_dir)
    raw = Path(raw_dir)
    check((corrected / "manifest.json").is_file() and (raw / "manifest.json").is_file(),
          "compare_bundles: both bundles need manifest.json")
    mc = json.loads((corrected / "manifest.json").read_text(encoding="utf-8"))
    mr = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    check(mc.get("bundle_role") == "production", "corrected bundle manifest bundle_role must be 'production'")
    check(mr.get("bundle_role") == "raw_baseline", "raw bundle manifest bundle_role must be 'raw_baseline'")

    for name in ("stations.txt", "locations.csv"):
        check((corrected / name).is_file() and (raw / name).is_file(), f"missing {name} in bundle")
        check(sha256_file(corrected / name) == sha256_file(raw / name),
              f"{name}: corrected and raw twin differ (must be identical)")

    targets = {"T2M_MAX", "T2M_MIN"}
    summary = {"gnn_daily": {}, "test_data": {}, "stats_non_target_identical": True}

    try:
        import pandas as pd
    except Exception:
        pd = None

    for fname, key in (("gnn_daily.csv", "gnn_daily"), ("test_data.csv", "test_data")):
        if pd is not None:
            dfc = pd.read_csv(corrected / fname, usecols=NASA_COLUMNS)
            dfr = pd.read_csv(raw / fname, usecols=NASA_COLUMNS)
            check(len(dfc) == len(dfr), f"{fname}: corrected and raw row counts differ")
            for col in NASA_COLUMNS:
                a = dfc[col].to_numpy(dtype=np.float64)
                b = dfr[col].to_numpy(dtype=np.float64)
                if col in targets:
                    n_diff = int(np.sum(a != b))
                    check(n_diff > 0, f"{fname}: {col} is identical between corrected and raw")
                    summary[key][col] = n_diff
                else:
                    check(np.array_equal(a, b),
                          f"{fname}: non-target column {col} differs between corrected and raw")
        else:
            with open(corrected / fname, newline="", encoding="utf-8") as fc, \
                    open(raw / fname, newline="", encoding="utf-8") as fr:
                rc = csv.reader(fc)
                rr = csv.reader(fr)
                hc = next(rc)
                hr = next(rr)
                check(hc == hr, f"{fname}: headers differ between corrected and raw")
                idx = {c: hc.index(c) for c in NASA_COLUMNS}
                diff = {t: 0 for t in targets}
                n = 0
                for row_c, row_r in zip(rc, rr):
                    n += 1
                    for col in NASA_COLUMNS:
                        if col in targets:
                            if row_c[idx[col]] != row_r[idx[col]]:
                                diff[col] += 1
                        else:
                            check(row_c[idx[col]] == row_r[idx[col]],
                                  f"{fname}: non-target column {col} differs between corrected and raw")
                check(next(rc, None) is None and next(rr, None) is None,
                      f"{fname}: corrected and raw row counts differ")
                summary[key] = diff

    # Non-target stats must be identical (same non-target values -> same stats)
    for fname in ("mean_values.csv", "std_values.csv"):
        hc, rcs = _read_csv_rows(corrected / fname)
        hr, rrs = _read_csv_rows(raw / fname)
        check(hc == hr == FEATURE_ORDER, f"{fname}: stats header mismatch")
        vc = np.array([float(v) for v in rcs[0]])
        vr = np.array([float(v) for v in rrs[0]])
        for i, col in enumerate(FEATURE_ORDER):
            if col not in targets:
                check(abs(vc[i] - vr[i]) <= 1e-12,
                      f"{fname}: non-target stat {col} differs between corrected and raw")
    return summary


# --------------------------------------------------------------------------
# Main bundle validation
# --------------------------------------------------------------------------
def verify_bundle(bundle_dir, companion=None, check_hashes=True) -> dict:
    bundle = Path(bundle_dir)
    check(bundle.is_dir(), f"bundle folder not found: {bundle}")
    manifest_path = bundle / "manifest.json"
    check(manifest_path.is_file(), "manifest.json is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CheckError(f"manifest.json is not valid JSON: {exc}")

    role = manifest.get("bundle_role")
    check(role in ("production", "raw_baseline", "fixture"),
          f"manifest bundle_role must be production/raw_baseline/fixture (got {role!r})")
    is_fixture = role == "fixture"

    # ---- manifest identity / flags ---------------------------------------
    check(manifest.get("schema_version") == "1.2", "manifest.schema_version must be '1.2'")
    if is_fixture:
        check(manifest.get("bundle_name") == "gnn_ready_fixture",
              "fixture manifest bundle_name must be 'gnn_ready_fixture'")
        check(manifest.get("synthetic") is True and manifest.get("not_for_science") is True and
              manifest.get("fixture_label") == "NOT FOR SCIENCE",
              "fixture manifest must declare synthetic=true, not_for_science=true, fixture_label='NOT FOR SCIENCE'")
    else:
        expected_name = "gnn_ready" if role == "production" else "gnn_ready_raw_baseline"
        check(manifest.get("bundle_name") == expected_name,
              f"{role} manifest bundle_name must be '{expected_name}'")
        check(manifest.get("synthetic") is False and manifest.get("not_for_science") is False,
              "real bundle manifest must declare synthetic=false and not_for_science=false")
        check(not manifest.get("fixture_label"), "real bundle manifest must not carry fixture_label")
    check(isinstance(manifest.get("created"), str) and manifest.get("created"),
          "manifest.created must be an ISO date string")
    check(isinstance(manifest.get("generator"), str) and manifest.get("generator"),
          "manifest.generator must be a non-empty string")
    check(manifest.get("seed") == 42, "manifest.seed must be 42 (deterministic seed)")

    stations = manifest.get("stations")
    check(manifest.get("node_count") == N_NODES and isinstance(stations, list) and len(stations) == N_NODES,
          "manifest node_count/stations must be 72")
    check(all(isinstance(s, str) and s for s in stations) and len(set(stations)) == N_NODES,
          "manifest.stations must contain 72 unique non-empty names")
    check(manifest.get("feature_order") == FEATURE_ORDER, "manifest.feature_order differs from FEATURE_ORDER")
    check(manifest.get("target_idx") == TARGET_IDX and manifest.get("target_names") == TARGET_NAMES,
          "manifest target_idx/target_names differ from the contract")
    check(manifest.get("nasa_columns") == NASA_COLUMNS, "manifest.nasa_columns differs from the contract")

    # ---- dates, splits, windows ------------------------------------------
    dr = manifest.get("date_range", {})
    check(isinstance(dr, dict) and isinstance(dr.get("days"), int) and dr["days"] > 0,
          "manifest.date_range must have start/end/days")
    try:
        snap_dates = _date_span(dr["start"], dr["days"])
    except Exception as exc:
        raise CheckError(f"manifest.date_range.start is not ISO date: {exc}")
    check(dr.get("end") == snap_dates[-1].isoformat(),
          "manifest.date_range.end is inconsistent with start + days")
    if not is_fixture:
        check(dr == REAL_EXPECTED["date_range"], f"manifest date_range must be {REAL_EXPECTED['date_range']}")

    splits = manifest.get("splits", {})
    check(isinstance(splits, dict), "manifest.splits must be an object")
    offset = 0
    for name in ("train", "val", "test"):
        sp = splits.get(name, {})
        days = sp.get("days")
        check(isinstance(days, int) and days > 0, f"manifest splits.{name}.days must be positive int")
        exp = {"start": snap_dates[offset].isoformat(),
               "end": snap_dates[offset + days - 1].isoformat(), "days": days}
        check(sp == exp, f"manifest splits.{name} must be {exp} (got {sp})")
        if not is_fixture:
            check(sp == REAL_EXPECTED["splits"][name],
                  f"manifest splits.{name} must be {REAL_EXPECTED['splits'][name]}")
        offset += days
    check(offset == dr["days"], "manifest splits must cover all date_range days")

    win = manifest.get("windows", {})
    check(win.get("input_days") == INPUT_DAYS and win.get("horizon_days") == HORIZON_DAYS,
          f"manifest.windows must be input_days={INPUT_DAYS}, horizon_days={HORIZON_DAYS}")
    for name in ("train", "val", "test"):
        exp_w = max(0, splits[name]["days"] - INPUT_DAYS - HORIZON_DAYS + 1)
        check(win.get(name) == exp_w, f"manifest windows.{name} must be {exp_w}")
    if not is_fixture:
        check(win == REAL_EXPECTED["windows"], f"manifest windows must be {REAL_EXPECTED['windows']}")

    td = manifest.get("test_data", {})
    test_start = snap_dates[-1] + dt.timedelta(days=1)
    check(td.get("days") == TEST_DAYS, f"manifest test_data.days must be {TEST_DAYS}")
    test_dates = _date_span(test_start.isoformat(), TEST_DAYS)
    exp_td = {"rows": N_NODES * TEST_DAYS, "days": TEST_DAYS,
              "start": test_dates[0].isoformat(), "end": test_dates[-1].isoformat()}
    check(td == exp_td, f"manifest test_data must be {exp_td} (got {td})")
    if not is_fixture:
        check(td == REAL_EXPECTED["test_data"], f"manifest test_data must be {REAL_EXPECTED['test_data']}")

    stats_meta = manifest.get("stats", {})
    check(stats_meta.get("ddof") == 1 and stats_meta.get("train_only") is True and
          stats_meta.get("pooled_nodes") == N_NODES,
          "manifest stats must declare ddof=1, train_only=true, pooled_nodes=72")

    corr_meta = manifest.get("correction", {})
    if role == "production":
        check(corr_meta.get("applied") is True, "corrected bundle manifest correction.applied must be true")
    else:
        check(corr_meta.get("applied") is False, f"{role} manifest correction.applied must be false")
    check(isinstance(manifest.get("graph"), dict) and isinstance(manifest.get("model"), dict),
          "manifest must contain graph and model objects")

    # ---- files list + hashes --------------------------------------------
    entries = manifest.get("files")
    check(isinstance(entries, list) and len(entries) > 0, "manifest.files must be a non-empty list")
    names = [e.get("name") for e in entries]
    if is_fixture:
        check(names == FILES_ALL, f"fixture manifest.files must list the 10 contract files in order: {FILES_ALL}")
    else:
        check(names[:7] == FILES_1_7,
              f"manifest.files must list files 1-7 in contract order: {FILES_1_7}")
        extra = names[7:]
        check(extra == FILES_8_10[:len(extra)],
              f"manifest.files extra entries must be files 8-10 in order (got {extra})")
    by_name = {e["name"]: e for e in entries}
    check(len(by_name) == len(entries), "manifest.files has duplicate names")

    sha_count = 0
    for name in names:
        p = bundle / name
        check(p.is_file(), f"missing contract file: {name}")
        listed = by_name[name].get("sha256")
        check(isinstance(listed, str) and len(listed) == 64,
              f"manifest: bad sha256 entry for {name}")
        if check_hashes:
            actual = sha256_file(p)
            check(actual == listed, f"{name}: SHA-256 mismatch (manifest {listed}, actual {actual})")
            sha_count += 1

    meta7 = {k: by_name.get(k, {}) for k in FILES_1_7}

    # ---- file 1: stations.txt -------------------------------------------
    raw_text = (bundle / "stations.txt").read_text(encoding="utf-8")
    check(raw_text.endswith("\n"), "stations.txt must end with a newline")
    lines = raw_text.splitlines()
    check(lines == stations, "stations.txt must contain exactly the manifest stations, one per line, in order")
    check(all(line and line.strip() == line for line in lines), "stations.txt has blank or padded lines")
    check(len(lines) == N_NODES and len(set(lines)) == N_NODES, "stations.txt must have 72 unique names")
    check(meta7["stations.txt"].get("rows") == N_NODES, "manifest: stations.txt rows must be 72")
    master_note = {"checked": False, "reason": "fixture"} if is_fixture else _master_order_note(stations)

    # ---- file 2: locations.csv ------------------------------------------
    header, rows = _read_csv_rows(bundle / "locations.csv")
    check(header == ["Location", "Latitude", "Longitude", "Altitude"],
          f"locations.csv header must be Location,Latitude,Longitude,Altitude (got {header})")
    check(len(rows) == N_NODES and all(len(r) == 4 for r in rows),
          "locations.csv must have 72 rows x 4 fields")
    check([r[0] for r in rows] == stations, "locations.csv: Location order differs from stations.txt")
    try:
        lat = np.array([float(r[1]) for r in rows], dtype=np.float64)
        lon = np.array([float(r[2]) for r in rows], dtype=np.float64)
        alt = np.array([float(r[3]) for r in rows], dtype=np.float64)
    except ValueError:
        raise CheckError("locations.csv: non-numeric coordinate")
    check(np.isfinite(lat).all() and np.isfinite(lon).all() and np.isfinite(alt).all(),
          "locations.csv: NaN/Inf coordinates")
    check((lat > 26.0).all() and (lat < 31.0).all(), "locations.csv: Latitude outside plausible Nepal range")
    check((lon > 80.0).all() and (lon < 89.0).all(), "locations.csv: Longitude outside plausible Nepal range")
    check((alt > 60.0).all() and (alt < 9000.0).all(), "locations.csv: Altitude outside plausible Nepal range")
    check(meta7["locations.csv"].get("rows") == N_NODES, "manifest: locations.csv rows must be 72")
    _columns_ok(meta7["locations.csv"].get("columns"), header, 4, "locations.csv")

    # ---- file 3: gnn_daily.csv ------------------------------------------
    if is_fixture:
        daily_days = dr["days"]
        daily_start = dr["start"]
        daily_end = dr["end"]
    else:
        daily_days = REAL_EXPECTED["gnn_daily_days"]
        daily_start = REAL_EXPECTED["gnn_daily_start"]
        daily_end = REAL_EXPECTED["gnn_daily_end"]
    daily_dates = [d.isoformat() for d in _date_span(daily_start, daily_days)]
    check(daily_dates[-1] == daily_end, "internal error: gnn_daily date grid end mismatch")
    daily = _load_daily(bundle / "gnn_daily.csv", stations, daily_days, daily_dates)
    _check_ranges(daily, "gnn_daily.csv", role)
    check(meta7["gnn_daily.csv"].get("rows") == N_NODES * daily_days,
          f"manifest: gnn_daily.csv rows must be {N_NODES * daily_days}")
    _columns_ok(meta7["gnn_daily.csv"].get("columns"),
                ["Date", "Location"] + NASA_COLUMNS, 2 + len(NASA_COLUMNS), "gnn_daily.csv")
    if meta7["gnn_daily.csv"].get("days") is not None:
        check(meta7["gnn_daily.csv"]["days"] == daily_days, "manifest: gnn_daily.csv days metadata mismatch")
    if meta7["gnn_daily.csv"].get("date_start") is not None:
        check(meta7["gnn_daily.csv"]["date_start"] == daily_start and
              meta7["gnn_daily.csv"].get("date_end") == daily_end,
              "manifest: gnn_daily.csv date metadata mismatch")

    # ---- files 4-5: train-only pooled stats (ddof=1) --------------------
    feat_idx = [NASA_COLUMNS.index(c) for c in FEATURE_ORDER]
    snap_days = dr["days"]
    train_days = splits["train"]["days"]
    daily_feats = np.transpose(daily[:, :snap_days, :][:, :, feat_idx], (1, 0, 2))  # (snap, node, 14)
    train_flat = daily_feats[:train_days].reshape(-1, len(FEATURE_ORDER)).astype(np.float64)
    mean_calc = train_flat.mean(axis=0, dtype=np.float64)
    std_calc = train_flat.std(axis=0, ddof=1, dtype=np.float64)
    std_ddof0 = train_flat.std(axis=0, ddof=0, dtype=np.float64)
    check(np.all(std_calc > 0), "gnn_daily.csv: zero-variance feature in the training split")

    mean_csv = _read_stats_csv(bundle / "mean_values.csv", "mean_values.csv")
    std_csv = _read_stats_csv(bundle / "std_values.csv", "std_values.csv")
    check(np.allclose(mean_csv, mean_calc, rtol=0.0, atol=1e-9),
          "mean_values.csv does not equal the train-days mean of gnn_daily.csv (all 72 nodes)")
    check(np.allclose(std_csv, std_calc, rtol=0.0, atol=1e-9),
          "std_values.csv does not equal the train-days sample std (ddof=1) of gnn_daily.csv")
    check(not np.allclose(std_csv, std_ddof0, rtol=0.0, atol=1e-6),
          "std_values.csv looks like ddof=0, but the contract requires ddof=1")
    for fname in ("mean_values.csv", "std_values.csv"):
        check(meta7[fname].get("rows") == 1, f"manifest: {fname} rows must be 1")
        _columns_ok(meta7[fname].get("columns"), FEATURE_ORDER, len(FEATURE_ORDER), fname)

    # ---- file 6: snapshots.npy ------------------------------------------
    snap = np.load(bundle / "snapshots.npy", allow_pickle=False)
    check(snap.dtype == np.float32, f"snapshots.npy dtype must be float32 (got {snap.dtype})")
    check(snap.shape == (snap_days, N_NODES, len(FEATURE_ORDER)),
          f"snapshots.npy shape must be ({snap_days}, 72, 14) (got {snap.shape})")
    check(np.isfinite(snap).all(), "snapshots.npy: NaN or Inf found")
    expected_snap = ((daily_feats - mean_calc[None, None, :]) / std_calc[None, None, :]).astype(np.float32)
    check(np.allclose(snap, expected_snap, rtol=1e-5, atol=1e-5),
          "snapshots.npy is not (gnn_daily train-stats normalized) in (day, station, feature) order")
    snap_train = snap[:train_days].astype(np.float64).reshape(-1, len(FEATURE_ORDER))
    check(np.all(np.abs(snap_train.mean(axis=0)) < 1e-3),
          "snapshots.npy: train-slice per-feature mean is not ~0")
    check(np.all(np.abs(snap_train.std(axis=0, ddof=1) - 1.0) < 1e-3),
          "snapshots.npy: train-slice per-feature std is not ~1 (ddof=1)")
    check(meta7["snapshots.npy"].get("shape") == [snap_days, N_NODES, len(FEATURE_ORDER)] and
          meta7["snapshots.npy"].get("dtype") == "float32",
          "manifest: snapshots.npy shape/dtype metadata is wrong")

    # ---- file 7: test_data.csv ------------------------------------------
    test_vals = _load_test_data(bundle / "test_data.csv", stations,
                                [d.isoformat() for d in test_dates], lat, lon)
    _check_ranges(test_vals, "test_data.csv", role)
    ci = {c: i for i, c in enumerate(NASA_COLUMNS)}
    check(test_vals[..., ci["T2M"]].min() > -40.0 and test_vals[..., ci["T2M"]].max() < 60.0,
          "test_data.csv: T2M outside plausible raw values")
    # Real NASA POWER PS is in kPa (~60-105) while the synthetic fixture uses
    # ~1000; only the fixture is checked against the fixture range.
    if is_fixture:
        check(test_vals[..., ci["PS"]].min() > 300.0 and test_vals[..., ci["PS"]].max() < 1100.0,
              "test_data.csv: PS outside plausible raw values")
    check(float(test_vals[..., ci["T2M"]].std(ddof=0)) > 1.5,
          "test_data.csv: T2M looks normalized; it must hold raw values")
    check(meta7["test_data.csv"].get("rows") == N_NODES * TEST_DAYS,
          f"manifest: test_data.csv rows must be {N_NODES * TEST_DAYS}")
    _columns_ok(meta7["test_data.csv"].get("columns"),
                ["Date", "Location", "Latitude", "Longitude"] + NASA_COLUMNS,
                4 + len(NASA_COLUMNS), "test_data.csv")

    # ---- cross-bundle: only T2M_MAX / T2M_MIN may differ ----------------
    cross = None
    companion_dir = None
    if companion is not None:
        companion_dir = Path(companion)
    elif not is_fixture:
        sib_name = "gnn_ready_raw_baseline" if role == "production" else "gnn_ready"
        sib = bundle.parent / sib_name
        if (sib / "manifest.json").is_file():
            companion_dir = sib
    if not is_fixture and companion_dir is not None and (companion_dir / "manifest.json").is_file():
        if role == "production":
            cross = compare_bundles(bundle, companion_dir)
        else:
            cross = compare_bundles(companion_dir, bundle)
    elif is_fixture and companion_dir is not None:
        # fixture is never compared against a raw twin
        cross = None

    return {
        "bundle": str(bundle),
        "bundle_role": role,
        "stations": len(stations),
        "days": snap_days,
        "gnn_daily_days": daily_days,
        "windows": [win["train"], win["val"], win["test"]],
        "hashes_verified": sha_count,
        "files_checked": len(names),
        "cross_bundle": cross,
        "cross_bundle_checked": cross is not None,
        "master_order": master_note,
        "stats": {"mean": mean_csv, "std": std_csv},
        "target_consistency": {
            "gnn_daily_min_max_gap": float((daily[..., ci["T2M_MAX"]] - daily[..., ci["T2M_MIN"]]).min()),
            "test_min_max_gap": float((test_vals[..., ci["T2M_MAX"]] - test_vals[..., ci["T2M_MIN"]]).min()),
        },
        "correction_applied": bool(corr_meta.get("applied")),
        "manifest": manifest,
    }


def _mark_verified(bundle_dir):
    p = Path(bundle_dir) / "manifest.json"
    manifest = json.loads(p.read_text(encoding="utf-8"))
    manifest["validator"] = {
        "status": "verified",
        "tool": "MLAI_PROJECT/gnn_ready_export/validate_bundle.py",
        "checked": dt.date.today().isoformat(),
    }
    p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Validate a Path B gnn_ready bundle against contract v1.2.")
    parser.add_argument("--bundle", required=True, help="path to bundle folder (e.g. .../gnn_ready)")
    parser.add_argument("--companion", default=None,
                        help="optional path to the other bundle (auto-detected sibling by default)")
    parser.add_argument("--no-hashes", action="store_true", help="skip SHA-256 verification (debug only)")
    parser.add_argument("--mark-verified", action="store_true",
                        help="after a PASS on a real bundle, write manifest.validator.status='verified'")
    args = parser.parse_args(argv)
    try:
        info = verify_bundle(args.bundle, companion=args.companion, check_hashes=not args.no_hashes)
    except CheckError as exc:
        print(f"FAIL: {exc}")
        return 1

    if args.mark_verified:
        if info["bundle_role"] == "fixture":
            print("NOTE: fixture manifest is frozen; not marking verified.")
        else:
            _mark_verified(args.bundle)

    print(f"PASS  bundle is contract-valid: {info['bundle']}")
    print(f"      role={info['bundle_role']}  stations={info['stations']}  snapshot_days={info['days']}  "
          f"gnn_daily_days={info['gnn_daily_days']}")
    print(f"      windows(train,val,test)={info['windows']}  files={info['files_checked']}  "
          f"sha256 verified={info['hashes_verified']}")
    if info["master_order"].get("checked"):
        print(f"      station_master order: OK (positions {info['master_order']['positions'][0]}.."
              f"{info['master_order']['positions'][-1]})")
    if info["cross_bundle_checked"]:
        cb = info["cross_bundle"]
        print("      cross-bundle: only T2M_MAX/T2M_MIN differ; all other columns identical  "
              f"(daily diffs: {cb['gnn_daily']}, test diffs: {cb['test_data']})")
    elif info["bundle_role"] != "fixture":
        print("      cross-bundle: companion not found (run both bundles side by side to check corrected-vs-raw)")
    print(f"      target check: min(T2M_MAX - T2M_MIN) = {info['target_consistency']['gnn_daily_min_max_gap']:.4f} C "
          f"(gnn_daily), {info['target_consistency']['test_min_max_gap']:.4f} C (test_data)")
    if args.mark_verified and info["bundle_role"] != "fixture":
        print("      manifest.validator status set to verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
