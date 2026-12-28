#!/usr/bin/env python
"""Step A4: refit the portable LightGBM and apply the MLAI temperature correction.

Model: LightGBMRegressor without station_id.
  features: T2M, PRECTOTCORR, elevation, month, sin_doy, cos_doy, variable_cat
            (variable_cat: precip=0, tmax=1, tmin=2; sin/cos use 2*pi*doy/365)
  target:   error = T2M - ground-truth station value (18 DHM stations)
  params:   500 trees, learning_rate 0.05, max_depth 8, num_leaves 31, seed 42
  corrected value = T2M - predicted_error  (mapped back to T2M_MAX for tmax and
                    T2M_MIN for tmin; every other column stays raw)

Hold-out check: train <= 2014, test >= 2015.
Outputs (MLAI_PROJECT/work/, gitignored):
  gnn_daily_corrected.csv       1,139,400 x 20 (only T2M_MAX/T2M_MIN replaced)
  corrections_audit.csv         2,278,800 x 8 audit rows
  correction_model_portable.pkl final refit model

Usage (from any directory):
    python MLAI_PROJECT/gnn_ready_export/correction.py
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = REPO_ROOT / "MLAI_PROJECT" / "work"
SOURCE_CSV = REPO_ROOT / "MLAI_PROJECT" / "data" / "processed" / "corrected" / "corrected_temperature_all_stations.csv"

VAR_MAP = {"precip": 0, "tmax": 1, "tmin": 2}
FEATURE_COLS = ["T2M", "PRECTOTCORR", "elevation", "month", "sin_doy", "cos_doy", "variable_cat"]
PARAMS = dict(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=8,
    num_leaves=31,
    random_state=42,
    verbosity=-1,
)


def main() -> None:
    t_start = time.time()
    print("=" * 60)
    print("STEP A4: Train portable LightGBM + apply temperature correction")
    print("=" * 60)

    # 1. Load training data (18 DHM stations, tmax/tmin only)
    print("\n1. Loading corrected_temperature_all_stations.csv...")
    corr = pd.read_csv(SOURCE_CSV)
    print(f"   Full shape: {corr.shape}")
    print(f"   Variables: {corr['variable'].value_counts().to_dict()}")
    print(f"   Date range: {corr['Date'].min()} to {corr['Date'].max()}")

    corr_temp = corr[corr["variable"].isin(["tmax", "tmin"])].copy()
    corr_temp["variable_cat"] = corr_temp["variable"].map(VAR_MAP).astype(int)
    print(f"   tmax/tmin rows: {len(corr_temp)}; stations (DHM): {corr_temp['station_id'].nunique()}")

    # 2. Hold-out evaluation (train <= 2014, test >= 2015)
    print("\n2. Hold-out evaluation (train <= 2014, test >= 2015)...")
    years = pd.to_datetime(corr_temp["Date"]).dt.year
    train_mask = years <= 2014
    test_mask = years >= 2015
    print(f"   Train rows: {int(train_mask.sum())}, Test rows: {int(test_mask.sum())}")

    t0 = time.time()
    model_eval = lgb.LGBMRegressor(**PARAMS)
    model_eval.fit(corr_temp.loc[train_mask, FEATURE_COLS], corr_temp.loc[train_mask, "error"])
    print(f"   Fit time: {time.time() - t0:.1f}s")

    pred_te = model_eval.predict(corr_temp.loc[test_mask, FEATURE_COLS])
    y_te = corr_temp.loc[test_mask, "error"]
    mae = float(np.mean(np.abs(pred_te - y_te)))
    r2 = float(1 - np.sum((y_te - pred_te) ** 2) / np.sum((y_te - y_te.mean()) ** 2))
    print(f"   Portable model hold-out MAE: {mae:.4f} C")
    print(f"   Portable model hold-out R2 : {r2:.4f}")

    ref = corr_temp.loc[test_mask]
    mae_ref = float(np.mean(np.abs(ref["predicted_error"] - ref["error"])))
    r2_ref = float(1 - np.sum((ref["error"] - ref["predicted_error"]) ** 2)
                   / np.sum((ref["error"] - ref["error"].mean()) ** 2))
    print(f"   Reference (CSV predicted_error) hold-out MAE: {mae_ref:.4f}, R2: {r2_ref:.4f}")

    # 3. Refit final portable model on all DHM data (no station_id)
    print("\n3. Refitting final portable model on all DHM data...")
    t0 = time.time()
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(corr_temp[FEATURE_COLS], corr_temp["error"])
    print(f"   Fit time: {time.time() - t0:.1f}s")

    model_path = WORK_DIR / "correction_model_portable.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"   Saved model: {model_path}")

    # 4. Load raw_72 and build inference rows (vectorized)
    print("\n4. Loading raw_72.csv and building inference rows...")
    raw = pd.read_csv(WORK_DIR / "raw_72.csv")
    print(f"   raw_72 shape: {raw.shape}")

    loc_df = pd.read_csv(WORK_DIR / "locations.csv")
    elev_map = dict(zip(loc_df["Location"], loc_df["Altitude"]))
    raw["elevation"] = raw["Location"].map(elev_map)
    assert raw["elevation"].notna().all(), "missing elevation for some rows"

    n = len(raw)
    inf = pd.concat([raw, raw], ignore_index=True)
    inf["variable"] = ["tmax"] * n + ["tmin"] * n
    inf["variable_cat"] = inf["variable"].map(VAR_MAP).astype(int)
    dates = pd.to_datetime(inf["Date"])
    doy = dates.dt.day_of_year
    inf["month"] = dates.dt.month
    inf["sin_doy"] = np.sin(2 * np.pi * doy / 365.0)
    inf["cos_doy"] = np.cos(2 * np.pi * doy / 365.0)
    assert len(inf) == 2 * n

    # 5. Predict error and corrected = T2M - error_hat
    print("\n5. Predicting errors...")
    X_inf = pd.DataFrame({
        "T2M": inf["T2M"].values,
        "PRECTOTCORR": inf["PRECTOTCORR"].values,
        "elevation": inf["elevation"].values,
        "month": inf["month"].values,
        "sin_doy": inf["sin_doy"].values,
        "cos_doy": inf["cos_doy"].values,
        "variable_cat": inf["variable_cat"].values,
    })
    t0 = time.time()
    y_hat = model.predict(X_inf)
    print(f"   Prediction time: {time.time() - t0:.1f}s")
    inf["predicted_error"] = y_hat
    inf["corrected_value"] = inf["T2M"] - inf["predicted_error"]

    # 6. Map back to T2M_MAX / T2M_MIN only; keep all other columns raw
    print("\n6. Mapping corrections back to T2M_MAX / T2M_MIN...")
    corrected_df = raw.drop(columns=["elevation"]).copy()
    corrected_df["T2M_MAX"] = inf["corrected_value"].values[:n]
    corrected_df["T2M_MIN"] = inf["corrected_value"].values[n:]

    out_path = WORK_DIR / "gnn_daily_corrected.csv"
    corrected_df.to_csv(out_path, index=False)
    print(f"   Saved: {out_path} shape={corrected_df.shape}")

    # 7. Save audit CSV
    print("\n7. Saving corrections audit CSV...")
    audit = pd.DataFrame({
        "Location": inf["Location"].values,
        "Date": inf["Date"].values,
        "variable": inf["variable"].values,
        "T2M": inf["T2M"].values,
        "PRECTOTCORR": inf["PRECTOTCORR"].values,
        "elevation": inf["elevation"].values,
        "predicted_error": inf["predicted_error"].values,
        "corrected_value": inf["corrected_value"].values,
    })
    audit_path = WORK_DIR / "corrections_audit.csv"
    audit.to_csv(audit_path, index=False)
    print(f"   Saved: {audit_path} shape={audit.shape}")

    # 8. Validation
    print("\n8. Validation...")
    raw_no_elev = raw.drop(columns=["elevation"])
    changed_cols = [c for c in raw_no_elev.columns
                    if c not in ("T2M_MAX", "T2M_MIN") and not raw_no_elev[c].equals(corrected_df[c])]
    print(f"   Other columns modified (should be []): {changed_cols}")
    assert changed_cols == [], f"non-target columns modified: {changed_cols}"
    bad = int((corrected_df["T2M_MAX"] <= corrected_df["T2M_MIN"]).sum())
    print(f"   Rows with corrected T2M_MAX <= T2M_MIN: {bad}")
    assert bad == 0, "corrected T2M_MAX <= T2M_MIN rows found"
    assert corrected_df.shape == (n, 20), corrected_df.shape

    d_max = corrected_df["T2M_MAX"] - raw["T2M_MAX"]
    d_min = corrected_df["T2M_MIN"] - raw["T2M_MIN"]
    print(f"   T2M_MAX delta: mean={d_max.mean():.3f}, std={d_max.std():.3f}, "
          f"min={d_max.min():.2f}, max={d_max.max():.2f}")
    print(f"   T2M_MIN delta: mean={d_min.mean():.3f}, std={d_min.std():.3f}, "
          f"min={d_min.min():.2f}, max={d_min.max():.2f}")

    print(f"\nTotal time: {time.time() - t_start:.1f}s")
    print("=" * 60)
    print("STEP A4 COMPLETE")
    print(f"Hold-out MAE: {mae:.4f} C, R2: {r2:.4f}")
    print(f"Outputs: {out_path}")
    print(f"         {audit_path}")
    print(f"         {model_path}")


if __name__ == "__main__":
    main()
