# Path B Export Report — Part A (72-station `gnn_ready` bundles)

**Branch:** `feat/part-a-mlai-export`
**Contract:** `contract/GNN_READY_CONTRACT.md` v1.2 (frozen)
**Status:** A6 complete — both bundles validated and marked `validator.status = "verified"`.

## 1. Summary

| Bundle | Role | Location (gitignored) | Files |
|---|---|---|---|
| `gnn_ready` | `production` (corrected) | `MLAI_PROJECT/gnn_ready_export/gnn_ready/` | files 1–7 + `manifest.json` |
| `gnn_ready_raw_baseline` | `raw_baseline` (raw twin) | `MLAI_PROJECT/gnn_ready_export/gnn_ready_raw_baseline/` | files 1–7 + `manifest.json` |

Both bundles pass `MLAI_PROJECT/gnn_ready_export/validate_bundle.py` and the
10 committed root contract tests; the synthetic fixture still passes
`tools/verify_fixture.py`. Files 8–10 (`edge_index.pt`, `edge_weights.pt`,
`model_gnn.pth`) belong to Person B and are not in these bundles: both manifests
keep `graph: {"status": "pending"}` and `model: {"status": "pending"}`, and
`manifest.files` lists only files 1–7.

For deployment outside Git, the two bundles are shipped in the handoff archive
`Path_A_A5_gnn_ready_bundles_for_PersonB.zip` (created outside the repo; never
committed). Inside the repo, the generated bundles live only in the gitignored
`MLAI_PROJECT/gnn_ready_export/` folder.

## 2. Data facts

| Item | Value |
|---|---|
| Stations (nodes) | 72 |
| Days per station (`gnn_daily.csv`) | 15,825 |
| `gnn_daily.csv` rows × columns | 1,139,400 × 20 (`Date`, `Location` + 18 NASA POWER columns) |
| `gnn_daily.csv` contract date range | 1981-01-01 → 2024-04-29 |
| Snapshot span (`snapshots.npy`) | 1981-01-01 → 2023-12-11, 15,685 days |
| `snapshots.npy` shape / dtype | `(15685, 72, 14)`, `float32` |
| `mean_values.csv` / `std_values.csv` | 1 × 14 each, train-only pooled stats, `ddof = 1` |
| `test_data.csv` | 3,240 rows × 22 cols (72 × 45 days), 2023-12-12 → 2024-01-25, raw values |
| `FEATURE_ORDER` | 14 features: `T2M, T2MWET, TS, T2M_MAX, T2M_MIN, RH2M, PRECTOTCORR, PS, WS10M, WS10M_MAX, WS10M_MIN, WS50M, WS50M_MAX, WS50M_MIN` |
| `TARGET_IDX` / targets | `[3, 4]` → `T2M_MAX`, `T2M_MIN` |
| Windows | 43 input days → 7 forecast days |

### Splits and windows

| Split | Dates | Days | Windows (days − 43 − 7 + 1) |
|---|---|---|---|
| train | 1981-01-01 → 2022-12-31 | 15,340 | 15,291 |
| val | 2023-01-01 → 2023-06-30 | 181 | 132 |
| test | 2023-07-01 → 2023-12-11 | 164 | 115 |
| `test_data.csv` (forecast smoke) | 2023-12-12 → 2024-01-25 | 45 | — |

### Date alignment caveat (recorded, not hidden)

The source NASA table (`MLAI_PROJECT/work/raw_72.csv`, extracted from
`merged_df.csv`) actually runs **1981-01-04 → 2024-05-02** — the same 15,825
consecutive days, offset by 3 days from the contract grid. To honour the
contract's fixed splits and dates, `build_bundle.py` maps the rows positionally
onto the contract grid **1981-01-01 → 2024-04-29** (i.e. source date minus
3 days). Person B should know this if comparing against raw NASA files by date.

## 3. Station selection and locations

- Source: `MLAI_PROJECT/data/processed/ground/station_master.csv` (320 rows,
  preserves GNN node order) and `clean_station_master_72.csv` (72 rows).
- Matching: **exact station name, case-sensitive**; the 72 are kept in their
  `station_master.csv` order (positions 1..306), **not alphabetized**. All 72
  names exist in `station_master.csv` and in `merged_df.csv`.
- `stations.txt`: 72 unique names, one per line (`Bejapur` first, `Seri` last).
- `locations.csv`: 72 rows, header `Location,Latitude,Longitude,Altitude`
  (metres), same order as `stations.txt`, no blanks:
  Latitude 26.60–29.82° N, Longitude 80.09–86.55° E, Altitude 109–3,887 m.
- `MLAI_PROJECT/gnn_ready_export/select_stations.py` reproduces
  `stations.txt` and `locations.csv` byte-for-byte from those sources.

## 4. Portable correction refit (A4)

- Training source: `MLAI_PROJECT/data/processed/corrected/corrected_temperature_all_stations.csv`
  (`tmax`/`tmin` rows only): **18 DHM stations**, 1981-01-04 → 2020-12-31,
  **525,848 rows** (train ≤ 2014: 446,940; test ≥ 2015: 78,908).
- Model: `LightGBMRegressor` refit **without `station_id`** so it transfers to
  the 72 pilot stations that have no ground truth.
- Features (exact order): `T2M, PRECTOTCORR, elevation, month, sin_doy, cos_doy, variable`
  where `variable` is encoded as `variable_cat` (`precip=0, tmax=1, tmin=2`)
  and `sin_doy`/`cos_doy` use `2π·doy/365` (matching the training CSV).
  `elevation` is mapped from `locations.csv` `Altitude`.
- Parameters: `n_estimators=500`, `learning_rate=0.05`, `max_depth=8`,
  `num_leaves=31`, `random_state=42`.
- Target: `error = T2M − ground-truth station value` (tmax/tmin). Final model
  refit on all 525,848 DHM rows; inference on 72 × 15,825 × 2 = 2,278,800 rows.
- Correction applied: `corrected_value = T2M − predicted_error`, mapped back as
  `tmax → T2M_MAX` and `tmin → T2M_MIN`. **Only `T2M_MAX` and `T2M_MIN` are
  replaced**; `T2M`, `PRECTOTCORR` and all other columns stay raw.

### Hold-out evaluation (train ≤ 2014, test ≥ 2015)

| Model | MAE (°C) | R² |
|---|---|---|
| Portable refit (no `station_id`) | **2.2127** | **0.8433** |
| Reference `predicted_error` column in the source CSV (same hold-out rows) | 2.0873 | 0.8651 |

The work-guide expectation was MAE ≈ 2.07 °C / R² ≈ 0.90. The portable refit is
slightly weaker than the source CSV's own `predicted_error` baseline (2.09 /
0.87) but in the same range; it was accepted in A4 as the final portable
correction because dropping `station_id` is what allows extrapolation to the 72
unlabelled pilot stations.

## 5. Corrected vs raw summary

Comparing every row of `gnn_daily.csv` (1,139,400) and `test_data.csv` (3,240)
between the two bundles, **only `T2M_MAX` and `T2M_MIN` differ** (all 1,139,400
daily rows and all 3,240 test rows differ in both target columns); every other
column — including `T2M`, `PRECTOTCORR`, `RH2M`, `T2M_RANGE` — is identical.

| Target | Corrected − raw mean | Std | Min | Max |
|---|---|---|---|---|
| `T2M_MAX` | +2.4022 °C | 4.7262 | −12.8981 | +26.7133 |
| `T2M_MIN` | +2.9865 °C | 4.3771 | −8.5931 | +31.5928 |

- Rows with corrected `T2M_MAX <= T2M_MIN`: **0** (raw: 0). Minimum target gap is
  2.8417 °C in corrected `gnn_daily.csv` (0.7000 °C raw) and 7.3463 °C in
  corrected `test_data.csv` (6.4300 °C raw).
- Corrected `T2M_MAX` range 6.69–43.03 °C; corrected `T2M_MIN` range −5.78–34.23 °C.

### Sample corrections (bundle date grid; raw twin vs corrected `gnn_ready`)

| Date | Location | T2M | raw T2M_MAX | corrected T2M_MAX | raw T2M_MIN | corrected T2M_MIN |
|---|---|---|---|---|---|---|
| 1981-01-01 | Bejapur | 16.03 | 22.83 | 21.907232 | 11.60 | 10.540128 |
| 1981-01-02 | Bejapur | 16.33 | 22.76 | 21.935362 | 11.85 | 11.047329 |
| 1982-05-16 | Bejapur | 30.97 | 38.72 | 36.347269 | 24.55 | 22.116556 |
| 1994-10-30 | Sinwang | 11.96 | 19.16 | 20.357451 | 6.48 | 11.151209 |
| 2024-04-29 | Seri | 23.35 | 30.32 | 30.568149 | 17.42 | 17.564418 |

### `T2M_RANGE` contract tension (raised, not silently altered)

Contract §3 states range columns satisfy `*_RANGE = *_MAX − *_MIN` (≤ 0.01),
but the correction rule replaces only `T2M_MAX`/`T2M_MIN` while `T2M_RANGE`
stays raw. Consequently, in the corrected bundle `T2M_RANGE` differs from
`T2M_MAX − T2M_MIN` on 1,136,106 of 1,139,400 rows (max difference 15.01 °C).
Even the raw source has 10,839 rows above 0.011 (max 0.02 °C) because NASA
values are rounded to 2 decimals. `T2M_RANGE` was left untouched to respect the
"only `T2M_MAX`/`T2M_MIN` change" rule; Person B / the contract owner should
confirm this is acceptable for B5/B6 (it does not enter `FEATURE_ORDER`).

## 6. Train-only stats summary (`ddof = 1`, all 72 nodes pooled)

Each bundle has its own stats computed from the train days only (15,340 days)
of its own `gnn_daily.csv`. They differ only in the two corrected targets.

| Feature | `gnn_ready` mean | `gnn_ready` std | `gnn_ready_raw_baseline` mean | `gnn_ready_raw_baseline` std |
|---|---|---|---|---|
| T2M | 15.832298 | 9.090203 | 15.832298 | 9.090203 |
| T2MWET | 10.393619 | 9.162279 | 10.393619 | 9.162279 |
| TS | 15.414111 | 9.858490 | 15.414111 | 9.858490 |
| T2M_MAX | 24.565895 | 6.053741 | 22.194257 | 8.948539 |
| T2M_MIN | 13.666913 | 6.478399 | 10.677048 | 9.128166 |
| RH2M | 55.399880 | 22.275718 | 55.399880 | 22.275718 |
| PRECTOTCORR | 2.448259 | 7.363590 | 2.448259 | 7.363590 |
| PS | 82.443126 | 10.567304 | 82.443126 | 10.567304 |
| WS10M | 2.395835 | 0.629274 | 2.395835 | 0.629274 |
| WS10M_MAX | 4.548139 | 1.305936 | 4.548139 | 1.305936 |
| WS10M_MIN | 0.721924 | 0.511937 | 0.721924 | 0.511937 |
| WS50M | 2.778515 | 1.010039 | 2.778515 | 1.010039 |
| WS50M_MAX | 4.637589 | 1.483700 | 4.637589 | 1.483700 |
| WS50M_MIN | 0.948862 | 0.801070 | 0.948862 | 0.801070 |

Normalized `snapshots.npy` train slice: per-feature mean max-abs ≈ 4.2 × 10⁻⁹,
sample-std deviation from 1 max-abs ≈ 2.3 × 10⁻⁹ (within the ≤ 10⁻³ contract
tolerance; the small residual is float32 rounding).

## 7. Validator output, checksums, tests

### Commands and results

```text
python tools/verify_fixture.py
  PASS  fixture bundle is contract-valid: tests/fixtures/gnn_ready_fixture
        stations=72 days=180 windows=[11, 11, 11] files=11 sha256 verified=10

python -m unittest discover -s tests -v
  Ran 10 tests in 1.649s -- OK

python MLAI_PROJECT/gnn_ready_export/validate_bundle.py --bundle MLAI_PROJECT/gnn_ready_export/gnn_ready --mark-verified
  PASS  bundle is contract-valid: MLAI_PROJECT/gnn_ready_export/gnn_ready
        role=production stations=72 snapshot_days=15685 gnn_daily_days=15825
        windows=[15291, 132, 115] files=7 sha256 verified=7
        station_master order: OK (positions 1..306)
        cross-bundle: only T2M_MAX/T2M_MIN differ; all other columns identical
        target check: min(T2M_MAX - T2M_MIN) = 2.8417 C (gnn_daily), 7.3463 C (test_data)
        manifest.validator status set to verified (2026-12-28)

python MLAI_PROJECT/gnn_ready_export/validate_bundle.py --bundle MLAI_PROJECT/gnn_ready_export/gnn_ready_raw_baseline --mark-verified
  PASS  bundle is contract-valid: MLAI_PROJECT/gnn_ready_export/gnn_ready_raw_baseline
        role=raw_baseline stations=72 snapshot_days=15685 gnn_daily_days=15825
        windows=[15291, 132, 115] files=7 sha256 verified=7
        station_master order: OK (positions 1..306)
        cross-bundle: only T2M_MAX/T2M_MIN differ; all other columns identical
        target check: min(T2M_MAX - T2M_MIN) = 0.7000 C (gnn_daily), 6.4300 C (test_data)
        manifest.validator status set to verified (2026-12-28)

python -m unittest discover -s MLAI_PROJECT/tests -v
  Ran 12 tests in 12.968s -- OK
```

Notes on validator tolerance: real NASA values are rounded to 2 decimals, so
range identities (`WS*_RANGE`, raw `T2M_RANGE`) are checked with tolerance
0.021 instead of the fixture's 0.011; `PS` plausibility is only enforced for the
synthetic fixture because real NASA POWER `PS` is in kPa (~82) rather than
~1000. `test_data.csv` values are checked as raw (un-normalized).

### SHA-256 checksums (from each bundle's `manifest.json`, re-verified)

| File | `gnn_ready/` | `gnn_ready_raw_baseline/` |
|---|---|---|
| `stations.txt` | `e04593b801e2f61f9cdba3a02232748be936024aaa017d0686df3d6d6c3deedd` | same |
| `locations.csv` | `0fd0f8552a37dd8e7f2863017af9e1b417185b025b00739d1b92e77b40d64ffb` | same |
| `gnn_daily.csv` | `f18a70f1b0efa7db1058c0ad011b602a65e337769465975c1060d8d29c845cdc` | `9ba4e4283e5d00dd91f8ad9433f59ecd07717f31ef82e3797522cfcad7323abd` |
| `mean_values.csv` | `ba733f47f7625f7812cd37238e6308968a039f7c5147c7b0d88db387284c52b1` | `13db43984bb15496520e8c296c944b79ef4e231fe12f3b527ca20b75da14a7a8` |
| `std_values.csv` | `1df419c096f9a3695bde0ecf544af4e5a6f125045e7bcda3839863e764c75d1e` | `19fda00f892ae1750fc4b760727d06950ddd5e000c82246f517270add1d44ceb` |
| `snapshots.npy` | `0d112355b7d3887ad726ace2fd1484526e6f62bea63d0cf06a46c6fe62088c8b` | `311bb7ea795eb85966161007f18bf74678ae453135d393df9ab132cc57d4add0` |
| `test_data.csv` | `d65f6bcd0b673573e886cf27e6b0131b819061e9563d920df2bfdca27c99837a` | `40fbea8eb046583c5158948b00591c1eb304856f356623368da3f98074aa5484` |

Bundle sizes: `gnn_ready/` ≈ 224 MB (`gnn_daily.csv` 160 MB, `snapshots.npy`
63 MB); `gnn_ready_raw_baseline/` ≈ 195 MB.

## 8. Caveats

1. **Pilot extrapolation:** the correction was learned on **18 DHM stations
   (1981–2020)**. The **72 pilot stations have no ground-truth observations**,
   so corrected `T2M_MAX`/`T2M_MIN` are model output, not validated station
   measurements. Never claim station-level accuracy for the 72 nodes.
2. **Temporal extrapolation:** 2023–2024 (val/test/`test_data`) lies outside
   the correction training period (ends 2020-12-31).
3. **Precipitation stays raw:** `PRECTOTCORR` is never corrected and is not a
   target; `T2M` also stays raw as an input feature.
4. **`T2M_RANGE`:** left raw by design, so in the corrected bundle it no longer
   equals `T2M_MAX − T2M_MIN` (see §5); it is not in `FEATURE_ORDER`.
5. **Date grid:** source dates 1981-01-04 → 2024-05-02 were positionally mapped
   to the contract grid 1981-01-01 → 2024-04-29 (source minus 3 days).
6. **Files 8–10 pending:** graph files belong to Person B (B3 output zip:
   72 nodes, 1,758 edges = 843 pairs + 72 self-loops, threshold 0.82691973) and
   model file 10 is produced at B5; manifests currently record both as pending.

## 9. How to reproduce the bundles

Prerequisites: repo checked out with the venv from `MLAI_PROJECT/requirements.txt`
(+ `lightgbm`, `pandas`, `numpy`), and the source data present under
`MLAI_PROJECT/data/`.

```powershell
# A1-A2: station list + locations -> MLAI_PROJECT/work/
python MLAI_PROJECT/gnn_ready_export/select_stations.py

# A3: 72-station daily table -> MLAI_PROJECT/work/raw_72.csv (~1.1M rows, 15,825 days/station)
python MLAI_PROJECT/gnn_ready_export/extract_daily.py

# A4: portable LightGBM refit + correction -> work/gnn_daily_corrected.csv, audit, model
python MLAI_PROJECT/gnn_ready_export/correction.py

# A5: build both bundles under MLAI_PROJECT/gnn_ready_export/ (gitignored)
python MLAI_PROJECT/gnn_ready_export/build_bundle.py

# A6: validate + mark verified, then run tests
python MLAI_PROJECT/gnn_ready_export/validate_bundle.py --bundle MLAI_PROJECT/gnn_ready_export/gnn_ready --mark-verified
python MLAI_PROJECT/gnn_ready_export/validate_bundle.py --bundle MLAI_PROJECT/gnn_ready_export/gnn_ready_raw_baseline --mark-verified
python -m unittest discover -s MLAI_PROJECT/tests -v
python tools/verify_fixture.py
python -m unittest discover -s tests -v
```

Validator can also be pointed at any bundle folder (or overridden paths via
`GNN_READY_BUNDLE` / `GNN_READY_RAW_BASELINE` for the test suite) once Person B
copies the bundles into the shared folder outside Git. No data files, models,
or bundles are committed: `MLAI_PROJECT/work/`, `**/gnn_ready/`, and
`**/gnn_ready_raw_baseline/` are gitignored.
