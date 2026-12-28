# `gnn_ready_export/` — Person A (Data & Export)

**Status:** implemented on branch `feat/part-a-mlai-export` (steps A1–A6).
Person A builds the 72-station Path B data bundles (`gnn_ready/` corrected and
`gnn_ready_raw_baseline/` raw twin) following Part A of the work guide.

## Modules

| File | Step | Job |
|---|---|---|
| `select_stations.py` | A1–A2 | Pick the 72 stations in `station_master.csv` order (exact-name match with `clean_station_master_72.csv`); write `stations.txt` + `locations.csv`. |
| `extract_daily.py` | A3 | Chunk-read `merged_df.csv`, keep the 72 stations, normalize dates, sort by station order then date, write `work/raw_72.csv`. |
| `correction.py` | A4 | Refit the portable LightGBM (no `station_id`), evaluate hold-out (train ≤ 2014, test ≥ 2015), predict `error_hat` for all 72 stations × 15,825 days × 2 variables, `corrected = T2M − error_hat`, replace only `T2M_MAX`/`T2M_MIN`. |
| `build_bundle.py` | A5 | Build `gnn_ready/` (corrected) and `gnn_ready_raw_baseline/` (raw twin): `stations.txt`, `locations.csv`, `gnn_daily.csv`, train-only `mean_values.csv` / `std_values.csv` (ddof=1), `snapshots.npy`, `test_data.csv`, `manifest.json`. |
| `validate_bundle.py` | A6 | Assert every rule in `contract/GNN_READY_CONTRACT.md` (counts, order, dtypes, NaN/Inf, value ranges, train-only stats, normalized snapshots, raw `test_data`, corrected-vs-raw diff limited to `T2M_MAX`/`T2M_MIN`, manifest fields + SHA-256). Exits non-zero on failure; `--mark-verified` records the result in `manifest.validator`. |

## Reproduce

Run from the repo root with the venv that has `numpy`, `pandas`, `lightgbm`:

```powershell
python MLAI_PROJECT/gnn_ready_export/select_stations.py
python MLAI_PROJECT/gnn_ready_export/extract_daily.py
python MLAI_PROJECT/gnn_ready_export/correction.py
python MLAI_PROJECT/gnn_ready_export/build_bundle.py
python MLAI_PROJECT/gnn_ready_export/validate_bundle.py --bundle MLAI_PROJECT/gnn_ready_export/gnn_ready --mark-verified
python MLAI_PROJECT/gnn_ready_export/validate_bundle.py --bundle MLAI_PROJECT/gnn_ready_export/gnn_ready_raw_baseline --mark-verified
python -m unittest discover -s MLAI_PROJECT/tests -v
```

## Local work products (ignored by Git)

`MLAI_PROJECT/work/stations.txt`, `locations.csv`, `raw_72.csv`,
`gnn_daily_corrected.csv`, `corrections_audit.csv`,
`correction_model_portable.pkl` — cached under `MLAI_PROJECT/work/`, never committed.
Generated bundles (`MLAI_PROJECT/gnn_ready_export/gnn_ready/`,
`.../gnn_ready_raw_baseline/`) are also gitignored; the real deployment copies
live in the shared folder outside Git and carry files 1–7 + `manifest.json`
until Person B adds files 8–10 (`edge_index.pt`, `edge_weights.pt`, `model_gnn.pth`).

## Rules

- Touch only `MLAI_PROJECT/`. Never edit `GNN TRAIN TEST/`, `contract/`, `tests/fixtures/`, `.gitignore` or root `README.md`.
- Never commit data, `*.npy`, `*.pt`, `*.pth`, `*.pkl` or generated CSVs; only code, tests and reports.
- The contract is frozen. If something in it looks wrong, raise it and open a separate contract PR — do not change names, shapes, order or indices inside this branch.
