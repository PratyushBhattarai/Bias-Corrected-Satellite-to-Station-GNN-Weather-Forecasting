# `gnn_ready_export/` — Person A (Data & Export)

**Status:** Day-0 placeholder. Nothing here is implemented yet.
Person A builds this folder on branch `feat/part-a-mlai-export` following **Part A** of the work guide (`docs/Part_A_Work_Guide.pdf`, steps A1–A7).

## Modules Person A adds

| File | Step | Job |
|---|---|---|
| `select_stations.py` | A1–A2 | Pick the 72 stations in `station_master.csv` order; write `stations.txt` + `locations.csv` (early drop to B). |
| `correction.py` | A4 | Refit the portable LightGBM (no `station_id`), verify hold-out MAE ≈ 2.07 °C, predict `error_hat` for all 72 stations × 15,825 days × 2 variables, `corrected = T2M_raw − error_hat`, replace only `T2M_MAX`/`T2M_MIN`. |
| `build_bundle.py` | A5 | Build `gnn_ready/` (corrected) and `gnn_ready_raw_baseline/` (raw twin): `gnn_daily.csv`, train-only `mean_values.csv` / `std_values.csv` (ddof=1), `snapshots.npy`, `test_data.csv`, `manifest.json`. |
| `validate_bundle.py` | A6 | Assert every rule in `contract/GNN_READY_CONTRACT.md` (counts, order, dtypes, NaN/Inf, train-only stats, corrected-vs-raw diff limited to `T2M_MAX`/`T2M_MIN`, manifest fields + SHA-256). Exits non-zero on failure. |

## Local work products (ignored by Git)

`MLAI_PROJECT/work/raw_72.csv`, `work/correction_model_portable.pkl`, `work/corrections_audit.csv` — cached under `MLAI_PROJECT/work/`, never committed. Generated bundles go to the shared folder outside Git.

## Rules

- Touch only `MLAI_PROJECT/`. Never edit `GNN TRAIN TEST/`, `contract/`, `tests/fixtures/`, `.gitignore` or root `README.md`.
- Never commit data, `*.npy`, `*.pt`, `*.pth`, `*.pkl` or generated CSVs; only code, tests and reports.
- The contract is frozen. If something in it looks wrong, raise it and open a separate contract PR — do not change names, shapes, order or indices inside this branch.
