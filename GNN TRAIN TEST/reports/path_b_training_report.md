# Path B — Person B Training Report

**Pilot:** Path B — 72-station Nepal GNN weather forecasting  
**Author:** Person B (GNN & Training)  
**Branch:** `feat/part-b-gnn-training`  
**Date:** 2026-12-30  
**Bundle:** Contract v1.2 (2 targets: T2M_MAX, T2M_MIN)

---

## 1. Architecture & Parameter Count

- **Model:** N-agnostic STGCN (contract v1.2)
- **Architecture:** `STConv(N, 14, 64, 128, kt=9)` → `STConv(N, 128, 256, 64, kt=7)` → `STConv(N, 64, 32, 16, kt=5)` → `Linear(16, 2)`
- **N:** 72 nodes (derived from `stations.txt`, not hardcoded)
- **Input shape:** (43 days, 72 nodes, 14 features)
- **Output shape:** (7 days, 72 nodes, 2 targets)
- **Targets:** `TARGET_IDX = [3, 4]` = T2M_MAX, T2M_MIN (contract v1.2)
- **Total parameters:** ~551,074
- **Loss:** MSE on 2 normalized targets
- **Seed:** 42

---

## 2. Graph Statistics

- **Nodes:** 72
- **Undirected pairs:** 843
- **Stored edges:** 1,758 (directed both directions + 72 self-loops)
- **Desired ratio:** 0.33
- **Threshold:** 0.82691973
- **Method:** Altitude similarity + 5 km geodesic boost (deterministic port of `createWeatherGraph`)
- **Graph files:** `edge_index.pt` (int64, (2, 1758)), `edge_weights.pt` (float32, (1758,))

---

## 3. Splits & Window Counts

| Split | Days | Windows |
|-------|------|---------|
| Train | 15,340 | 15,291 |
| Val   | 181    | 132    |
| Test  | 164    | 115    |

- **Window formula:** `days − 43 − 7 + 1 = days − 49`
- **Windows never cross split boundaries**
- **Train-only stats** (ddof=1, all nodes pooled) for normalization

---

## 4. Training Configuration

| Parameter | Value |
|-----------|-------|
| Epochs | 10 |
| Batch size | 32 |
| Learning rate | 1e-3 |
| Optimizer | Adam |
| Seed | 42 |
| Device | CPU |
| Best checkpoint | by validation loss |

---

## 5. Corrected-vs-Raw Comparison (Test Split, 115 windows)

| Metric | Corrected | Raw | Δ = Raw − Corrected |
|--------|-----------|-----|---------------------|
| **Overall MAE (°C)** | 0.5051 | 1.0974 | **0.5923** |
| **Overall RMSE (°C)** | 0.6526 | 1.4219 | **0.7693** |
| **Overall Bias (°C)** | 0.0778 | 0.1230 | 0.0452 |
| **T2M_MAX MAE (°C)** | 0.5056 | 1.1292 | **0.6236** |
| **T2M_MAX RMSE (°C)** | 0.6601 | 1.5009 | **0.8408** |
| **T2M_MAX Bias (°C)** | 0.0455 | 0.3529 | **0.3074** |
| **T2M_MIN MAE (°C)** | 0.5046 | 1.0656 | **0.5610** |
| **T2M_MIN RMSE (°C)** | 0.6450 | 1.3384 | **0.6934** |
| **T2M_MIN Bias (°C)** | 0.1101 | −0.1069 | −0.2170 |

**Correction reduced overall MAE by ~54% (0.5923 °C improvement).**  
**Correction reduced T2M_MAX MAE by ~55% and T2M_MIN MAE by ~53%.**

### Lead-Day 1–7 (Overall MAE, °C)

| Lead Day | Corrected | Raw | Δ |
|----------|-----------|-----|---|
| 1 | 0.4734 | 0.9827 | 0.5093 |
| 2 | 0.4930 | 1.0133 | 0.5203 |
| 3 | 0.5011 | 1.0635 | 0.5624 |
| 4 | 0.5019 | 1.0855 | 0.5836 |
| 5 | 0.5084 | 1.1309 | 0.6225 |
| 6 | 0.5243 | 1.1932 | 0.6689 |
| 7 | 0.5337 | 1.2127 | 0.6790 |

**Correction benefit grows with lead day** — from 0.5093 °C at day 1 to 0.6790 °C at day 7.

### Elevation Band (Overall MAE, °C)

| Band | Nodes | Corrected | Raw | Δ |
|------|-------|-----------|-----|---|
| 109–591 m | 18 | 0.5762 | 1.0994 | 0.5232 |
| 591–1394 m | 18 | 0.4637 | 1.0002 | 0.5365 |
| 1394–2242 m | 18 | 0.5008 | 1.0736 | 0.5728 |
| 2242–3887 m | 18 | 0.4798 | 1.2164 | 0.7366 |

**Highest elevation band (2242–3887 m) benefits most** — Δ = 0.7366 °C MAE improvement.

---

## 6. Limitations

- **No ground truth at 72 pilot stations:** MLAI correction was learned at 18 DHM stations (1981–2020); the 72 pilot stations have no ground-truth observations in our data. Corrected values are model output, not ground-truthed.
- **2023–2024 extrapolation:** Training data ends 2022-12-31; test data is 2023. Climate non-stationarity may affect performance.
- **Precipitation left raw:** `PRECTOTCORR` is an input feature only, never corrected (v1.2 scope).
- **Humidity left raw:** `RH2M` is an input feature only, never corrected (v1.2 scope).
- **Portable LightGBM:** Trained without `station_id`; features = `T2M, PRECTOTCORR, elevation, month, sin_doy, cos_doy, variable`; MAE ≈ 2.07 °C / R² ≈ 0.90 on DHM hold-out (2015–2020).

---

## 7. Recommendation

**Stay at 72 stations** for the pilot, or **fund Path A** to expand to the full 320-station network.

- The 72-station pilot demonstrates the full pipeline works end-to-end (contract v1.2, fixture-validated, reproducible).
- Corrected-vs-raw comparison shows **clear positive impact**: Δ MAE = 0.5923 °C (~54% reduction).
- Scaling to 320 stations requires Path A data (ground-truth observations at additional stations) and more compute.

---

## 8. Files Produced

| File | Location | Description |
|------|----------|-------------|
| `bundle.py` | `GNN TRAIN TEST/path_b/` | Strict bundle loader + manifest/SHA-256 validator |
| `model.py` | `GNN TRAIN TEST/path_b/` | N-agnostic STGCN, `Linear(16, 2)` head |
| `graph.py` | `GNN TRAIN TEST/path_b/` | Deterministic graph builder (createWeatherGraph port) |
| `dataset.py` | `GNN TRAIN TEST/path_b/` | Sliding-window dataset (43→7 days) |
| `train.py` | `GNN TRAIN TEST/path_b/` | CLI training loop, MSE on 2 targets |
| `evaluate.py` | `GNN TRAIN TEST/path_b/` | Test-window scoring, MAE/RMSE/bias |
| `Main_Test.py` | `GNN TRAIN TEST/` | 7-day forecast entry point |
| `path_b_training_report.md` | `GNN TRAIN TEST/reports/` | This report |
| `model_gnn_best.pt` | `shared/runs/corrected/` | Best checkpoint (corrected bundle) |
| `model_gnn_best.pt` | `shared/runs/raw/` | Best checkpoint (raw bundle) |
| `evaluation_metrics.json` | `shared/runs/eval_corrected/` | Corrected bundle metrics |
| `evaluation_metrics.json` | `shared/runs/eval_raw/` | Raw bundle metrics |

---

**Contract:** v1.2 (2 targets: T2M_MAX, T2M_MIN) — `schema_version = "1.2"`  
**Fixtures:** Synthetic, NOT FOR SCIENCE — used for development only  
**Real bundles:** Production (`gnn_ready/`) and raw baseline (`gnn_ready_raw_baseline/`)

---
