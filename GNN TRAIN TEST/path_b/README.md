# `path_b/` — Person B (GNN & Training)

**Status:** Day-0 placeholder. Nothing here is implemented yet.
Person B builds this folder on branch `feat/part-b-gnn-training` following **Part B** of the work guide (`docs/Part_B_Work_Guide.pdf`, steps B0–B8).

## Modules Person B adds

| File | Step | Job |
|---|---|---|
| `bundle.py` | B1 | `load_bundle(path)` — strict loader + manifest/SHA-256 validator, returns `stations, locations, snapshots, mean/std, test_data`; raises a clear message on any mismatch, never repairs data. |
| `model.py` | B2 | N-agnostic STGCN: `STConv(N,14,64,128,9,4)` → `STConv(N,128,256,64,7,4)` → `STConv(N,64,32,16,5,3)` → `Linear(16,2)`; `TARGET_IDX = [3, 4]` defined once; `N = len(stations)`. |
| `graph.py` | B3 | Deterministic port of `createWeatherGraph(file_path, desired_ratio=0.33)` → `edge_index.pt` int64 `(2, E)` and `edge_weights.pt` float32 `(E,)` for the 72 nodes. |
| `dataset.py` | B4 | Lazy 43-day input → 7-day target windows; time-based train/val/test splits from the manifest's day counts (never crossing split boundaries). |
| `train.py` | B5 | CLI (`--bundle`, `--out`, `--seed`, `--epochs`); MSE on the 2 normalized targets; best validation checkpoint; corrected run (`gnn_ready/`) and raw control run (`gnn_ready_raw_baseline/`) with identical config. |
| `evaluate.py` | B6 | Test-window scoring for both runs: denormalize with each bundle's own stats (no clipping; both targets are temperatures), MAE / RMSE / bias per target, lead-day and elevation tables, plots. |

Also updated/created by Person B (outside this folder): `GNN TRAIN TEST/Main_Test.py` (B7), `GNN TRAIN TEST/tests/` (fixture smoke tests), `GNN TRAIN TEST/reports/path_b_training_report.md` (B8).

## Commands (from the work guide)

```powershell
# fixture smoke run
python "GNN TRAIN TEST/path_b/train.py" --bundle tests/fixtures/gnn_ready_fixture --out runs/fixture --epochs 2
# forecast smoke test on the real bundle from the shared folder
python "GNN TRAIN TEST/Main_Test.py" --bundle <shared>/gnn_ready --model <shared>/gnn_ready/model_gnn.pth --out runs/smoke
```

## Rules

- Touch only `GNN TRAIN TEST/`. Never edit `MLAI_PROJECT/`, `contract/`, `tests/fixtures/`, `.gitignore` or root `README.md`.
- No hardcoded 320 node counts, no hardcoded `D:/ICIMOD/...` or `E:/WEATHER_FORECAST/...` paths, no legacy `[5,7,8]` or `[4,5,6]` target slices, never reuse 320-node weights or stats.
- Never commit bundles, `*.npy`, `*.pt`, `*.pth`, `*.pkl`, `runs/` or generated CSVs; only code, tests, report and small plots.
- The contract is frozen. If something in it looks wrong, raise it and open a separate contract PR.
