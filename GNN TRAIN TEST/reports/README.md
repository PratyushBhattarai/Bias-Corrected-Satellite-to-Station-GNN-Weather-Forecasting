# `GNN TRAIN TEST/reports/` — Person B

**Status:** Day-0 placeholder. Person B adds the training report here on branch `feat/part-b-gnn-training` (Part B work guide, step B8).

## File Person B adds

- `path_b_training_report.md` — a short, honest pilot report:
  - architecture and parameter count, `N = 72`, `TARGET_IDX = [3, 4]`, seed, epochs, loss curves;
  - graph stats (nodes, undirected pairs, stored edges, `desired_ratio = 0.33`, threshold);
  - splits and window counts (15,340 / 181 / 164 days → 15,291 / 132 / 115 windows);
  - corrected-vs-raw comparison on the 115 test windows: MAE, RMSE, bias per target and overall, lead-day 1–7 table, elevation-band table, `Δ = raw − corrected`;
  - limitations: no ground truth at the 72 pilot stations; MLAI model learned at 18 DHM stations (1981–2020); 2023–24 extrapolation; precipitation left raw and humidity/rainfall not forecast (2 temperature targets); station ID omitted;
  - recommendation: stay at 72 or fund Path A.

Small plots (loss curve, metrics by target, metrics by lead day) may be committed beside the report if each is a few hundred KB; keep raw predictions and runs in the shared `runs/` folder.

## Rules

- Markdown + small PNGs only — no data dumps, no `.npy`/`.pt`/`.pth`/`.pkl`.
- Touch only `GNN TRAIN TEST/`.
