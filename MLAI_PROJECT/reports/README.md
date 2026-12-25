# `MLAI_PROJECT/reports/` — Person A

**Status:** Day-0 placeholder. Person A adds the export report here on branch `feat/part-a-mlai-export` (Part A work guide, steps A6–A7).

## File Person A adds

- `path_b_export_report.md` — a short supervisor-readable report:
  - data facts (72 stations, 15,825 days per station, 1,139,400 rows, date ranges, splits, windows);
  - station selection order and source (`station_master.csv` order, exact-name matching);
  - portable correction refit (features, parameters, hold-out MAE ≈ 2.07 °C / R² ≈ 0.90, train ≤ 2014 / test ≥ 2015);
  - corrected-vs-raw summary and sample corrections; count of `corrected tmax < corrected tmin`;
  - **caveats:** the model was learned on 18 DHM stations (1981–2020); the 72 pilot stations have no ground-truth observations; 2023–24 is an extrapolation; precipitation stays raw;
  - validator output, checksums and how to reproduce the bundles.

Existing file `project_report.md` is the original MLAI project report (kept for reference, not changed by Part A).

## Rules

- Markdown only — no data dumps, no `.npy`/`.pt`/`.pth`/`.pkl`, no large images.
- Touch only `MLAI_PROJECT/`.
