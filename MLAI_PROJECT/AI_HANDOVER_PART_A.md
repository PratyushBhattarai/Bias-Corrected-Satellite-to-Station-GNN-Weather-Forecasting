AI HANDOVER — Part A (Data & Export)
Mission: Complete Person A's lane of the Path B 72-station pilot: build the verified gnn_ready/ bundle (corrected) and gnn_ready_raw_baseline/ (raw twin), commit under feat/part-a-mlai-export, open PR.

Repo: https://github.com/PratyushBhattarai/Bias-Corrected-Satellite-to-Station-GNN-Weather-Forecasting
Branch: feat/part-a-mlai-export
Your folder: MLAI_PROJECT/ only — NEVER touch GNN TRAIN TEST/, contract/, or tests/fixtures/
Shared folder: Outside Git (where you write bundles; Person B reads from it)

==============================================================================
1. Environment (run once)
==============================================================================
# From repo root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install numpy pandas lightgbm scikit-learn matplotlib seaborn jupyter openpyxl python-dateutil
git config core.autocrlf false
git switch feat/part-a-mlai-export
git pull --ff-only

==============================================================================
2. Folder boundaries (hard rules)
==============================================================================
You may edit                           You must NOT touch
MLAI_PROJECT/ (all subfolders)           contract/GNN_READY_CONTRACT.md
MLAI_PROJECT/data/* (ignored by git)   tests/fixtures/
MLAI_PROJECT/gnn_ready_export/         GNN TRAIN TEST/
MLAI_PROJECT/tests/                    .gitignore, root README.md
MLAI_PROJECT/reports/                  Anything under docs/

Never commit: CSV, NPY, PTH, PT, PKL, ZIP, or any data file. Only code, tests, and reports under MLAI_PROJECT/.

==============================================================================
3. Contract v1.2 (single source of truth)
==============================================================================
Read contract/GNN_READY_CONTRACT.md. Key values:
- TARGET_IDX = [3, 4] → T2M_MAX, T2M_MIN (only these two are corrected)
- FEATURE_ORDER = 14 features: T2M, T2MWET, TS, T2M_MAX, T2M_MIN, RH2M, PRECTOTCORR, PS, WS10M, WS10M_MAX, WS10M_MIN, WS50M, WS50M_MAX, WS50M_MIN
- RH2M and PRECTOTCORR stay raw inputs only — never corrected, never targets
- T2M stays raw input — never corrected
- schema_version = "1.2"
- Splits: train 1981-01-01→2022-12-31 (15,340 days), val 2023-01-01→2023-06-30 (181), test 2023-07-01→2023-12-11 (164), forecast smoke 2023-12-12→2024-01-25 (45)
- Windows: 43 input days → 7 forecast days
- Stats: train-split days only, all 72 nodes pooled, ddof=1

==============================================================================
4. Step-by-step workflow
==============================================================================

A1 — Select and order 72 stations (Day 1, ~30 min)
Input: MLAI_PROJECT/data/processed/ground/station_master.csv (320 rows, preserves GNN node order) + clean_station_master_72.csv (72 rows)
Actions:
1. Load both CSVs
2. Match on exact station name (case-sensitive)
3. Keep the 72; sort by their position in station_master.csv (do NOT alphabetize)
4. Assert: 72 unique names; every name exists in station_master.csv; every name exists in merged_df.csv
Output: Ordered list of 72 station names (in memory for A2)
Stop if: Any station has fewer than 15,825 days in merged_df.csv — log gaps and stop

A2 — Write stations.txt and locations.csv (Day 1, ~15 min)
Actions:
1. stations.txt: 72 names from A1, one per line, exact spelling/case
2. locations.csv: header Location,Latitude,Longitude,Altitude from clean_station_master_72.csv; Altitude in metres; numbers as numbers; no blanks; same order as stations.txt
3. Copy both to the shared folder 01_early_drop/ (outside Git)
4. Message Person B the shared folder path
Validation: 72 lines in stations.txt; 72 rows + header in locations.csv; coordinates plausible (Nepal ≈ 26–31° N, 80–89° E; elevation ≈ 60–5000 m)

A3 — Extract 72-station daily table (Day 2, ~1–2 h runtime)
Input: MLAI_PROJECT/data/raw/supervisor/additional/merged_df.csv (~2.6 GB, 21.5M rows, 22 columns)
Actions:
1. Read in chunks: pd.read_csv(path, usecols=[Date, Location + 18 NASA columns], chunksize=250_000)
2. Keep rows whose Location is one of the 72 station names
3. Concatenate and cache as MLAI_PROJECT/work/raw_72.csv (gitignored)
4. Normalize every Date to ISO YYYY-MM-DD
5. Sort by A1 station order, then date
Validation: 1,139,400 rows (72 × 15,825); zero duplicates on (Location, Date); zero missing/Inf in 18 variables; dates cover 1981-01-01 → 2024-04-29

A4 — Apply MLAI temperature correction (Day 2–3, ~half day)
Input: MLAI_PROJECT/data/processed/corrected/corrected_temperature_all_stations.csv
Model: Portable LightGBM without station_id
- Features (exact order): T2M, PRECTOTCORR, elevation, month, sin_doy, cos_doy, variable
- Target: error = raw − ground truth (trained on 18 DHM stations)
- Hyperparameters: 500 trees, lr 0.05, max_depth 8, num_leaves 31, seed 42
- corrected = T2M_raw − error_hat
Actions:
1. Build inference rows: 72 stations × 15,825 dates × 2 variables (tmax, tmin) = 2,278,800 rows
2. Map back: tmax → replace ONLY T2M_MAX; tmin → replace ONLY T2M_MIN
3. Every other column untouched
4. Save audit: MLAI_PROJECT/work/corrections_audit.csv (Location, Date, variable, T2M, PRECTOTCORR, elevation, prediction, etc.)
Validation: MAE ≈ 2.07 °C, R² ≈ 0.90; only T2M_MAX and T2M_MIN changed; T2M, PRECTOTCORR, and all other 12 features identical between corrected and raw bundles

A5 — Build both bundles (~half day)
Bundle 1: gnn_ready/ (corrected, final deliverable)
Bundle 2: gnn_ready_raw_baseline/ (raw twin, original T2M_MAX/T2M_MIN)
Each bundle contains files 1–7 + manifest.json:
File	Content
1	stations.txt (72 lines)
2	locations.csv (72 rows)
3	gnn_daily.csv (1,139,400 rows, 22 cols)
4	mean_values.csv (1×14, train-only mean, ddof=1)
5	std_values.csv (1×14, train-only std, ddof=1)
6	snapshots.npy float32 (15685, 72, 14), normalized
7	test_data.csv (3,240 rows, raw values)
+	manifest.json (SHA-256 per file, stats ddof, splits, correction metadata)
Actions:
1. Write files 1–7 to shared/gnn_ready/ and shared/gnn_ready_raw_baseline/
2. Corrected bundle gets A4 values; raw twin keeps original T2M_MAX/T2M_MIN; everything else identical
3. Compute train-only mean/std (ddof=1) over all 72 nodes pooled
4. snapshots.npy = normalized daily values 1981-01-01 → 2023-12-11, station axis = stations.txt order, feature axis = FEATURE_ORDER
5. test_data.csv = raw values, 3,240 rows, 22 columns matching existing GNN TEST format
A6 — Verify both bundles + write export report
Actions:
1. Run python tools\verify_fixture.py (must PASS on fixture)
2. Run python -m unittest discover -s tests -v (10 tests OK)
3. Validate both bundles load with B1's loader (bundle.py)
4. Write MLAI_PROJECT/reports/path_b_export_report.md:
- Data facts, station counts, date ranges
- Stats summary (mean/std per feature)
- Correction evaluation: MAE 2.07 °C, R² 0.90
- Caveat: correction learned on 18 DHM stations; 72 pilot stations have no ground truth — treat corrected values as model output
A7 — Commit code, rebase, open PR (~15 min)
Actions:
1. git status --short — must show only MLAI_PROJECT/ changes
2. git add MLAI_PROJECT/gnn_ready_export MLAI_PROJECT/tests MLAI_PROJECT/reports
3. git commit -m "Path B Part A: 72-station gnn_ready exporter + verifier"
4. git fetch origin && git rebase origin/main
5. git push -u origin feat/part-a-mlai-export
6. Open PR: "Part A — MLAI gnn_ready export (72 stations)" — Squash and merge
7. Person B reviews it
Stop conditions: If any git command fails, rebase first, then retry. Never commit data/CSV/NPY/PTH/PKL.

==============================================================================
5. Key commands (copy-paste)
==============================================================================
# Verify environment
python tools\verify_fixture.py
python -m unittest discover -s tests -v

# Git workflow
git switch feat/part-a-mlai-export
git fetch origin
git rebase origin/main
git status --short
git add MLAI_PROJECT/...
git commit -m "..."
git push -u origin feat/part-a-mlai-export

==============================================================================
6. Emergency contacts
==============================================================================
- Person B (GNN & Training): owns GNN TRAIN TEST/ and branch feat/part-b-gnn-training
- Contract changes: open separate PR editing contract/GNN_READY_CONTRACT.md — never edit inside feature branch
- Fixture: tests/fixtures/gnn_ready_fixture/ is synthetic, labeled "NOT FOR SCIENCE"

Success criteria: Bundle passes verify_fixture.py, 10 unit tests pass, PR opened on feat/part-a-mlai-export, no data files committed.