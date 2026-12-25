# Path B — `gnn_ready` bundle contract

**Version:** 1.2 · **Status:** FROZEN on Day 0 (2026-12-25) · **Applies to:** the 72-station Path B pilot

This file is the single source of truth that sits between the two people:

- **Person A — Data & Export** (owns `MLAI_PROJECT/`) produces the data bundle: contract files **1–7** + `manifest.json`.
- **Person B — GNN & Training** (owns `GNN TRAIN TEST/`) consumes that bundle, builds the graph (files **8–9**) and trains the model (file **10**) with the bundle's own statistics.

Both people code against this contract **before any real data exists**. `tests/fixtures/gnn_ready_fixture/` is a synthetic bundle built from it on Day 0 so Person B can start immediately. Python constants used below (`FEATURE_ORDER`, `TARGET_IDX`, `NASA_COLUMNS`) are defined in this page and repeated in code; if they ever disagree, **this file wins** and the code is fixed.

> **Change control.** This contract is frozen on `main`. A change is a separate pull request that edits `contract/GNN_READY_CONTRACT.md` **and** the fixture, approved by both people, merged to `main`, then both feature branches rebase. **Never** change a name, shape, order or index inside a feature branch.

> **v1.2 amendment (2026-12-25).** Two forecast targets: `TARGET_IDX = [3, 4]` → `T2M_MAX`, `T2M_MIN` — the two variables MLAI corrects, so corrected-vs-raw is a direct like-for-like comparison. `RH2M` and `PRECTOTCORR` stay raw inputs only (humidity and rainfall forecasts are deferred until ground-validated corrections exist). Model head `Linear(16, 2)`, target shapes `(…, 2)`, manifest `schema_version` bumps to `"1.2"`. Supersedes v1.1.

---

## 1. Bundle roles and where bundles live

Bundles are generated artifacts. They live in the **shared folder outside Git** (see the work guide, Step 0.4), never in a commit.

| Bundle | Role | Contents |
|---|---|---|
| `gnn_ready/` | **Corrected — the deliverable** | 10 contract files + `manifest.json`. `T2M_MAX` and `T2M_MIN` hold the MLAI portable-model corrected values. |
| `gnn_ready_raw_baseline/` | **Raw control twin** | 10 contract files + `manifest.json`. Identical to `gnn_ready/` **except** `T2M_MAX` and `T2M_MIN` keep raw NASA POWER values. Trained identically to isolate the effect of MLAI correction. |
| `tests/fixtures/gnn_ready_fixture/` | **Synthetic fixture — in Git** | 10 contract files + `manifest.json`; deterministic, labelled **NOT FOR SCIENCE**. Used for Day-0 development and contract tests. |

Inside a Git repo only the fixture, code, tests and small reports/diagrams are committed. Generated data, snapshots, checkpoints, bundles, `work/`, `runs/` are ignored by `.gitignore`.

---

## 2. Node order — the first non-negotiable

1. **`stations.txt` fixes the node axis.** Node ID `k` = 0-based line index in `stations.txt` (line 1 → node `0`, … line 72 → node `71`).
2. The 72 stations are the ready subset of the GNN's 320-station master list, in **`station_master.csv` order** (the order of the 320-node list filtered to the 72). **Never alphabetize, never sort by name, never reorder.**
3. The same 72 names, in the same order, are used by **every** file: `locations.csv` rows, `gnn_daily.csv` station blocks, `snapshots.npy` node axis, `test_data.csv` blocks, graph node IDs and prediction outputs.
4. Names are compared **exactly** (case-sensitive, no trimming/renaming). A mismatch is an error to raise, never to repair silently.

---

## 3. The 10 contract files

Files **1–7** are written by Person A. Files **8–10** are added by Person B. The fixture values (in brackets) let both people run and test the contract before real data arrives.

### File 1 — `stations.txt` · owner A

- **72 lines**, UTF-8, one station name per line, final newline, no header, no blank lines, no duplicates.
- Order = node order (§2).
- Fixture: `SYNTH_01` … `SYNTH_72` (one per line).

### File 2 — `locations.csv` · owner A

- Header exactly: `Location,Latitude,Longitude,Altitude`.
- **72 rows** in `stations.txt` order; `Location` equals the station name; `Latitude` and `Longitude` in decimal degrees; `Altitude` in metres; all numeric, finite, no blanks.
- Source: `clean_station_master_72.csv` (`station_name`, `latitude`, `longitude`, `elevation`).
- Plausibility for Nepal: latitude ≈ 26–31° N, longitude ≈ 80–89° E, altitude ≈ 60–9,000 m.
- Fixture: 72 rows, synthetic coordinates inside 26.5–30.8° N, 80.2–88.0° E, altitude 100–4,500 m.

### File 3 — `gnn_daily.csv` · owner A

- Header exactly: `Date,Location` + the **18 NASA POWER columns** in this order:

  `T2M, T2MWET, TS, T2M_RANGE, T2M_MAX, T2M_MIN, QV2M, RH2M, PRECTOTCORR, PS, WS10M, WS10M_MAX, WS10M_MIN, WS10M_RANGE, WS50M, WS50M_MAX, WS50M_MIN, WS50M_RANGE`

- **Real bundle:** **1,139,400 rows** = 72 stations × 15,825 days, dates `1981-01-01` → `2024-04-29`. Extracted from `MLAI_PROJECT/data/raw/supervisor/additional/merged_df.csv` (≈2.6 GB, 21,506,175 rows × 22 columns) by filtering to the 72 stations.
- **Fixture:** 12,960 rows = 72 × 180 days, `2001-01-01` → `2001-06-29`; station-major blocks in `stations.txt` order, dates ascending and gap-free inside each block.
- Sort order: **station block in `stations.txt` order, then `Date` ascending**. Dates are ISO `YYYY-MM-DD`. No duplicate `(Location, Date)`.
- Numeric, finite (no NaN/Inf). Range columns satisfy `*_RANGE = *_MAX − *_MIN` (to rounding, ≤ 0.01); `PRECTOTCORR ≥ 0`; `RH2M ∈ [0, 100]`; `T2M_MAX > T2M_MIN`.
- **What differs between bundles:** in `gnn_ready/` only `T2M_MAX` and `T2M_MIN` are replaced by MLAI-corrected values (see §7). `T2M`, `T2MWET`, `TS`, `QV2M`, `RH2M`, `PRECTOTCORR`, `PS` and all wind columns stay raw in **both** bundles. `T2M` (daily mean) is **never** replaced by tmax/tmin. MLAI's precipitation "correction" is invalid and is **never** applied.
- The raw twin `gnn_ready_raw_baseline/gnn_daily.csv` is byte-identical to the corrected file except for the `T2M_MAX` and `T2M_MIN` columns (up to rounding).

### Files 4–5 — `mean_values.csv` and `std_values.csv` · owner A

- Each: **1 data row × 14 columns** whose header is `FEATURE_ORDER` exactly:

  ```
  0 T2M        1 T2MWET    2 TS         3 T2M_MAX    4 T2M_MIN
  5 RH2M       6 PRECTOTCORR  7 PS      8 WS10M      9 WS10M_MAX
  10 WS10M_MIN 11 WS50M    12 WS50M_MAX 13 WS50M_MIN
  ```

- Computed over the **training-split days only** (§6), all 72 nodes pooled (every station-day in the training split is one observation).
- `mean_values.csv` = arithmetic mean per feature (float64).
- `std_values.csv` = **sample** standard deviation with **`ddof = 1`** per feature. Manifest must record `"stats": {"ddof": 1, "train_only": true, ...}`.
- These are **global** statistics (not per-station). Each bundle has its **own** stats computed from its own `gnn_daily.csv` train days. Never share stats between bundles, never reuse MLAI's old 320-node stats, never compute stats on validation/test days.
- Fixture: stats over the first 60 days (the train split, 60 × 72 = 4,320 station-days per feature).

### File 6 — `snapshots.npy` · owner A

- NumPy array saved with `np.save(..., allow_pickle=False)`; **dtype `float32`**; shape **`(T, 72, 14)`** = (day, node, feature).
- **Real bundle:** `(15685, 72, 14)` ≈ 63 MB — days `1981-01-01` → `2023-12-11` (train + val + test days, contiguous).
- **Fixture:** `(180, 72, 14)` — `2001-01-01` → `2001-06-29`.
- Values: `snapshot[t, k, f] = (x − mean[f]) / std[f]` where `x` is `gnn_daily.csv` feature `f` (col from `FEATURE_ORDER`) for day `t`, station `k` (node order) and `mean/std` are files 4–5 of **this** bundle. No NaN/Inf.
- Spot check: on the training days only, each feature has pooled mean ≈ 0 and sample std ≈ 1 (tolerance 1e-3). The test-slice days in `snapshots.npy` are normalized with the same train-only stats.
- Fixture: SHA-256 is recorded in its `manifest.json`; the same normalization identity can be re-derived from `gnn_daily.csv` + stats and is checked by `tools/verify_fixture.py`.

### File 7 — `test_data.csv` · owner A

- **Real bundle:** **3,240 rows** = 72 stations × 45 days, dates `2023-12-12` → `2024-01-25`.
- **Fixture:** 3,240 rows = 72 × 45 days, `2001-06-30` → `2001-08-13` (the 45 days immediately after `snapshots.npy`).
- **22 columns exactly** like the legacy GNN `TEST/test_data.csv`:
  `Date,Location,Latitude,Longitude` + the same 18 NASA columns as file 3.
- Station-major blocks in `stations.txt` order, dates ascending and gap-free per station.
- Values are **raw, not normalized** (the model normalizes with files 4–5 at inference time). `Latitude`/`Longitude` match `locations.csv`.
- In `gnn_ready/` the `T2M_MAX`/`T2M_MIN` cells are those stations' corrected values for these 45 days (portable-model inference applied to these raw rows); in `gnn_ready_raw_baseline/` they stay raw. Everything else is raw in both.
- **Forecast smoke test (B7):** `test_data.csv` is the input for `Main_Test.py`. Using the last 43 days as input (`2023-12-14` → `2024-01-25`) produces a 7-day forecast for `2024-01-26` → `2024-02-01` for all 72 nodes. There are no labels in this slice — it is a workflow check, not an accuracy test.

### File 8 — `edge_index.pt` · owner B

- PyTorch tensor, **`int64`**, shape **`(2, E)`** — row 0 = source node, row 1 = target node; node IDs `0…71` (0-based, `stations.txt` order).
- **Undirected graph stored as both directions** (`(u, v)` and `(v, u)` are both present with equal weight) **plus exactly one self-loop `(k, k)` for every node `k = 0…71`**.
- No duplicate edges; no edge with a node ID outside `0…71`.
- **Fixture:** `E = 1,760` = 2 × 844 undirected pairs + 72 self-loops.
- **Real bundle:** `E = 2 × pairs + 72`, where `pairs` comes from the graph recipe (§8) applied to A's final `locations.csv` with `desired_ratio = 0.33`; record `pairs`, `self_loops = 72`, `edges = E` and the threshold in the manifest.

### File 9 — `edge_weights.pt` · owner B

- PyTorch tensor, **`float32`**, shape **`(E,)`**; column `j` is the weight of edge column `j` in `edge_index.pt`. Finite and strictly positive.
- Self-loop weights are exactly `1.0`. Reverse edges carry equal weights.
- Built deterministically from `locations.csv` (recipe in §8) — running twice produces identical tensors. No randomness.

### File 10 — `model_gnn.pth` · owner B

- PyTorch `state_dict` (`OrderedDict`) of the **N = 72 STGCN** trained on the corrected bundle (`gnn_ready/`) **with that bundle's fresh stats**, selected by best validation loss. Load with `torch.load(..., map_location="cpu", weights_only=True)`.
- Legacy 320-node weights are **not** compatible (first `STConv` argument is the node count; stats and target slicing also differ) and must never be reused.
- **Fixture:** placeholder `state_dict` `{"fixture_placeholder": tensor([0.0])}` — format/loader check only, never for inference. Its manifest sets `model.placeholder = true`.
- For the raw control run, the best raw checkpoint stays in the shared `runs/` folder; `gnn_ready/` receives only the corrected model.

---

## 4. Feature order, targets and scoring

### `FEATURE_ORDER` — 14 inputs, fixed feature axis

| idx | feature | NASA source column | role |
|---:|---|---|---|
| 0 | `T2M` | `T2M` | input (raw, daily mean) |
| 1 | `T2MWET` | `T2MWET` | input |
| 2 | `TS` | `TS` | input |
| 3 | `T2M_MAX` | `T2M_MAX` | input (corrected in `gnn_ready/`, raw in the twin) **and target** |
| 4 | `T2M_MIN` | `T2M_MIN` | input **and target** |
| 5 | `RH2M` | `RH2M` | input only (raw; not a target in v1.2) |
| 6 | `PRECTOTCORR` | `PRECTOTCORR` | input only (raw, never corrected; not a target in v1.2) |
| 7 | `PS` | `PS` | input |
| 8 | `WS10M` | `WS10M` | input |
| 9 | `WS10M_MAX` | `WS10M_MAX` | input |
| 10 | `WS10M_MIN` | `WS10M_MIN` | input |
| 11 | `WS50M` | `WS50M` | input |
| 12 | `WS50M_MAX` | `WS50M_MAX` | input |
| 13 | `WS50M_MIN` | `WS50M_MIN` | input |

- `snapshots.npy` feature axis is exactly these 14, in this order (the 18-column tables are projected onto these 14).
- **`TARGET_IDX = [3, 4]`** → `T2M_MAX`, `T2M_MIN` — the two temperature extremes MLAI corrects, so corrected-vs-raw is a direct like-for-like comparison. `RH2M` and `PRECTOTCORR` stay inputs only (no humidity/rainfall forecast in this pilot). The legacy `Train_Global.py` slices `[5, 7, 8]` and `Main_Test.py` reads `[4, 5, 6]` — both are bugs; use `TARGET_IDX = [3, 4]` everywhere in `path_b/` and `Main_Test.py`.
- Tensor axes: window input `x` = `(43, 72, 14)`, window label `y` = `(7, 72, 2)`; batched: `(B, 43, 72, 14)` → `(B, 7, 72, 2)`.
- **Denormalization:** `ŷ = pred × std[t] + mean[t]` for `t ∈ {3, 4}` using the **same bundle's** stats. **No clipping:** both targets are temperatures (unbounded, unlike precipitation).
- **Metrics:** `MAE = mean|ŷ − y|`, `RMSE = sqrt(mean((ŷ − y)²))`, `Bias = mean(ŷ − y)`, computed per target and overall, on denormalized values, on the held-out **test windows** only.

---

## 5. Manifest and statistics

Every bundle contains `manifest.json`, UTF-8 JSON. Required fields:

| Field | Value / meaning |
|---|---|
| `schema_version` | `"1.2"` |
| `bundle_name` | folder-style name, e.g. `gnn_ready`, `gnn_ready_raw_baseline`, `gnn_ready_fixture` |
| `bundle_role` | `"production"` (corrected), `"raw_baseline"` (raw twin) or `"fixture"` |
| `synthetic`, `not_for_science`, `fixture_label` | fixture: `true`, `true`, `"NOT FOR SCIENCE"`; production/raw: `false`, `false`, omit label |
| `created`, `generator`, `seed` | ISO date, script that built it, deterministic seed |
| `node_count`, `stations` | `72`, ordered list `stations.txt` |
| `feature_order`, `target_idx`, `target_names`, `nasa_columns` | exactly §3/§4 constants |
| `date_range` | `{start, end, days}` of `snapshots.npy` |
| `splits` | `{train, val, test}` each `{start, end, days}` — §6 |
| `windows` | `{input_days: 43, horizon_days: 7, train, val, test}` — §6 |
| `stats` | `{ddof: 1, train_only: true, pooled_nodes: 72, ...}` |
| `test_data` | `{rows, days, start, end}` |
| `correction` | `{applied, model, features, params, train_period, holdout_metrics, note}` (§7); `applied: false` for the raw twin and fixture |
| `graph` | when files 8–9 exist: `{nodes, undirected_pairs, self_loops, edges, desired_ratio, threshold, undirected}`; `{"status": "pending"}` in A's initial data-bundle manifest |
| `model` | when file 10 exists: `{file, placeholder, trained_on, bundle_sha256, ...}`; `{"status": "pending"}` in A's initial manifest; fixture: `{file: "model_gnn.pth", placeholder: true, note: ...}` |
| `validator` | `{status, tool, checked}` — `status: "verified"` after a validator pass |
| `files` | list of `{name, sha256, ...file metadata}` for the contract files present, in contract order |

**`files` and hashes:**
- A's data bundle (handoff, A6) lists files **1–7**, each with `sha256` and metadata (rows, columns, shape, dtype).
- The final bundle (after B8) lists all **10** files, each with `sha256`; B appends files 8–10 entries and fills `graph`/`model` when adding them, then re-runs the validator. The raw twin is never given a model (no files 8–10 required for the control) unless B chooses to keep its own graph; the graph is identical for both bundles because it depends only on `locations.csv`.
- Fixture manifest lists all 10 files (with the placeholder model) and carries the SHA-256 of each.

**How consumers treat the manifest:**
- **A's `validate_bundle.py`** recomputes every field it can from the files and fails on any mismatch; it validates the fixture too (fixture counts differ from real counts and come from the manifest).
- **B's `load_bundle(path)`** reads `stations.txt`, `locations.csv`, `gnn_daily.csv`, `mean_values.csv`, `std_values.csv`, `snapshots.npy`, `test_data.csv` and `manifest.json`; requires the manifest, checks `node_count == 72`, `feature_order`, `target_idx`, `stats.ddof == 1`, split day counts and date ranges, and verifies the SHA-256 of every file listed. For files 8–10, if present it verifies their hashes and metadata. On any mismatch or failed hash it raises a message naming **file, field, expected value, actual value**. It **never** auto-sorts, auto-drops rows, or repairs data.
- **B refuses** a bundle whose manifest is missing, unreadable, or inconsistent.

---

## 6. Time splits and windows

Snapshots are contiguous daily data. A **window** is 43 input days followed by 7 target days:

```
x = snapshots[i-43 : i]            → (43, 72, 14)
y = snapshots[i : i+7][:, :, TARGET_IDX]   → (7, 72, 2)     (TARGET_IDX = [3, 4])
```

A window belongs to a split **only if both its 43 input days and its 7 target days lie completely inside that split**. Windows never cross split boundaries. Number of windows per split = `max(0, days − 43 − 7 + 1) = days − 49`.

| Split | Dates (real bundle) | Days | Windows | Fixture dates (180 days) | Fixture days / windows |
|---|---|---:|---:|---|---|
| **train** | 1981-01-01 → 2022-12-31 | 15,340 | **15,291** | 2001-01-01 → 2001-03-01 | 60 / **11** |
| **val** | 2023-01-01 → 2023-06-30 | 181 | **132** | 2001-03-02 → 2001-04-30 | 60 / **11** |
| **test** | 2023-07-01 → 2023-12-11 | 164 | **115** | 2001-05-01 → 2001-06-29 | 60 / **11** |
| **snapshots.npy** | 1981-01-01 → 2023-12-11 | 15,685 | — | 2001-01-01 → 2001-06-29 | 180 |
| **test_data.csv** (forecast slice) | 2023-12-12 → 2024-01-25 | 45 | — | 2001-06-30 → 2001-08-13 | 45 |

- The split boundaries are **fixed by date** and must match the manifest's `splits` (day counts and dates). The same code path handles real bundles and the fixture; it must never hardcode 15,340.
- Do **not** shuffle across time. Keep the ≈63 MB `snapshots.npy` array in memory and store window start indices; slice per batch in the collator. Use `float32`.
- Validation and test are **never** strided. If compute is tight, training windows may be strided, recording the stride; the default is every window.
- `test_data.csv` (45 days) follows immediately after the test split; it is not part of training/validation/testing accuracy scores.

---

## 7. MLAI temperature correction (what A applies; scope and caveats)

Only `T2M_MAX` (tmax) and `T2M_MIN` (tmin) receive corrected values, in the corrected bundle only. The correction is a **portable refit** of MLAI's model:

- **Input table:** `MLAI_PROJECT/data/processed/corrected/corrected_temperature_all_stations.csv` (contains `Date`, `station_id`, `variable` ∈ {`tmax`, `tmin`}, `T2M`, `PRECTOTCORR`, `elevation`, `month`, `day_of_year`, `sin_doy`, `cos_doy`, `error`, …). `error = T2M − observed ground temperature` (only the 18 DHM stations have observations).
- **Refit LightGBM without `station_id`:** features `T2M, PRECTOTCORR, elevation, month, sin_doy, cos_doy, variable` (`variable` categorical); target `error`; **500 trees, learning rate 0.05, max_depth 8, num_leaves 31, random_state 42**. Same time split as MLAI (train ≤ 2014, test ≥ 2015). Expected hold-out result: **MAE ≈ 2.07 °C, R² ≈ 0.90** (Model without station ID matches the model with station ID). If materially worse, stop and raise it before exporting. Save `MLAI_PROJECT/work/correction_model_portable.pkl`.
- **Why drop `station_id`:** the saved MLAI `.pkl` expects the 18 DHM station categories; the 72 pilot stations are unseen categories. MLAI's own comparison showed station ID adds no gain. The old corrected CSV ends in 2020, so it cannot be sliced for 2023–24 either.
- **Inference (all 72 stations × 15,825 dates × 2 variables = 2,278,800 rows):** build rows with raw `T2M`, raw `PRECTOTCORR`, station elevation from `locations.csv`, `month`, `sin_doy = sin(2π·doy/365)`, `cos_doy = cos(2π·doy/365)`, `variable`; predict `error_hat`; **`corrected = T2M_raw − error_hat`**.
- **Mapping back:** `tmax` → replace **only `T2M_MAX`**; `tmin` → replace **only `T2M_MIN`**. Keep `T2M` raw (daily mean); keep `PRECTOTCORR` raw (MLAI's precipitation correction is invalid); keep the other 12 columns untouched. Write an audit table `MLAI_PROJECT/work/corrections_audit.csv` (Location, Date, variable, T2M, PRECTOTCORR, elevation, predicted_error, corrected value) and report the count of `corrected tmax < corrected tmin`.
- **The raw twin** keeps original raw `T2M_MAX`/`T2M_MIN`; all other files are built identically (with its own train-only stats).
- **Caveats that must appear in reports:** the correction is learned on 18 DHM stations (1981–2020); the 72 pilot stations have **no ground-truth observations** in our data, and 2023–24 is outside the training period. This is a **pilot extrapolation** — never claim station-level accuracy at the 72.

---

## 8. Graph recipe (files 8–9)

Deterministic port of `createWeatherGraph(file_path, desired_ratio)` from `GNN TRAIN TEST/Final_Preprocess_Global.py`, applied to the bundle's `locations.csv` with `desired_ratio = 0.33` (the value active in the source; the brief's "top ~33%"):

1. Nodes `0…71` in `stations.txt` order, with altitude, latitude, longitude from `locations.csv`.
2. For every unordered pair `i < j`: `sim = exp(−|alt_i − alt_j| / (max_alt − min_alt))`; if the geodesic distance between the two stations is **≤ 5 km**, set `sim = 1.0`. (Pairs are complete: all `C(72,2) = 2,556` pairs get a weight.)
3. `threshold = percentile(weights, (1 − 0.33) × 100)`; keep pairs with `weight > threshold` (ties are excluded, as in the source).
4. Build `src, dst` from the kept pairs; duplicate as `(dst, src)` to make it undirected, and concatenate the weights twice.
5. Add one self-loop `(k, k)` for every node appearing in row 0 of the resulting edge index, with weight `1.0`.
6. Save `edge_index.pt` (int64, `(2, E)`) and `edge_weights.pt` (float32, `(E,)`), aligned by column.

- **Fixture result:** 844 kept pairs → `E = 2 × 844 + 72 = 1,760`; threshold `0.82983154`. Every node has a self-loop; all pair directions are symmetric with equal weights.
- **Real bundle:** computed from A's final `locations.csv`; record `undirected_pairs`, `self_loops = 72`, `edges = E`, `desired_ratio = 0.33` and `threshold` in `manifest.json`. The graph is identical for corrected and raw bundles.

---

## 9. Model, training and evaluation rules that touch the contract

- **Architecture (N-agnostic):** `STConv(N, 14, 64, 128, 9, 4)` → `STConv(N, 128, 256, 64, 7, 4)` → `STConv(N, 64, 32, 16, 5, 3)` → `Linear(16, 2)`, with `N = 72`, built in `GNN TRAIN TEST/path_b/model.py`. No hardcoded 320 node counts; no hardcoded `D:/` or `E:/` paths in `path_b/` — all paths come from CLI flags (`--bundle`, `--out`, `--model`).
- **Training:** two runs — corrected on `gnn_ready/`, raw on `gnn_ready_raw_baseline/` — with identical seed, architecture, windows, batch size, epoch budget and code; each uses its **own** bundle's stats. Select the checkpoint by validation loss; score the test split once with identical code. Report `Δ = raw − corrected` (positive = correction helped).
- **`Main_Test.py`:** takes `--bundle`, `--model`, `--out`; derives `N` from `stations.txt`; normalizes `test_data.csv` with the bundle stats; uses the last 43 days → 7-day forecast; uses the shared `TARGET_IDX = [3, 4]`; output shape `(7, 72, 2)` (or `(7, 2)` for a single station); no clipping (both targets are temperatures); fix the legacy node-selection bug `y_pred_denormalized[:, min_distance_index2, :]` → `y_pred_denormalized[:, :, min_distance_index2, :]`.

---

## 10. Validation and enforcement

Day-0 checks (numpy only; torch optional, run from the repo root):

```bash
python tools/verify_fixture.py            # strict check of the synthetic fixture
python -m unittest discover -s tests -v   # 10 contract + tamper tests
```

- `tools/verify_fixture.py` validates every rule in this contract that applies to the fixture: manifest flags/counts, SHA-256, station order, 18 NASA columns, train-only stats (`ddof=1`), snapshot normalization, raw `test_data.csv`, deterministic graph rebuild, symmetry, self-loops and the placeholder model. It reads PyTorch zip checkpoints directly, so it runs without torch installed.
- `tests/test_bundle_contract.py` also proves the validator fails loudly when a bundle is tampered with (swapped stations, NaN snapshot, stats computed on all days, truncated test slice, altered edge, missing NOT FOR SCIENCE label).
- Person A adds `MLAI_PROJECT/gnn_ready_export/validate_bundle.py` (same checks on real bundles, driven by the manifest) and `MLAI_PROJECT/tests/test_bundle_contract.py` (fixture + real bundles when present).
- Person B's `path_b/bundle.py` re-validates on load and rejects anything inconsistent.

**Fixture recipe** (reproducible with `python tools/build_fixture.py`, deterministic seed 42): 72 synthetic stations `SYNTH_01…SYNTH_72`, 180 days from `2001-01-01`, splits 60 / 60 / 60 days (11 windows per split), `test_data.csv` 72 × 45 days from `2001-06-30`, 14 features in `FEATURE_ORDER` with 2 targets in `TARGET_IDX = [3, 4]`, train-only stats over the first 60 days, graph `desired_ratio = 0.33` (844 pairs, 1,760 stored edges, threshold 0.82983154), placeholder `model_gnn.pth`. The manifest sets `synthetic: true`, `not_for_science: true`, `fixture_label: "NOT FOR SCIENCE"`. **Never** use fixture values for real forecasts or science.

---

## 11. Bundle checklist

**A's data bundle (A6)** — each of `gnn_ready/` and `gnn_ready_raw_baseline/`:

- [ ] `stations.txt` (72 lines), `locations.csv` (72 rows), `gnn_daily.csv` (1,139,400 rows), `mean_values.csv` and `std_values.csv` (1 × 14), `snapshots.npy` `float32 (15685, 72, 14)`, `test_data.csv` (3,240 rows × 22 cols), `manifest.json` (files 1–7 with SHA-256; `target_idx = [3, 4]`; stats ddof 1; splits; correction metadata; validator verified).
- [ ] Corrected vs raw differ only in `T2M_MAX` and `T2M_MIN`; all other 12 columns (including `T2M`, `RH2M`, `PRECTOTCORR`) are identical in both.

**B's files, added to `gnn_ready/` (B8)** — final bundle:

- [ ] `edge_index.pt` int64 `(2, E)` and `edge_weights.pt` float32 `(E,)`, deterministic from `locations.csv`, every node self-looped.
- [ ] `model_gnn.pth` state_dict of the N=72 STGCN (2-target head, `Linear(16, 2)`) trained on the corrected bundle with its own stats.
- [ ] `manifest.json` updated: files 8–10 appended with SHA-256, `graph` and `model` filled (`placeholder: false`), validator re-run.
