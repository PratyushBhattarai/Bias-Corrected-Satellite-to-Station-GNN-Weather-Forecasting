# Path B — Bias-Corrected Satellite-to-Station GNN Weather Forecasting

**72-station pilot · Day-0 baseline · two people, two branches, one frozen contract**

This repository links two existing projects into one pipeline:

- **MLAI side (`MLAI_PROJECT/`)** — NASA POWER satellite data corrected with ground observations (LightGBM temperature correction).
- **GNN side (`GNN TRAIN TEST/`)** — a spatio-temporal graph neural network (STGCN) that forecasts station weather.

In the Path B pilot, **Person A (Data & Export)** turns 72 fully-ready stations into a verified `gnn_ready/` bundle (plus a raw-input control twin), and **Person B (GNN & Training)** rebuilds the graph, retrains the STGCN for 72 nodes, evaluates corrected vs raw, and updates the forecast entry point. The two work in parallel on separate branches, touching separate folders, and merge without conflicts.

---

## Start here

| Read this | For |
|---|---|
| [`docs/Part_A_Work_Guide.pdf`](docs/Part_A_Work_Guide.pdf) | **Person A — Data & Export.** Day 0 together, the contract, steps A1–A7 (select stations → correct → build both bundles → verify → PR), merge day, quick reference. |
| [`docs/Part_B_Work_Guide.pdf`](docs/Part_B_Work_Guide.pdf) | **Person B — GNN & Training.** Day 0 together, the contract, steps B0–B8 (loader → N=72 model → graph → windows → train corrected + raw → evaluate → Main_Test → PR), merge day, quick reference. |
| [`contract/GNN_READY_CONTRACT.md`](contract/GNN_READY_CONTRACT.md) | The frozen 10-file bundle contract both people code against. |

Day 0 is shared: create the clean baseline on `main`, freeze the contract, commit the synthetic fixture, protect `main`, and create the two branches `feat/part-a-mlai-export` and `feat/part-b-gnn-training`. The guides walk through it (section 00).

---

## Verify the baseline (Day-0 checks)

Requirements: Python 3.10+ with **numpy** (torch is optional — the fixture validator reads PyTorch zip checkpoints directly). Run from the repository root:

```bash
python tools/verify_fixture.py
python -m unittest discover -s tests -v
```

Expected:

```text
PASS  fixture bundle is contract-valid: .../tests/fixtures/gnn_ready_fixture
      stations=72  days=180  windows=[11, 11, 11]
      graph: edges=1760  undirected_pairs=844  self_loops=72  threshold=0.82983154
      files=11 (10 contract files + manifest.json)  sha256 verified=10
      NOT FOR SCIENCE: synthetic fixture data; never use for real forecasts.
...
Ran 10 tests in ~1s
OK
```

The fixture is **synthetic** (`SYNTH_01…SYNTH_72`) and labelled **NOT FOR SCIENCE**. It exists so Person B can develop and test the loader, model, graph and dataset before A's real bundle is ready. Real bundles live in the shared folder outside Git.

---

## Repository layout

```text
.
├── README.md                     ← you are here (frozen on main)
├── .gitignore                    ← hides data, bundles, snapshots, checkpoints, runs (frozen)
├── contract/
│   └── GNN_READY_CONTRACT.md     ← frozen 10-file contract (changes need a joint PR)
├── docs/
│   ├── README.md                 ← index of the two guides
│   ├── Part_A_Work_Guide.pdf     ← Person A guide
│   └── Part_B_Work_Guide.pdf     ← Person B guide
├── tools/
│   ├── build_fixture.py          ← deterministic fixture generator (numpy only)
│   └── verify_fixture.py         ← strict fixture validator (numpy only, torch optional)
├── tests/
│   ├── test_bundle_contract.py   ← Day-0 contract + tamper tests (10 tests)
│   └── fixtures/gnn_ready_fixture/   ← committed synthetic bundle: 10 files + manifest.json
├── MLAI_PROJECT/                 ← Person A's folder (code + docs only; no data/models)
│   ├── notebooks/ (00–15)        ← original MLAI notebooks
│   ├── figures/model_results/    ← 3 small result plots
│   ├── reports/project_report.md ← original MLAI report
│   ├── README.md, requirements.txt, helper scripts
│   ├── gnn_ready_export/         ← Day-0 placeholder: A adds exporter + verifier (A1–A6)
│   ├── tests/                    ← Day-0 placeholder: A adds exporter-side tests (A6)
│   └── reports/                  ← Day-0 placeholder: A adds path_b_export_report.md (A6)
└── GNN TRAIN TEST/               ← Person B's folder (code only)
    ├── Main_Test.py              ← forecast entry point (B7 updates it)
    ├── Train_Global.py           ← legacy 320-node training script (reference only)
    ├── Final_Preprocess_Global.py← legacy graph/normalization recipe (reference for B3)
    ├── path_b/                   ← Day-0 placeholder: B adds bundle/graph/model/dataset/train/evaluate
    ├── tests/                    ← Day-0 placeholder: B adds fixture smoke tests
    └── reports/                  ← Day-0 placeholder: B adds path_b_training_report.md
```

Folder contents marked "placeholder" hold a short `README.md` describing the exact files their owner adds — no Day-1 code is pre-written.

---

## Who owns what

| | Person A — Data & Export | Person B — GNN & Training |
|---|---|---|
| Folder (edit only this) | `MLAI_PROJECT/` | `GNN TRAIN TEST/` |
| Branch | `feat/part-a-mlai-export` | `feat/part-b-gnn-training` |
| Guide | `docs/Part_A_Work_Guide.pdf` | `docs/Part_B_Work_Guide.pdf` |
| Produces | `gnn_ready/` + `gnn_ready_raw_baseline/` data files **1–7** + manifest | graph **8–9**, model **10**, metrics, updated `Main_Test.py`, training report |
| Shared output | Both use the shared folder **outside Git**: `01_early_drop/`, `gnn_ready/`, `gnn_ready_raw_baseline/`, `runs/` | |

**Frozen on `main`** (only a separate PR approved by both may change these): `contract/`, `tests/fixtures/`, `.gitignore`, root `README.md`. Neither person edits the other's folder. At merge time each PR is squash-merged after the other person reviews it.

Roles A and B can be assigned to either teammate at kickoff; the folder boundaries and contract stay the same.

---

## The contract in one glance

| Item | Value |
|---|---|
| Bundle | **10 files + `manifest.json`**: `stations.txt`, `locations.csv`, `gnn_daily.csv`, `mean_values.csv`, `std_values.csv`, `snapshots.npy`, `test_data.csv` (A) · `edge_index.pt`, `edge_weights.pt`, `model_gnn.pth` (B) |
| Node order | `stations.txt` order (72 stations from `station_master.csv` order of the 320 list) — never alphabetical |
| Features | 14 in `FEATURE_ORDER`: `T2M, T2MWET, TS, T2M_MAX, T2M_MIN, RH2M, PRECTOTCORR, PS, WS10M, WS10M_MAX, WS10M_MIN, WS50M, WS50M_MAX, WS50M_MIN` |
| Targets | `TARGET_IDX = [3, 4]` → `T2M_MAX`, `T2M_MIN` — the two MLAI-corrected variables, so corrected-vs-raw is a direct like-for-like comparison. `RH2M` and `PRECTOTCORR` stay inputs only (forecasts deferred). Not legacy `[5,7,8]` / `[4,5,6]`; supersedes v1.1. |
| Correction scope | Only `T2M_MAX` and `T2M_MIN` are corrected (portable LightGBM without `station_id`); all other 12 features stay raw (incl. `T2M`, `RH2M`, `PRECTOTCORR`); precipitation is never corrected |
| Real splits | train 1981-01-01→2022-12-31 (15,340 days, 15,291 windows) · val 2023-01-01→2023-06-30 (181, 132) · test 2023-07-01→2023-12-11 (164, 115) |
| Real tables | `gnn_daily.csv` 1,139,400 rows (72 × 15,825) · `snapshots.npy` float32 (15,685, 72, 14) ≈ 63 MB · `test_data.csv` 3,240 rows (72 × 45) raw values, 2023-12-12→2024-01-25 |
| Stats | Train-split days only, all 72 nodes pooled, `ddof = 1`; each bundle uses its own stats |
| Graph | Deterministic port of `createWeatherGraph(locations.csv, desired_ratio=0.33)`: altitude-similarity + 5 km boost; undirected both directions + one self-loop per node |
| Forecast smoke | `Main_Test.py` uses the last 43 days of `test_data.csv` → 7-day forecast 2024-01-26→2024-02-01 for all 72 nodes |
| Fixture | `SYNTH_01…SYNTH_72`, 180 days (2001-01-01→2001-06-29), splits 60/60/60 (11 windows each), 45-day `test_data.csv`, placeholder `model_gnn.pth`, **NOT FOR SCIENCE** |

Full details: [`contract/GNN_READY_CONTRACT.md`](contract/GNN_READY_CONTRACT.md).

---

## Data and Git hygiene

- **Never commit** generated data or binaries: `gnn_ready/`, `gnn_ready_raw_baseline/`, `work/`, `runs/`, `snapshots.npy`, `*.npy`, `*.pt`, `*.pth`, `*.pkl`, raw data, old `TEST/` bundles. `.gitignore` blocks them; the only committed data-like files are inside `tests/fixtures/`.
- Real datasets (`merged_df.csv` ≈ 2.6 GB, processed tables, old models/outputs) were **not** copied into this baseline. To run the exporter, place the original local `MLAI_PROJECT/data/` tree (and `models/` if needed) inside your working copy — it stays ignored by Git. Full training needs torch and `torch_geometric_temporal`; see the guides.
- Trunk-based flow: `main` is protected; each person works only on their branch and merges by reviewed, squash-merged PR. Rebase on `origin/main` at the start of each session.
- A contract change is a separate PR editing `contract/GNN_READY_CONTRACT.md` + the fixture, approved by both — never a silent edit inside a feature branch.

---

## Reproducing the fixture

```bash
python tools/build_fixture.py     # rewrites tests/fixtures/gnn_ready_fixture/ (deterministic seed 42)
python tools/verify_fixture.py    # must still PASS, SHA-256 unchanged
```

The fixture is generated from the contract constants in `tools/build_fixture.py` (numpy only; `.pt`/`.pth` files are written in PyTorch's standard zip checkpoint format and load with `torch.load(..., weights_only=True)`). `tools/verify_fixture.py` checks every fixture rule in the contract and is the same code the Day-0 tests use.

---

## Provenance

- `MLAI_PROJECT/` is a code-and-docs copy of the original MLAI temperature-correction project (notebooks, reports, small plots, helper scripts). Its original `README.md` is kept for reference; data, models, outputs, paper and handover assets were intentionally excluded.
- `GNN TRAIN TEST/` contains the three original GNN scripts (`Main_Test.py`, `Train_Global.py`, `Final_Preprocess_Global.py`). The legacy `TEST/` bundle and unrelated folders are not included. Both originals stay untouched in their own location.

**Status:** Day-0 baseline ready to push to `main`. Next: both people read their guide, complete Step 0 (main protection + branches + shared folder), then A starts A1 and B starts B0 on the fixture.
