# Path B work guides

Two standalone PDFs, one per role. Each is self-contained: Day 0 (both people), the frozen contract, the role's steps, merge day and a quick-reference page.

| File | Role | Folder (edit only this) | Branch | Steps |
|---|---|---|---|---|
| [`Part_A_Work_Guide.pdf`](Part_A_Work_Guide.pdf) | **Person A — Data & Export** | `MLAI_PROJECT/` | `feat/part-a-mlai-export` | A1–A7 (select 72 stations → portable correction → build corrected + raw bundles → verify → report → PR) |
| [`Part_B_Work_Guide.pdf`](Part_B_Work_Guide.pdf) | **Person B — GNN & Training** | `GNN TRAIN TEST/` | `feat/part-b-gnn-training` | B0–B8 (strict loader → N=72 STGCN → graph → windows → train corrected + raw → evaluate → Main_Test.py → report → PR) |

- **Step 0 (pages 3–4 of each PDF) is done together on Day 0:** clean baseline on `main`, freeze the contract, commit the fixture, protect `main`, create the two branches and one shared folder outside Git.
- The contract itself is [`contract/GNN_READY_CONTRACT.md`](../contract/GNN_READY_CONTRACT.md). It is frozen on `main`; changes need a separate PR approved by both people.
- The committed fixture (`tests/fixtures/gnn_ready_fixture/`) is synthetic and labelled **NOT FOR SCIENCE**. Verify it with `python tools/verify_fixture.py` and `python -m unittest discover -s tests -v`.
