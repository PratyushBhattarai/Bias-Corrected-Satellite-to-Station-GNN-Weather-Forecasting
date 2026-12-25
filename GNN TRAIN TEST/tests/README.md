# `GNN TRAIN TEST/tests/` — Person B

**Status:** Day-0 placeholder. Person B adds fixture smoke tests here on branch `feat/part-b-gnn-training` (Part B work guide, steps B0–B7).

## Suggested files Person B adds

- `test_loader.py` — `load_bundle` accepts the committed fixture and rejects a corrupted copy (swapped station order, NaN, bad hash, missing manifest field) with a clear message.
- `test_model.py` — forward pass on the fixture: `(1, 43, 72, 14)` → `(1, 7, 72, 4)`; `TARGET_IDX == [3, 4, 5, 6]`; no hardcoded 320.
- `test_graph.py` — graph built twice is identical; node IDs in `0…71`; every node has a self-loop; edges symmetric.
- `test_dataset.py` — window counts 15,291 / 132 / 115 on the real split sizes and 11 / 11 / 11 on the fixture; windows never cross split boundaries; target days are exactly the 7 days after the input window.
- `test_main_test.py` — node selection by coordinates slices the node axis (not time) and the output shape is `(7, 72, 4)` or `(7, 4)`.

The Day-0 shared contract test already lives at the repository root: `tests/test_bundle_contract.py` (`python -m unittest discover -s tests -v`).

## Rules

- Fixture-based tests must run from a clean clone without real bundles, checkpoints or network access (torch tests may be skipped if torch is not installed).
- Never commit generated bundles, runs, checkpoints or data.
- Touch only `GNN TRAIN TEST/`.
