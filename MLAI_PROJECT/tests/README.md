# `MLAI_PROJECT/tests/` — Person A

**Status:** Day-0 placeholder. Person A adds tests here on branch `feat/part-a-mlai-export` (Part A work guide, step A6).

## File Person A adds

- `test_bundle_contract.py` — runs the contract checks against the committed fixture (`tests/fixtures/gnn_ready_fixture/`) and, when they exist on disk, against the real `gnn_ready/` and `gnn_ready_raw_baseline/` bundles in the shared folder. Real-bundle paths are passed as arguments/environment variables, never hardcoded secrets or machine-specific `D:/` paths.

The Day-0 shared contract test already lives at the repository root: `tests/test_bundle_contract.py` (`python -m unittest discover -s tests -v`). This folder is for A's exporter-side tests (station selection, correction, bundle validation).

## Rules

- Tests must pass from a clean clone with numpy only when real bundles are absent (skip the real-bundle checks cleanly, do not fail).
- Never commit fixture copies, generated bundles, `work/` files or model binaries.
- Touch only `MLAI_PROJECT/`.
