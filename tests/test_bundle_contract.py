# -*- coding: utf-8 -*-
"""Day-0 contract tests for the synthetic gnn_ready fixture bundle.

Run from the repo root (numpy only; torch is optional):
    python -m unittest discover -s tests -v
    python tests/test_bundle_contract.py

The tests prove two things:
  1. tests/fixtures/gnn_ready_fixture/ satisfies contract/GNN_READY_CONTRACT.md.
  2. The validator fails loudly when a bundle breaks the contract (swapped node
     order, NaN snapshot, leaked stats, truncated test slice, wrong edge).

Everything in the fixture is NOT FOR SCIENCE: synthetic values only.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import build_fixture as bf  # noqa: E402
import verify_fixture as vf  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "gnn_ready_fixture"


class FixtureContractTests(unittest.TestCase):
    def test_fixture_passes_full_validation(self):
        info = vf.verify_bundle(FIXTURE)
        self.assertEqual(info["stations"], 72)
        self.assertEqual(info["days"], 180)
        self.assertEqual(info["windows"], [11, 11, 11])
        self.assertEqual(info["graph"]["edges"], 1760)
        self.assertEqual(info["graph"]["undirected_pairs"], 844)
        self.assertEqual(info["hashes_verified"], 10)

    def test_fixture_is_labelled_not_for_science(self):
        manifest = json.loads((FIXTURE / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["synthetic"])
        self.assertTrue(manifest["not_for_science"])
        self.assertEqual(manifest["fixture_label"], "NOT FOR SCIENCE")
        self.assertEqual(manifest["bundle_role"], "fixture")
        self.assertEqual(manifest["feature_order"], vf.FEATURE_ORDER)
        self.assertEqual(manifest["schema_version"], "1.1")
        self.assertEqual(manifest["target_idx"], [3, 4, 5, 6])
        self.assertEqual(manifest["target_names"], ["T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR"])
        self.assertEqual(manifest["target_idx"], vf.TARGET_IDX)
        self.assertEqual(manifest["target_idx"], bf.TARGET_IDX)
        self.assertEqual([vf.FEATURE_ORDER[i] for i in manifest["target_idx"]], manifest["target_names"])
        self.assertEqual(manifest["stats"]["ddof"], 1)

    def test_fixture_sha256_matches_git_blobs(self):
        # Regenerating the fixture must be deterministic: same bytes -> same hashes.
        manifest = json.loads((FIXTURE / "manifest.json").read_text(encoding="utf-8"))
        for entry in manifest["files"]:
            self.assertEqual(vf.sha256_file(FIXTURE / entry["name"]), entry["sha256"], entry["name"])


class TamperTests(unittest.TestCase):
    """Every test copies the fixture, breaks exactly one rule, expects a loud CheckError."""

    def setUp(self):
        self._tmp = tempfile.mkdtemp(prefix="gnn_fixture_tamper_")
        self.bundle = Path(self._tmp) / "bundle"
        shutil.copytree(FIXTURE, self.bundle)

    def tearDown(self):
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _expect_fail(self, *needles, check_hashes=False):
        with self.assertRaises(vf.CheckError) as ctx:
            vf.verify_bundle(self.bundle, check_hashes=check_hashes)
        msg = str(ctx.exception)
        for needle in needles:
            self.assertIn(needle, msg)
        return msg

    def test_changed_file_fails_sha256(self):
        p = self.bundle / "mean_values.csv"
        p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        self._expect_fail("mean_values.csv", "SHA-256 mismatch", check_hashes=True)

    def test_swapped_station_order_is_rejected(self):
        p = self.bundle / "stations.txt"
        lines = p.read_text(encoding="utf-8").splitlines()
        lines[0], lines[1] = lines[1], lines[0]
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._expect_fail("stations.txt")

    def test_nan_snapshot_is_rejected(self):
        p = self.bundle / "snapshots.npy"
        snap = np.load(p, allow_pickle=False)
        snap[0, 0, 0] = np.nan
        np.save(p, snap, allow_pickle=False)
        self._expect_fail("snapshots.npy", "NaN")

    def test_stats_computed_on_all_days_are_rejected(self):
        # Leaking validation/test days into the stats must be caught.
        raw = (self.bundle / "gnn_daily.csv").read_text(encoding="utf-8").splitlines()
        header = raw[0].split(",")
        cols = [header.index(c) for c in vf.FEATURE_ORDER]
        values = np.array([[float(r.split(",")[c]) for c in cols] for r in raw[1:]], dtype=np.float64)
        mean_all = values.mean(axis=0)
        (self.bundle / "mean_values.csv").write_text(
            ",".join(vf.FEATURE_ORDER) + "\n" + ",".join(repr(float(v)) for v in mean_all) + "\n",
            encoding="utf-8")
        self._expect_fail("mean_values.csv", "train-days mean")

    def test_truncated_test_slice_is_rejected(self):
        p = self.bundle / "test_data.csv"
        lines = p.read_text(encoding="utf-8").splitlines()
        p.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        self._expect_fail("test_data.csv", "3240")

    def test_tampered_edge_index_is_rejected(self):
        ei = vf.load_checkpoint(self.bundle / "edge_index.pt").copy()
        ei[1, 0], ei[1, 1] = ei[1, 1], ei[1, 0]
        bf.save_torch(bf._Tensor("0", ei), str(self.bundle / "edge_index.pt"), "edge_index")
        self._expect_fail("edge_index.pt", "graph recipe")

    def test_missing_not_for_science_label_is_rejected(self):
        p = self.bundle / "manifest.json"
        manifest = json.loads(p.read_text(encoding="utf-8"))
        manifest["not_for_science"] = False
        manifest["fixture_label"] = ""
        p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        self._expect_fail("not_for_science")


if __name__ == "__main__":
    unittest.main(verbosity=2)
