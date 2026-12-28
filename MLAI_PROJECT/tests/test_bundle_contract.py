# -*- coding: utf-8 -*-
"""Person A exporter-side contract tests (step A6).

Runs against the committed synthetic fixture (numpy only) and, when present on
disk, against the real 72-station bundles:
  MLAI_PROJECT/gnn_ready_export/gnn_ready
  MLAI_PROJECT/gnn_ready_export/gnn_ready_raw_baseline

Real bundle paths can be overridden with env vars GNN_READY_BUNDLE and
GNN_READY_RAW_BASELINE. On a clean clone without the real bundles (and without
the pandas-dependent work tables) the real-data tests skip cleanly; the fixture
and validator tamper tests still pass with numpy only.

Run from the repo root:
    python -m unittest discover -s MLAI_PROJECT/tests -v
"""
from __future__ import annotations

import csv
import functools
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXPORT_DIR = ROOT / "MLAI_PROJECT" / "gnn_ready_export"
sys.path.insert(0, str(EXPORT_DIR))

import validate_bundle as vb  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "gnn_ready_fixture"
CORRECTED = Path(os.environ.get("GNN_READY_BUNDLE", str(EXPORT_DIR / "gnn_ready")))
RAW = Path(os.environ.get("GNN_READY_RAW_BASELINE", str(EXPORT_DIR / "gnn_ready_raw_baseline")))
WORK = ROOT / "MLAI_PROJECT" / "work"
STATION_MASTER = ROOT / "MLAI_PROJECT" / "data" / "processed" / "ground" / "station_master.csv"


@functools.lru_cache(maxsize=None)
def _verify_cached(path_str: str, companion_str: str | None) -> dict:
    return vb.verify_bundle(path_str, companion=companion_str)


def _verified_corrected() -> dict:
    return _verify_cached(str(CORRECTED), str(RAW) if RAW.is_dir() else None)


def _verified_raw() -> dict:
    return _verify_cached(str(RAW), str(CORRECTED) if CORRECTED.is_dir() else None)


def _read_stations(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


# ---------------------------------------------------------------------------
# Fixture + validator tamper tests (always run; numpy only)
# ---------------------------------------------------------------------------
class FixtureValidatorTests(unittest.TestCase):
    def _copy_fixture(self) -> Path:
        tmp = tempfile.mkdtemp(prefix="gnn_bundle_test_")
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        dst = Path(tmp) / "bundle"
        shutil.copytree(FIXTURE, dst)
        return dst

    def test_fixture_passes_full_validation(self):
        info = vb.verify_bundle(FIXTURE)
        self.assertEqual(info["bundle_role"], "fixture")
        self.assertEqual(info["stations"], 72)
        self.assertEqual(info["files_checked"], 10)
        self.assertEqual(info["hashes_verified"], 10)
        self.assertEqual(info["windows"], [11, 11, 11])

    def test_missing_not_for_science_is_rejected(self):
        bundle = self._copy_fixture()
        mpath = bundle / "manifest.json"
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        manifest["not_for_science"] = False
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(vb.CheckError):
            vb.verify_bundle(bundle)

    def test_tampered_snapshot_hash_is_rejected(self):
        bundle = self._copy_fixture()
        spath = bundle / "snapshots.npy"
        data = bytearray(spath.read_bytes())
        data[-1] ^= 0xFF
        spath.write_bytes(bytes(data))
        with self.assertRaises(vb.CheckError):
            vb.verify_bundle(bundle)

    def test_swapped_station_order_is_rejected(self):
        bundle = self._copy_fixture()
        path = bundle / "stations.txt"
        lines = _read_stations(path)
        lines[0], lines[1] = lines[1], lines[0]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaises(vb.CheckError):
            vb.verify_bundle(bundle, check_hashes=False)

    def test_changed_stats_csv_is_rejected(self):
        bundle = self._copy_fixture()
        path = bundle / "mean_values.csv"
        header, rows = vb._read_csv_rows(path)
        vals = [str(float(v) + 0.5) for v in rows[0]]
        path.write_text(",".join(header) + "\n" + ",".join(vals) + "\n", encoding="utf-8")
        with self.assertRaises(vb.CheckError):
            vb.verify_bundle(bundle, check_hashes=False)


# ---------------------------------------------------------------------------
# Real bundle tests (skip cleanly when bundles are absent)
# ---------------------------------------------------------------------------
@unittest.skipUnless(CORRECTED.is_dir() or RAW.is_dir(),
                     "real gnn_ready bundles not present on this machine")
class RealBundleTests(unittest.TestCase):
    @unittest.skipUnless(CORRECTED.is_dir(), "gnn_ready bundle not present")
    def test_corrected_bundle_is_contract_valid(self):
        info = _verified_corrected()
        self.assertEqual(info["bundle_role"], "production")
        self.assertEqual(info["manifest"]["bundle_name"], "gnn_ready")
        self.assertEqual(info["stations"], 72)
        self.assertEqual(info["days"], 15685)
        self.assertEqual(info["gnn_daily_days"], 15825)
        self.assertEqual(info["windows"], [15291, 132, 115])
        self.assertEqual(info["files_checked"], len(info["manifest"]["files"]))
        self.assertEqual(info["hashes_verified"], info["files_checked"])
        self.assertGreaterEqual(info["hashes_verified"], 7)
        self.assertEqual([e["name"] for e in info["manifest"]["files"][:7]], vb.FILES_1_7)
        self.assertTrue(info["manifest"]["correction"]["applied"])
        self.assertGreater(info["target_consistency"]["gnn_daily_min_max_gap"], 0.0)
        self.assertGreater(info["target_consistency"]["test_min_max_gap"], 0.0)
        if RAW.is_dir():
            self.assertTrue(info["cross_bundle_checked"])

    @unittest.skipUnless(RAW.is_dir(), "gnn_ready_raw_baseline bundle not present")
    def test_raw_baseline_bundle_is_contract_valid(self):
        info = _verified_raw()
        self.assertEqual(info["bundle_role"], "raw_baseline")
        self.assertEqual(info["manifest"]["bundle_name"], "gnn_ready_raw_baseline")
        self.assertEqual(info["stations"], 72)
        self.assertEqual(info["days"], 15685)
        self.assertEqual(info["gnn_daily_days"], 15825)
        self.assertEqual(info["windows"], [15291, 132, 115])
        self.assertEqual(info["files_checked"], len(info["manifest"]["files"]))
        self.assertEqual(info["hashes_verified"], info["files_checked"])
        self.assertGreaterEqual(info["hashes_verified"], 7)
        self.assertEqual([e["name"] for e in info["manifest"]["files"][:7]], vb.FILES_1_7)
        self.assertFalse(info["manifest"]["correction"]["applied"])
        self.assertGreater(info["target_consistency"]["gnn_daily_min_max_gap"], 0.0)
        self.assertGreater(info["target_consistency"]["test_min_max_gap"], 0.0)

    @unittest.skipUnless(CORRECTED.is_dir() and RAW.is_dir(), "both bundles are required")
    def test_bundles_differ_only_in_target_columns(self):
        summary = vb.compare_bundles(CORRECTED, RAW)
        self.assertEqual(summary["gnn_daily"], {"T2M_MAX": 1139400, "T2M_MIN": 1139400})
        self.assertEqual(summary["test_data"], {"T2M_MAX": 3240, "T2M_MIN": 3240})
        self.assertTrue(summary["stats_non_target_identical"])

    @unittest.skipUnless(CORRECTED.is_dir(), "gnn_ready bundle not present")
    def test_stations_follow_station_master_order(self):
        stations = _read_stations(CORRECTED / "stations.txt")
        self.assertEqual(len(stations), 72)
        self.assertEqual(len(set(stations)), 72)
        if not STATION_MASTER.is_file():
            self.skipTest("station_master.csv not present")
        with open(STATION_MASTER, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            i_name = header.index("station_name")
            order = {}
            for idx, row in enumerate(reader):
                if len(row) > i_name and row[i_name] not in order:
                    order[row[i_name]] = idx
        self.assertTrue(all(s in order for s in stations))
        positions = [order[s] for s in stations]
        self.assertEqual(positions, sorted(positions), "stations.txt is not in station_master order")

    @unittest.skipUnless(CORRECTED.is_dir() and RAW.is_dir(), "both bundles are required")
    def test_stats_reflect_each_bundle_targets(self):
        mc = _verified_corrected()["manifest"]
        mr = _verified_raw()["manifest"]
        sha_c = {e["name"]: e["sha256"] for e in mc["files"]}
        sha_r = {e["name"]: e["sha256"] for e in mr["files"]}
        for name, label in [("mean_values.csv", "mean_values.csv"),
                            ("std_values.csv", "std_values.csv"),
                            ("snapshots.npy", "snapshots.npy")]:
            self.assertNotEqual(sha_c[name], sha_r[name],
                                f"{label} should differ between corrected and raw targets")


# ---------------------------------------------------------------------------
# Exporter work-table checks (skip when MLAI_PROJECT/work/ is absent)
# ---------------------------------------------------------------------------
@unittest.skipUnless(
    (WORK / "stations.txt").is_file() and (WORK / "locations.csv").is_file(),
    "exporter work/ tables not present on this machine",
)
class ExporterWorkTableTests(unittest.TestCase):
    def test_station_selection_and_locations(self):
        stations = _read_stations(WORK / "stations.txt")
        self.assertEqual(len(stations), 72)
        self.assertEqual(len(set(stations)), 72)
        with open(WORK / "locations.csv", "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            self.assertEqual(header, ["Location", "Latitude", "Longitude", "Altitude"])
            rows = list(reader)
        self.assertEqual([r[0] for r in rows], stations)
        lat = [float(r[1]) for r in rows]
        lon = [float(r[2]) for r in rows]
        alt = [float(r[3]) for r in rows]
        self.assertTrue(all(26.0 < v < 31.0 for v in lat))
        self.assertTrue(all(80.0 < v < 89.0 for v in lon))
        self.assertTrue(all(60.0 < v < 5000.0 for v in alt))

    @unittest.skipUnless(
        (WORK / "raw_72.csv").is_file() and (WORK / "gnn_daily_corrected.csv").is_file(),
        "raw/corrected work tables not present on this machine",
    )
    def test_correction_only_changes_target_columns(self):
        try:
            import pandas as pd
        except Exception:
            self.skipTest("pandas not installed; work-table comparison skipped")
        raw = pd.read_csv(WORK / "raw_72.csv")
        cor = pd.read_csv(WORK / "gnn_daily_corrected.csv")
        self.assertEqual(raw.shape, (1139400, 20))
        self.assertEqual(cor.shape, (1139400, 20))
        self.assertEqual(list(raw.columns), list(cor.columns))
        self.assertFalse(raw.isna().any().any())
        self.assertFalse(cor.isna().any().any())
        changed = [c for c in raw.columns
                   if c not in ("T2M_MAX", "T2M_MIN") and not raw[c].equals(cor[c])]
        self.assertEqual(changed, [], f"non-target columns changed: {changed}")
        self.assertTrue((cor["T2M_MAX"] > cor["T2M_MIN"]).all())
        self.assertTrue((raw["T2M_MAX"] > raw["T2M_MIN"]).all())
        self.assertTrue((cor["T2M_MAX"] != raw["T2M_MAX"]).any())
        self.assertTrue((cor["T2M_MIN"] != raw["T2M_MIN"]).any())


if __name__ == "__main__":
    unittest.main()
