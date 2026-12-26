# -*- coding: utf-8 -*-
"""Strict bundle loader + manifest/SHA-256 validator for Person B (GNN & Training).

Loads a gnn_ready bundle (fixture or real) and validates it against the
contract in contract/GNN_READY_CONTRACT.md. Raises BundleError on any
mismatch; never repairs data.

Usage:
    from path_b.bundle import load_bundle
    bundle = load_bundle("tests/fixtures/gnn_ready_fixture")
    print(bundle.stations)        # list of 72 station names
    print(bundle.snapshots.shape) # (180, 72, 14) float32
    print(bundle.target_idx)      # [3, 4]
"""

from __future__ import annotations

import collections
import csv
import hashlib
import io
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Contract constants (keep in sync with contract/GNN_READY_CONTRACT.md)
# ---------------------------------------------------------------------------
FEATURE_ORDER = [
    "T2M", "T2MWET", "TS", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR",
    "PS", "WS10M", "WS10M_MAX", "WS10M_MIN", "WS50M", "WS50M_MAX", "WS50M_MIN",
]
TARGET_IDX = [3, 4]
TARGET_NAMES = ["T2M_MAX", "T2M_MIN"]
N_NODES = 72
SNAPSHOT_DAYS = 180
INPUT_DAYS = 43
HORIZON_DAYS = 7
TEST_DATA_DAYS = 45

EXPECTED_FILES = [
    "stations.txt", "locations.csv", "gnn_daily.csv", "mean_values.csv",
    "std_values.csv", "snapshots.npy", "test_data.csv",
    "edge_index.pt", "edge_weights.pt", "model_gnn.pth",
]

NASA_COLUMNS = [
    "T2M", "T2MWET", "TS", "T2M_RANGE", "T2M_MAX", "T2M_MIN", "QV2M", "RH2M",
    "PRECTOTCORR", "PS", "WS10M", "WS10M_MAX", "WS10M_MIN", "WS10M_RANGE",
    "WS50M", "WS50M_MAX", "WS50M_MIN", "WS50M_RANGE",
]

TEST_DATA_HEADER = [
    "Date", "Location", "Latitude", "Longitude",
] + NASA_COLUMNS


class BundleError(Exception):
    """A contract violation in a bundle."""


def check(cond, msg):
    if not cond:
        raise BundleError(msg)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Minimal PyTorch storage type shims so pickle can resolve torch.* without torch
_STORAGE_DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


class _StorageType:
    def __init__(self, name, dtype):
        self.__name__ = name
        self.dtype = dtype


class _StorageRef:
    def __init__(self, key, dtype, numel, zip_file, prefix):
        self.key = key
        self.dtype = dtype
        self.numel = numel
        self.zip_file = zip_file
        self.prefix = prefix

    def array(self):
        raw = self.zip_file.read(f"{self.prefix}data/{self.key}")
        itemsize = np.dtype(self.dtype).itemsize
        check(len(raw) == self.numel * itemsize,
              f"storage {self.key}: expected {self.numel * itemsize} bytes, found {len(raw)}")
        return np.frombuffer(raw, dtype=self.dtype, count=self.numel)


class _TensorView:
    def __init__(self, storage, offset, size, stride):
        self.storage = storage
        self.offset = int(offset)
        self.size = tuple(int(s) for s in size)
        self.stride = tuple(int(s) for s in stride)

    def numpy(self):
        base = self.storage.array()
        itemsize = base.dtype.itemsize
        if self.size == ():
            return np.array(base[self.offset], dtype=base.dtype)
        view = np.lib.stride_tricks.as_strided(
            base[self.offset:], shape=self.size,
            strides=tuple(s * itemsize for s in self.stride), writeable=False)
        return np.array(view, copy=True)


class _TorchUnpickler(pickle.Unpickler):
    def __init__(self, file, zip_file, prefix):
        super().__init__(file)
        self._zip = zip_file
        self._prefix = prefix

    def find_class(self, module, name):
        if module == "torch" and name in _STORAGE_DTYPES:
            return _StorageType(name, _STORAGE_DTYPES[name])
        if module == "torch" and name.endswith("Storage"):
            raise BundleError(f"unsupported storage type in checkpoint: torch.{name}")
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor", "_rebuild_tensor_v3"):
            def _rebuild(storage, offset, size, stride, *rest):
                return _TensorView(storage, offset, size, stride)
            return _rebuild
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, *rest: data
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        raise BundleError(f"unsupported global in checkpoint: {module}.{name}")

    def persistent_load(self, pid):
        check(isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage",
              f"unexpected persistent id in checkpoint: {pid!r}")
        _, stype, key, _location, numel = pid[:5]
        check(isinstance(stype, _StorageType),
              f"unexpected storage type in persistent id: {stype!r}")
        return _StorageRef(str(key), stype.dtype, int(numel), self._zip, self._prefix)


def _materialize(obj):
    if isinstance(obj, _TensorView):
        return obj.numpy()
    if isinstance(obj, collections.OrderedDict):
        return collections.OrderedDict((k, _materialize(v)) for k, v in obj.items())
    if isinstance(obj, dict):
        return {k: _materialize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_materialize(v) for v in obj)
    return obj


def load_torch_zip(path):
    """Load a PyTorch zip checkpoint (.pt/.pth) without importing torch."""
    path = Path(path)
    check(zipfile.is_zipfile(path), f"{path.name}: not a PyTorch zip checkpoint")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        pkl_names = [n for n in names if n == "data.pkl" or n.endswith("/data.pkl")]
        check(len(pkl_names) == 1, f"{path.name}: expected one data.pkl record")
        pkl_name = pkl_names[0]
        prefix = pkl_name[: -len("data.pkl")]
        if prefix + "byteorder" in names:
            check(z.read(prefix + "byteorder") == b"little",
                  f"{path.name}: only little-endian checkpoints are supported")
        stream = io.BytesIO(z.read(pkl_name))
        return _materialize(_TorchUnpickler(stream, z, prefix).load())


class Bundle:
    """A validated gnn_ready bundle."""

    def __init__(self, bundle_dir):
        self.dir = Path(bundle_dir)
        self._load()

    # ------------------------------------------------------------------
    def _load(self):
        b = self.dir

        # ---- manifest --------------------------------------------------
        manifest_path = b / "manifest.json"
        check(manifest_path.is_file(),
              f"manifest.json missing in {self.dir}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        check(self.manifest.get("schema_version") == "1.2",
              "manifest.schema_version must be '1.2'")
        check(self.manifest.get("bundle_role") == "fixture",
              "manifest.bundle_role must be 'fixture'")
        check(self.manifest.get("not_for_science") is True,
              "manifest.not_for_science must be true")
        check(self.manifest.get("target_idx") == TARGET_IDX,
              f"manifest.target_idx must be {TARGET_IDX}")
        check(self.manifest.get("target_names") == TARGET_NAMES,
              f"manifest.target_names must be {TARGET_NAMES}")
        check(self.manifest.get("feature_order") == FEATURE_ORDER,
              "manifest.feature_order differs from FEATURE_ORDER")

        # ---- files + SHA-256 -------------------------------------------
        entries = self.manifest.get("files", [])
        by_name = {e["name"]: e for e in entries}
        check([e.get("name") for e in entries] == EXPECTED_FILES,
              f"manifest.files must list the 10 contract files: {EXPECTED_FILES}")

        for name in EXPECTED_FILES:
            p = b / name
            check(p.is_file(), f"missing contract file: {name}")
            listed = by_name[name].get("sha256")
            check(isinstance(listed, str) and len(listed) == 64,
                  f"manifest: bad sha256 entry for {name}")
            actual = sha256_file(p)
            check(actual == listed,
                  f"{name}: SHA-256 mismatch (manifest {listed}, actual {actual})")

        # ---- 1. stations.txt -------------------------------------------
        self.stations = (b / "stations.txt").read_text(
            encoding="utf-8").splitlines()
        check(len(self.stations) == N_NODES,
              f"stations.txt must have {N_NODES} lines "
              f"(got {len(self.stations)})")

        # ---- 2. locations.csv ------------------------------------------
        header, rows = self._read_csv(b / "locations.csv")
        check(header == ["Location", "Latitude", "Longitude", "Altitude"],
              "locations.csv header must be Location,Latitude,Longitude,Altitude")
        check(len(rows) == N_NODES,
              f"locations.csv must have {N_NODES} rows (got {len(rows)})")
        check([r[0] for r in rows] == self.stations,
              "locations.csv: Location order differs from stations.txt")
        self.locations = rows
        self.lat = np.array([float(r[1]) for r in rows])
        self.lon = np.array([float(r[2]) for r in rows])
        self.alt = np.array([float(r[3]) for r in rows])

        # ---- 4-5. mean_values.csv / std_values.csv ---------------------
        self.mean = self._load_stats_csv(b / "mean_values.csv")
        self.std = self._load_stats_csv(b / "std_values.csv")

        # ---- 6. snapshots.npy ------------------------------------------
        self.snapshots = np.load(b / "snapshots.npy", allow_pickle=False)
        check(self.snapshots.dtype == np.float32,
              f"snapshots.npy dtype must be float32 (got {self.snapshots.dtype})")
        check(self.snapshots.shape == (SNAPSHOT_DAYS, N_NODES, 14),
              f"snapshots.npy shape must be (180, 72, 14) "
              f"(got {self.snapshots.shape})")
        check(np.isfinite(self.snapshots).all(),
              "snapshots.npy: NaN or Inf found")

        # ---- 7. test_data.csv ------------------------------------------
        self.test_data = self._load_test_data(b / "test_data.csv")

        # ---- 8-9. edge_index.pt / edge_weights.pt ----------------------
        self.edge_index = load_torch_zip(b / "edge_index.pt")
        self.edge_weights = load_torch_zip(b / "edge_weights.pt")

        self.n = len(self.stations)

    # ------------------------------------------------------------------
    def _read_csv(self, path):
        with open(path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        check(len(rows) >= 1, f"{path.name}: empty CSV")
        return rows[0], rows[1:]

    def _load_stats_csv(self, path):
        header, rows = self._read_csv(path)
        check(header == FEATURE_ORDER,
              f"{path.name}: header must be FEATURE_ORDER")
        check(len(rows) == 1 and len(rows[0]) == 14,
              f"{path.name}: must have 1 row x 14 columns")
        return np.array([float(v) for v in rows[0]], dtype=np.float64)

    def _load_test_data(self, path):
        header, rows = self._read_csv(path)
        check(header == TEST_DATA_HEADER,
              f"test_data.csv header mismatch")
        check(len(rows) == N_NODES * TEST_DATA_DAYS,
              f"test_data.csv must have {N_NODES * TEST_DATA_DAYS} rows "
              f"(got {len(rows)})")
        return rows

    # ------------------------------------------------------------------
    def window_count(self, days):
        """Number of (43 input + 7 target) windows in a split of `days` days."""
        return max(0, days - INPUT_DAYS - HORIZON_DAYS + 1)

    def __repr__(self):
        return (f"Bundle(dir={self.dir}, stations={self.n}, "
                f"snapshots={self.snapshots.shape}, "
                f"target_idx={TARGET_IDX})")


def load_bundle(path):
    """Load and validate a bundle. Returns a Bundle instance."""
    return Bundle(path)
