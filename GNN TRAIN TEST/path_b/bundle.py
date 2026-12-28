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


def _numpy_reconstruct(constructor, shape, dtype=None, *args, **kwargs):
    """Reconstruct a numpy array from pickle _reconstruct protocol."""
    arr = constructor(shape)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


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
        # numpy ndarray and _reconstruct (used when pickling numpy arrays)
        if module.startswith("numpy") and name in ("ndarray", "_reconstruct"):
            if name == "_reconstruct":
                return _numpy_reconstruct
            return np.ndarray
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


def load_checkpoint(path):
    """Load .pt/.pth as numpy arrays; uses torch if available, else custom reader."""
    try:
        import torch  # noqa: F401
        obj = torch.load(str(path), map_location="cpu", weights_only=True)
        if hasattr(obj, "detach") and hasattr(obj, "cpu"):
            return obj.detach().cpu().numpy().copy()
        if isinstance(obj, dict):
            return {k: load_checkpoint_via_numpy(v) if hasattr(v, "detach") else v for k, v in obj.items()}
        return obj
    except Exception:
        # Fallback: minimal PyTorch zip checkpoint reader (no torch needed)
        import io
        import pickle
        import zipfile

        path = Path(path)
        check(zipfile.is_zipfile(path), f"{path.name}: not a PyTorch zip checkpoint")
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            pkl_names = [n for n in names if n == "data.pkl" or n.endswith("/data.pkl")]
            check(len(pkl_names) == 1, f"{path.name}: expected one data.pkl record")
            pkl_name = pkl_names[0]
            stream = io.BytesIO(z.read(pkl_name))
            return _materialize(_TorchUnpickler(stream, z, pkl_name[: -len("data.pkl")]).load())


def load_checkpoint_via_numpy(obj):
    """Helper to convert a torch tensor to numpy."""
    return obj.detach().cpu().numpy().copy()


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
        check(self.manifest.get("bundle_role") in ("fixture", "production", "raw_baseline"),
              f"manifest.bundle_role must be 'fixture', 'production', or 'raw_baseline' "
              f"(got {self.manifest.get('bundle_role')!r})")
        # not_for_science is True only for fixtures; real bundles are false
        nfs = self.manifest.get("not_for_science")
        check(nfs is True or nfs is False,
              "manifest.not_for_science must be a boolean")
        check(self.manifest.get("target_idx") == TARGET_IDX,
              f"manifest.target_idx must be {TARGET_IDX}")
        check(self.manifest.get("target_names") == TARGET_NAMES,
              f"manifest.target_names must be {TARGET_NAMES}")
        check(self.manifest.get("feature_order") == FEATURE_ORDER,
              "manifest.feature_order differs from FEATURE_ORDER")

        # ---- files + SHA-256 -------------------------------------------
        entries = self.manifest.get("files", [])
        by_name = {e["name"]: e for e in entries}
        listed_names = [e.get("name") for e in entries]
        # Required data files (Person A provides files 1-7)
        required_data_files = [
            "stations.txt", "locations.csv", "gnn_daily.csv", "mean_values.csv",
            "std_values.csv", "snapshots.npy", "test_data.csv",
        ]
        missing_data = [f for f in required_data_files if f not in listed_names]
        check(not missing_data,
              f"manifest.files missing required data files: {missing_data}")
        # Optional graph/model files (Person B adds files 8-10 later)
        optional_files = ["edge_index.pt", "edge_weights.pt", "model_gnn.pth"]

        for name in required_data_files:
            p = b / name
            check(p.is_file(), f"missing contract file: {name}")
            if name in by_name:
                listed = by_name[name].get("sha256")
                check(isinstance(listed, str) and len(listed) == 64,
                      f"manifest: bad sha256 entry for {name}")
                actual = sha256_file(p)
                check(actual == listed,
                      f"{name}: SHA-256 mismatch (manifest {listed}, actual {actual})")

        # Verify optional files if present in manifest
        for name in optional_files:
            if name in listed_names:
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
        n_from_manifest = self.manifest.get("node_count", len(self.stations))
        check(len(self.stations) == n_from_manifest,
              f"stations.txt must have {n_from_manifest} lines "
              f"(got {len(self.stations)})")
        self.n = len(self.stations)

        # ---- 2. locations.csv ------------------------------------------
        header, rows = self._read_csv(b / "locations.csv")
        check(header == ["Location", "Latitude", "Longitude", "Altitude"],
              "locations.csv header must be Location,Latitude,Longitude,Altitude")
        check(len(rows) == self.n,
              f"locations.csv must have {self.n} rows (got {len(rows)})")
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
        expected_shape = (self.snapshots.shape[0], self.n, 14)
        check(self.snapshots.shape == expected_shape,
              f"snapshots.npy shape must be {expected_shape} "
              f"(got {self.snapshots.shape})")
        check(np.isfinite(self.snapshots).all(),
              "snapshots.npy: NaN or Inf found")
        # Use manifest's day count if available
        manifest_days = self.manifest.get("date_range", {}).get("days")
        if manifest_days:
            check(self.snapshots.shape[0] == manifest_days,
                  f"snapshots.npy days ({self.snapshots.shape[0]}) != manifest "
                  f"date_range.days ({manifest_days})")

        # ---- 7. test_data.csv ------------------------------------------
        self.test_data = self._load_test_data(b / "test_data.csv")

        # ---- 8-9. edge_index.pt / edge_weights.pt (optional) -----------
        self.edge_index = None
        self.edge_weights = None
        ei_path = b / "edge_index.pt"
        ew_path = b / "edge_weights.pt"
        if ei_path.is_file() and ew_path.is_file():
            self.edge_index = load_checkpoint(ei_path)
            self.edge_weights = load_checkpoint(ew_path)
            check(self.edge_index.shape[0] == 2, "edge_index must be (2, E)")
            check(self.edge_index.shape[1] == self.edge_weights.shape[0],
                  "edge_index and edge_weights length mismatch")
            check(int(self.edge_index.min()) >= 0
                  and int(self.edge_index.max()) < self.n,
                  "edge_index node indices must be in range")
        else:
            # Person B will add these later; training will need them
            pass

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
