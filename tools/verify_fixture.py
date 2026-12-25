# -*- coding: utf-8 -*-
"""Strict Day-0 validator for the synthetic gnn_ready fixture bundle.

Checks the fixture against contract/GNN_READY_CONTRACT.md using only the
standard library + numpy. PyTorch is optional: if it is installed the .pt/.pth
files are loaded with torch.load(weights_only=True); otherwise a small reader
parses PyTorch's zip checkpoint format directly.

Usage (from the repo root):
    python tools/verify_fixture.py
    python tools/verify_fixture.py --bundle tests/fixtures/gnn_ready_fixture
    python tools/verify_fixture.py --no-hashes      # skip SHA-256 (debugging)

The same functions are imported by tests/test_bundle_contract.py.
Everything about this fixture is NOT FOR SCIENCE: synthetic values only.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import io
import json
import math
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Contract constants (keep in sync with contract/GNN_READY_CONTRACT.md)
# --------------------------------------------------------------------------
FEATURE_ORDER = [
    "T2M", "T2MWET", "TS", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR",
    "PS", "WS10M", "WS10M_MAX", "WS10M_MIN", "WS50M", "WS50M_MAX", "WS50M_MIN",
]
TARGET_IDX = [3, 4, 5, 6]
TARGET_NAMES = ["T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR"]
NASA_COLUMNS = [
    "T2M", "T2MWET", "TS", "T2M_RANGE", "T2M_MAX", "T2M_MIN", "QV2M", "RH2M",
    "PRECTOTCORR", "PS", "WS10M", "WS10M_MAX", "WS10M_MIN", "WS10M_RANGE",
    "WS50M", "WS50M_MAX", "WS50M_MIN", "WS50M_RANGE",
]
FILES = [
    "stations.txt", "locations.csv", "gnn_daily.csv", "mean_values.csv",
    "std_values.csv", "snapshots.npy", "test_data.csv",
    "edge_index.pt", "edge_weights.pt", "model_gnn.pth",
]
N_NODES = 72
SNAPSHOT_DAYS = 180
SPLIT_DAYS = {"train": 60, "val": 60, "test": 60}
TEST_DATA_DAYS = 45
INPUT_DAYS = 43
HORIZON_DAYS = 7
DESIRED_RATIO = 0.33
SEED = 42

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_BUNDLE = REPO_ROOT / "tests" / "fixtures" / "gnn_ready_fixture"


class CheckError(AssertionError):
    """A contract violation in a bundle."""


def check(cond, msg):
    if not cond:
        raise CheckError(msg)


# --------------------------------------------------------------------------
# Minimal PyTorch zip-checkpoint reader (torch is optional)
# --------------------------------------------------------------------------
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
            raise CheckError(f"unsupported storage type in checkpoint: torch.{name}")
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor", "_rebuild_tensor_v3"):
            def _rebuild(storage, offset, size, stride, *rest):
                return _TensorView(storage, offset, size, stride)
            return _rebuild
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, *rest: data
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        raise CheckError(f"unsupported global in checkpoint: {module}.{name}")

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
        check(len(pkl_names) == 1, f"{path.name}: expected one data.pkl record, found {len(pkl_names)}")
        pkl_name = pkl_names[0]
        prefix = pkl_name[: -len("data.pkl")]
        check(all(n == pkl_name or n.startswith(prefix) for n in names),
              f"{path.name}: unexpected archive records outside prefix {prefix!r}")
        if prefix + "byteorder" in names:
            check(z.read(prefix + "byteorder") == b"little",
                  f"{path.name}: only little-endian checkpoints are supported")
        stream = io.BytesIO(z.read(pkl_name))
        return _materialize(_TorchUnpickler(stream, z, prefix).load())


def _to_numpy(obj):
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):
        return obj.detach().cpu().numpy().copy()
    if isinstance(obj, collections.OrderedDict):
        return collections.OrderedDict((k, _to_numpy(v)) for k, v in obj.items())
    if isinstance(obj, dict):
        return {k: _to_numpy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_numpy(v) for v in obj)
    return obj


def load_checkpoint(path):
    """Load .pt/.pth as numpy arrays / OrderedDict; uses torch if available."""
    try:
        import torch  # noqa: F401
    except Exception:
        return load_torch_zip(path)
    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:  # very old torch without weights_only
        obj = torch.load(str(path), map_location="cpu")
    return _to_numpy(obj)


# --------------------------------------------------------------------------
# Graph recipe (port of Final_Preprocess_Global.createWeatherGraph for 72 nodes)
# --------------------------------------------------------------------------
def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def build_graph(lat, lon, alt, desired_ratio):
    """Deterministic 72-node graph: same steps as createWeatherGraph."""
    n = len(alt)
    max_alt_diff = float(np.max(alt) - np.min(alt))
    pairs, weights = [], []
    for i in range(n):
        for j in range(i + 1, n):
            sim = math.exp(-abs(float(alt[i]) - float(alt[j])) / max_alt_diff)
            if haversine_km(float(lat[i]), float(lon[i]), float(lat[j]), float(lon[j])) <= 5.0:
                sim = 1.0
            pairs.append((i, j))
            weights.append(sim)
    weights32 = np.asarray(weights, dtype=np.float32)
    threshold = float(np.percentile(weights32, (1.0 - desired_ratio) * 100.0))
    mask = weights32 > threshold
    kept = [(i, j) for (i, j), m in zip(pairs, mask) if m]
    kept_w = weights32[mask]
    src = np.array([p[0] for p in kept], dtype=np.int64)
    dst = np.array([p[1] for p in kept], dtype=np.int64)
    edge_index = np.concatenate([np.stack([src, dst]), np.stack([dst, src])], axis=1)
    edge_weights = np.concatenate([kept_w, kept_w])
    self_nodes = np.unique(edge_index[0])
    self_loop = np.stack([self_nodes, self_nodes])
    edge_index = np.concatenate([edge_index, self_loop], axis=1)
    edge_weights = np.concatenate([edge_weights, np.ones(len(self_nodes), dtype=np.float32)])
    return edge_index, edge_weights.astype(np.float32), threshold


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    check(len(rows) >= 1, f"{path.name}: empty CSV")
    return rows[0], rows[1:]


def _date_span(start_iso, days):
    start = dt.date.fromisoformat(start_iso)
    return [start + dt.timedelta(days=i) for i in range(days)]


def _check_ranges(vals, label):
    """vals: (..., 18) float array in NASA_COLUMNS order."""
    ci = {c: i for i, c in enumerate(NASA_COLUMNS)}
    check(np.isfinite(vals).all(), f"{label}: NaN or Inf found")
    check(np.all(vals[..., ci["T2M_MAX"]] > vals[..., ci["T2M_MIN"]]),
          f"{label}: found T2M_MAX <= T2M_MIN")
    check(np.all(vals[..., ci["PRECTOTCORR"]] >= 0.0), f"{label}: negative PRECTOTCORR")
    check(np.all((vals[..., ci["RH2M"]] >= 0.0) & (vals[..., ci["RH2M"]] <= 100.0)),
          f"{label}: RH2M outside [0, 100]")
    for hi, lo, rng in [("T2M_MAX", "T2M_MIN", "T2M_RANGE"),
                        ("WS10M_MAX", "WS10M_MIN", "WS10M_RANGE"),
                        ("WS50M_MAX", "WS50M_MIN", "WS50M_RANGE")]:
        diff = vals[..., ci[hi]] - vals[..., ci[lo]]
        check(np.allclose(vals[..., ci[rng]], diff, rtol=0.0, atol=0.011),
              f"{label}: {rng} does not equal {hi} - {lo}")


# --------------------------------------------------------------------------
# Main validator
# --------------------------------------------------------------------------
def verify_bundle(bundle_dir, check_hashes=True):
    """Validate a fixture bundle. Returns a summary dict; raises CheckError."""
    bundle = Path(bundle_dir)
    check(bundle.is_dir(), f"bundle folder not found: {bundle}")
    manifest_path = bundle / "manifest.json"
    check(manifest_path.is_file(), "manifest.json is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CheckError(f"manifest.json is not valid JSON: {exc}")

    # ---- manifest identity ------------------------------------------------
    check(manifest.get("schema_version") == "1.1", "manifest.schema_version must be '1.1'")
    check(manifest.get("bundle_role") == "fixture" and manifest.get("synthetic") is True,
          "manifest must declare bundle_role='fixture' and synthetic=true")
    check(manifest.get("not_for_science") is True and manifest.get("fixture_label") == "NOT FOR SCIENCE",
          "manifest must declare not_for_science=true and fixture_label='NOT FOR SCIENCE'")
    stations_exp = [f"SYNTH_{i:02d}" for i in range(1, N_NODES + 1)]
    check(manifest.get("node_count") == N_NODES and manifest.get("stations") == stations_exp,
          "manifest node_count/stations do not match SYNTH_01..SYNTH_72")
    check(manifest.get("seed") == SEED, f"manifest seed must be {SEED}")
    check(manifest.get("feature_order") == FEATURE_ORDER, "manifest feature_order differs from FEATURE_ORDER")
    check(manifest.get("target_idx") == TARGET_IDX and manifest.get("target_names") == TARGET_NAMES,
          "manifest target_idx/target_names differ from the contract")
    check(manifest.get("nasa_columns") == NASA_COLUMNS, "manifest nasa_columns differs from the contract")
    check(manifest.get("correction", {}).get("applied") is False,
          "fixture manifest must state correction.applied=false")

    # ---- files, hashes and manifest metadata ------------------------------
    entries = manifest.get("files")
    check(isinstance(entries, list) and [e.get("name") for e in entries] == FILES,
          f"manifest.files must list the 10 contract files in order: {FILES}")
    by_name = {e["name"]: e for e in entries}
    sha_count = 0
    for name in FILES:
        p = bundle / name
        check(p.is_file(), f"missing contract file: {name}")
        listed = by_name[name].get("sha256")
        check(isinstance(listed, str) and len(listed) == 64, f"manifest: bad sha256 entry for {name}")
        if check_hashes:
            actual = sha256_file(p)
            check(actual == listed, f"{name}: SHA-256 mismatch (manifest {listed}, actual {actual})")
            sha_count += 1

    # ---- 1. stations.txt --------------------------------------------------
    lines = (bundle / "stations.txt").read_text(encoding="utf-8").splitlines()
    check(lines == stations_exp, "stations.txt must contain exactly SYNTH_01..SYNTH_72, one per line, in order")
    check(by_name["stations.txt"].get("rows") == N_NODES, "manifest: stations.txt rows must be 72")

    # ---- 2. locations.csv -------------------------------------------------
    header, rows = _read_csv(bundle / "locations.csv")
    check(header == ["Location", "Latitude", "Longitude", "Altitude"],
          f"locations.csv header must be Location,Latitude,Longitude,Altitude (got {header})")
    check(len(rows) == N_NODES, f"locations.csv must have 72 rows (got {len(rows)})")
    check(all(len(r) == 4 for r in rows), "locations.csv: every row must have 4 fields")
    check([r[0] for r in rows] == stations_exp, "locations.csv: Location order differs from stations.txt")
    lat = np.array([float(r[1]) for r in rows])
    lon = np.array([float(r[2]) for r in rows])
    alt = np.array([float(r[3]) for r in rows])
    check(np.isfinite(lat).all() and np.isfinite(lon).all() and np.isfinite(alt).all(),
          "locations.csv: NaN/Inf coordinates")
    check((lat > 26.0).all() and (lat < 31.0).all(), "locations.csv: Latitude outside the fixture range")
    check((lon > 80.0).all() and (lon < 89.0).all(), "locations.csv: Longitude outside the fixture range")
    check((alt > 50.0).all() and (alt < 5000.0).all(), "locations.csv: Altitude outside the fixture range")
    check(by_name["locations.csv"].get("rows") == N_NODES, "manifest: locations.csv rows must be 72")

    # ---- date plan from the manifest --------------------------------------
    dr = manifest.get("date_range", {})
    check(dr.get("days") == SNAPSHOT_DAYS, f"manifest date_range.days must be {SNAPSHOT_DAYS}")
    snap_dates = _date_span(dr.get("start"), SNAPSHOT_DAYS)
    check(dr.get("end") == snap_dates[-1].isoformat(), "manifest date_range.end is inconsistent with start + 180 days")
    splits = manifest.get("splits", {})
    offset = 0
    for name in ("train", "val", "test"):
        days = SPLIT_DAYS[name]
        sp = splits.get(name, {})
        exp = {"start": snap_dates[offset].isoformat(), "end": snap_dates[offset + days - 1].isoformat(), "days": days}
        check(sp == exp, f"manifest splits.{name} must be {exp} (got {sp})")
        offset += days
    check(offset == SNAPSHOT_DAYS, "manifest splits must cover all 180 days")

    td = manifest.get("test_data", {})
    test_start = snap_dates[-1] + dt.timedelta(days=1)
    test_dates = _date_span(test_start.isoformat(), TEST_DATA_DAYS)
    check(td == {"rows": N_NODES * TEST_DATA_DAYS, "days": TEST_DATA_DAYS,
                 "start": test_dates[0].isoformat(), "end": test_dates[-1].isoformat()},
          f"manifest test_data is inconsistent: {td}")

    win = manifest.get("windows", {})
    exp_win = {"input_days": INPUT_DAYS, "horizon_days": HORIZON_DAYS, "train": 11, "val": 11, "test": 11}
    check(win == exp_win, f"manifest windows must be {exp_win} (got {win})")
    check(manifest.get("stats", {}).get("ddof") == 1 and manifest.get("stats", {}).get("train_only") is True,
          "manifest stats must declare ddof=1 and train_only=true")

    # ---- 3. gnn_daily.csv -------------------------------------------------
    header, rows = _read_csv(bundle / "gnn_daily.csv")
    check(header == ["Date", "Location"] + NASA_COLUMNS,
          "gnn_daily.csv header must be Date,Location + the 18 NASA columns")
    check(len(rows) == N_NODES * SNAPSHOT_DAYS,
          f"gnn_daily.csv must have {N_NODES * SNAPSHOT_DAYS} rows (got {len(rows)})")
    check(all(len(r) == 20 for r in rows), "gnn_daily.csv: every row must have 20 fields")
    iso_snap = [d.isoformat() for d in snap_dates]
    station_blocks = []
    for i, st in enumerate(stations_exp):
        block = rows[i * SNAPSHOT_DAYS:(i + 1) * SNAPSHOT_DAYS]
        check(all(r[1] == st for r in block),
              f"gnn_daily.csv: rows {i * SNAPSHOT_DAYS}..{(i + 1) * SNAPSHOT_DAYS - 1} must all be {st}")
        check([r[0] for r in block] == iso_snap,
              f"gnn_daily.csv: {st} dates must run {iso_snap[0]}..{iso_snap[-1]} in order")
        station_blocks.append([r[2:] for r in block])
    try:
        raw_vals = np.array(station_blocks, dtype=np.float64)  # (72, 180, 18)
    except ValueError:
        raise CheckError("gnn_daily.csv: non-numeric or missing NASA values")
    check(np.isfinite(raw_vals).all(), "gnn_daily.csv: NaN or Inf found")
    _check_ranges(raw_vals, "gnn_daily.csv")
    daily = np.transpose(raw_vals, (1, 0, 2))  # (180, 72, 18)
    check(by_name["gnn_daily.csv"].get("rows") == N_NODES * SNAPSHOT_DAYS,
          "manifest: gnn_daily.csv rows metadata is wrong")

    # ---- 4-5. mean_values.csv / std_values.csv (train days only, ddof=1) --
    feat_idx = [NASA_COLUMNS.index(c) for c in FEATURE_ORDER]
    feats = daily[:, :, feat_idx]                              # (180, 72, 14)
    train_n = SPLIT_DAYS["train"]
    train_flat = feats[:train_n].reshape(-1, len(FEATURE_ORDER))
    mean_calc = train_flat.mean(axis=0, dtype=np.float64)
    std_calc = train_flat.std(axis=0, ddof=1, dtype=np.float64)
    full_mean = feats.reshape(-1, len(FEATURE_ORDER)).mean(axis=0, dtype=np.float64)
    check(np.all(std_calc > 0), "gnn_daily.csv: zero-variance feature in the training split")
    check(not np.allclose(mean_calc, full_mean, rtol=0.0, atol=1e-3),
          "train-only check failed: train mean equals the all-days mean")

    stats = {}
    for fname in ("mean_values.csv", "std_values.csv"):
        header, rows = _read_csv(bundle / fname)
        check(header == FEATURE_ORDER, f"{fname}: header must be the 14 FEATURE_ORDER names")
        check(len(rows) == 1 and len(rows[0]) == 14, f"{fname}: must have 1 row x 14 columns")
        try:
            stats[fname] = np.array([float(v) for v in rows[0]], dtype=np.float64)
        except ValueError:
            raise CheckError(f"{fname}: non-numeric value")
    mean_csv, std_csv = stats["mean_values.csv"], stats["std_values.csv"]
    check(np.isfinite(mean_csv).all() and np.isfinite(std_csv).all(), "stats: NaN/Inf found")
    check(np.allclose(mean_csv, mean_calc, rtol=0.0, atol=1e-9),
          "mean_values.csv does not equal the train-days mean of gnn_daily.csv (all 72 nodes)")
    check(np.allclose(std_csv, std_calc, rtol=0.0, atol=1e-9),
          "std_values.csv does not equal the train-days sample std (ddof=1) of gnn_daily.csv")
    std_ddof0 = train_flat.std(axis=0, ddof=0, dtype=np.float64)
    check(not np.allclose(std_csv, std_ddof0, rtol=0.0, atol=1e-6),
          "std_values.csv looks like ddof=0, but the contract requires ddof=1")

    # ---- 6. snapshots.npy -------------------------------------------------
    snap = np.load(bundle / "snapshots.npy", allow_pickle=False)
    check(snap.dtype == np.float32, f"snapshots.npy dtype must be float32 (got {snap.dtype})")
    check(snap.shape == (SNAPSHOT_DAYS, N_NODES, 14),
          f"snapshots.npy shape must be (180, 72, 14) (got {snap.shape})")
    check(np.isfinite(snap).all(), "snapshots.npy: NaN or Inf found")
    expected_snap = ((feats - mean_calc[None, None, :]) / std_calc[None, None, :]).astype(np.float32)
    check(np.allclose(snap, expected_snap, rtol=1e-5, atol=1e-5),
          "snapshots.npy is not (gnn_daily train-stats normalized) in (day, station, feature) order")
    check(by_name["snapshots.npy"].get("shape") == [SNAPSHOT_DAYS, N_NODES, 14]
          and by_name["snapshots.npy"].get("dtype") == "float32",
          "manifest: snapshots.npy shape/dtype metadata is wrong")
    snap_train = snap[:train_n].astype(np.float64).reshape(-1, 14)
    check(np.all(np.abs(snap_train.mean(axis=0)) < 1e-3),
          "snapshots.npy: train-slice per-feature mean is not ~0")
    check(np.all(np.abs(snap_train.std(axis=0, ddof=1) - 1.0) < 1e-3),
          "snapshots.npy: train-slice per-feature std is not ~1 (ddof=1)")

    # ---- 7. test_data.csv -------------------------------------------------
    header, rows = _read_csv(bundle / "test_data.csv")
    check(header == ["Date", "Location", "Latitude", "Longitude"] + NASA_COLUMNS,
          "test_data.csv header must be Date,Location,Latitude,Longitude + the 18 NASA columns")
    check(len(rows) == N_NODES * TEST_DATA_DAYS,
          f"test_data.csv must have {N_NODES * TEST_DATA_DAYS} rows (got {len(rows)})")
    check(all(len(r) == 22 for r in rows), "test_data.csv: every row must have 22 fields")
    iso_test = [d.isoformat() for d in test_dates]
    test_blocks = []
    for i, st in enumerate(stations_exp):
        block = rows[i * TEST_DATA_DAYS:(i + 1) * TEST_DATA_DAYS]
        check(all(r[1] == st for r in block),
              f"test_data.csv: rows {i * TEST_DATA_DAYS}..{(i + 1) * TEST_DATA_DAYS - 1} must all be {st}")
        check([r[0] for r in block] == iso_test,
              f"test_data.csv: {st} dates must run {iso_test[0]}..{iso_test[-1]} in order")
        for r in block:
            check(abs(float(r[2]) - lat[i]) < 1e-9 and abs(float(r[3]) - lon[i]) < 1e-9,
                  f"test_data.csv: Lat/Lon for {st} differ from locations.csv")
        test_blocks.append([r[4:] for r in block])
    try:
        test_vals = np.array(test_blocks, dtype=np.float64)  # (72, 45, 18)
    except ValueError:
        raise CheckError("test_data.csv: non-numeric or missing NASA values")
    _check_ranges(test_vals, "test_data.csv")
    ci = {c: i for i, c in enumerate(NASA_COLUMNS)}
    check(test_vals[..., ci["T2M"]].min() > -40.0 and test_vals[..., ci["T2M"]].max() < 60.0,
          "test_data.csv: T2M outside plausible raw values")
    check(test_vals[..., ci["PS"]].min() > 300.0 and test_vals[..., ci["PS"]].max() < 1100.0,
          "test_data.csv: PS outside plausible raw values")
    check(float(test_vals[..., ci["T2M"]].std(ddof=0)) > 1.5,
          "test_data.csv: T2M looks normalized; it must hold raw values")
    check(by_name["test_data.csv"].get("rows") == N_NODES * TEST_DATA_DAYS,
          "manifest: test_data.csv rows metadata is wrong")

    # ---- 8-9. edge_index.pt / edge_weights.pt -----------------------------
    ei = load_checkpoint(bundle / "edge_index.pt")
    ew = load_checkpoint(bundle / "edge_weights.pt")
    check(isinstance(ei, np.ndarray) and ei.dtype == np.int64,
          f"edge_index.pt must be an int64 tensor (got {type(ei).__name__} {getattr(ei, 'dtype', None)})")
    check(isinstance(ew, np.ndarray) and ew.dtype == np.float32,
          f"edge_weights.pt must be a float32 tensor (got {type(ew).__name__} {getattr(ew, 'dtype', None)})")
    check(ei.ndim == 2 and ei.shape[0] == 2, f"edge_index.pt shape must be (2, E) (got {ei.shape})")
    check(ew.ndim == 1 and ew.shape[0] == ei.shape[1],
          f"edge_weights.pt shape {ew.shape} does not match edge_index {ei.shape}")
    E = int(ei.shape[1])
    g = manifest.get("graph", {})
    check(g.get("nodes") == N_NODES and g.get("undirected") is True and g.get("desired_ratio") == DESIRED_RATIO,
          f"manifest graph must declare nodes=72, undirected=true, desired_ratio={DESIRED_RATIO}")
    check(g.get("undirected_pairs") == 844 and g.get("self_loops") == N_NODES and g.get("edges") == 1760,
          f"manifest graph counts must be undirected_pairs=844, self_loops=72, edges=1760 (got {g})")
    check(E == g.get("edges") == 2 * 844 + N_NODES,
          f"edge_index.pt has {E} edges; manifest/contract expect 1760 = 2*844 + 72")
    check(np.isfinite(ew).all() and np.all(ew > 0), "edge_weights.pt: weights must be finite and positive")
    check(int(ei.min()) >= 0 and int(ei.max()) < N_NODES, "edge_index.pt: node indices must be in 0..71")

    ei_calc, ew_calc, threshold = build_graph(lat, lon, alt, DESIRED_RATIO)
    check(np.array_equal(ei, ei_calc), "edge_index.pt does not match the deterministic graph recipe from locations.csv")
    check(np.allclose(ew, ew_calc, rtol=0.0, atol=1e-7),
          "edge_weights.pt does not match the deterministic graph recipe from locations.csv")
    check(abs(float(g.get("threshold")) - threshold) < 1e-6,
          f"manifest graph.threshold {g.get('threshold')} differs from computed {threshold:.8f}")

    self_mask = ei[0] == ei[1]
    self_nodes = ei[0, self_mask]
    check(len(self_nodes) == N_NODES and sorted(int(x) for x in self_nodes) == list(range(N_NODES)),
          "edge_index.pt: every node must have exactly one self-loop")
    check(np.allclose(ew[self_mask], 1.0, rtol=0.0, atol=1e-7),
          "edge_weights.pt: self-loop weights must be 1.0")
    pairs = {}
    for u, v, w in zip(ei[0].tolist(), ei[1].tolist(), ew.tolist()):
        if u != v:
            pairs.setdefault((u, v), []).append(w)
    check(len(pairs) == 2 * 844, f"edge_index.pt: expected 2*844 directed non-loop edges, found {len(pairs)}")
    for (u, v), ws in pairs.items():
        check(len(ws) == 1, f"edge_index.pt: duplicate edge ({u}, {v})")
        check((v, u) in pairs, f"edge_index.pt: edge ({u}, {v}) has no reverse edge")
        check(abs(ws[0] - pairs[(v, u)][0]) < 1e-7, f"edge_weights.pt: weights differ for ({u}, {v}) and ({v}, {u})")

    # ---- 10. model_gnn.pth (placeholder on the fixture) -------------------
    sd = load_checkpoint(bundle / "model_gnn.pth")
    model_meta = manifest.get("model", {})
    check(isinstance(sd, dict) and len(sd) > 0, "model_gnn.pth must hold a non-empty state_dict mapping")
    if model_meta.get("placeholder") is True:
        check(list(sd.keys()) == ["fixture_placeholder"], "model_gnn.pth placeholder keys changed")
        arr = sd["fixture_placeholder"]
        check(arr.dtype == np.float32 and arr.shape == (1,) and float(arr[0]) == 0.0,
              "model_gnn.pth placeholder value changed")
    else:
        for key, val in sd.items():
            check(isinstance(val, np.ndarray) and np.isfinite(val).all(),
                  f"model_gnn.pth: state_dict entry {key!r} is not a finite tensor")

    n_sha = sha_count if check_hashes else 0
    return {
        "bundle": str(bundle),
        "stations": N_NODES,
        "days": SNAPSHOT_DAYS,
        "windows": [win["train"], win["val"], win["test"]],
        "graph": {"edges": E, "undirected_pairs": 844, "self_loops": N_NODES,
                  "threshold": round(threshold, 8)},
        "hashes_verified": n_sha,
        "files": len(FILES) + 1,  # + manifest.json
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate the synthetic gnn_ready fixture bundle.")
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE), help="fixture bundle folder")
    parser.add_argument("--no-hashes", action="store_true", help="skip SHA-256 verification")
    args = parser.parse_args(argv)
    try:
        info = verify_bundle(args.bundle, check_hashes=not args.no_hashes)
    except CheckError as exc:
        print(f"FAIL: {exc}")
        return 1
    print(f"PASS  fixture bundle is contract-valid: {info['bundle']}")
    print(f"      stations={info['stations']}  days={info['days']}  windows={info['windows']}")
    print(f"      graph: edges={info['graph']['edges']}  undirected_pairs={info['graph']['undirected_pairs']}  "
          f"self_loops={info['graph']['self_loops']}  threshold={info['graph']['threshold']}")
    print(f"      files={info['files']} (10 contract files + manifest.json)  sha256 verified={info['hashes_verified']}")
    print("      NOT FOR SCIENCE: synthetic fixture data; never use for real forecasts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
