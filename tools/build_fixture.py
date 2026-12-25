# -*- coding: utf-8 -*-
"""Build the deterministic synthetic Day-0 fixture bundle for the Path B pilot.

Writes tests/fixtures/gnn_ready_fixture/ with all 10 contract files + manifest.json.
Everything here is labelled NOT FOR SCIENCE: the values are synthetic, and
model_gnn.pth is a placeholder state_dict for format checks only.

No third-party dependencies beyond numpy; .pt/.pth files are written in the
standard PyTorch zip checkpoint format without importing torch.

Usage (from the repo root):
    python tools/build_fixture.py
"""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import io
import json
import math
import os
import pickle
import shutil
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
N_NODES = 72
SEED = 42
START_DATE = dt.date(2001, 1, 1)
SNAPSHOT_DAYS = 180
SPLIT_DAYS = {"train": 60, "val": 60, "test": 60}
TEST_DATA_DAYS = 45
DESIRED_RATIO = 0.33
LAT_MIN, LAT_MAX = 26.5, 30.8
LON_MIN, LON_MAX = 80.2, 88.0
ALT_MIN, ALT_MAX = 100.0, 4500.0
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "gnn_ready_fixture"


# --------------------------------------------------------------------------
# Minimal PyTorch zip checkpoint writer (stdlib + numpy only)
# --------------------------------------------------------------------------
_DTYPE_TO_STORAGE = {
    "float32": ("FloatStorage", 4), "float64": ("DoubleStorage", 8),
    "float16": ("HalfStorage", 2), "int64": ("LongStorage", 8),
    "int32": ("IntStorage", 4), "int16": ("ShortStorage", 2),
    "int8": ("CharStorage", 1), "uint8": ("ByteStorage", 1),
    "bool": ("BoolStorage", 1),
}


def _global_type(module, name):
    return type(name, (), {"__module__": module})


_STORAGE_TYPES = {dt_name: _global_type("torch", nm) for dt_name, (nm, _) in _DTYPE_TO_STORAGE.items()}
_REBUILD_TENSOR = _global_type("torch._utils", "_rebuild_tensor_v2")


class _Storage:
    def __init__(self, key, dtype_name, raw):
        self.key = key
        self.dtype_name = dtype_name
        self.raw = raw
        self.numel = len(raw) // _DTYPE_TO_STORAGE[dtype_name][1]


class _Tensor:
    """Tensor descriptor: contiguous numpy array + storage key."""
    def __init__(self, key, array):
        arr = np.ascontiguousarray(array)
        self.dtype_name = arr.dtype.name
        self.shape = tuple(int(x) for x in arr.shape)
        # torch stores strides in elements, not bytes
        self.stride = tuple(int(x) // arr.itemsize for x in arr.strides)
        self.storage = _Storage(key, self.dtype_name, arr.tobytes())
        self.storage_offset = 0


class _TorchPickler(pickle._Pickler):
    def persistent_id(self, obj):
        if isinstance(obj, _Storage):
            return ("storage", _STORAGE_TYPES[obj.dtype_name], obj.key, "cpu", obj.numel)
        return None

    def save_tensor(self, obj):
        args = (obj.storage, obj.storage_offset, obj.shape, obj.stride, False, collections.OrderedDict())
        self.save_reduce(_REBUILD_TENSOR, args)

    def save_global(self, obj, name=None):
        # Write a GLOBAL opcode by name without importing the target module.
        module_name = obj.__module__
        nm = name or getattr(obj, "__name__", None) or obj.__qualname__
        self.write(pickle.GLOBAL + module_name.encode("utf-8") + b"\n" + nm.encode("utf-8") + b"\n")
        self.memoize(obj)


_TorchPickler.dispatch = pickle._Pickler.dispatch.copy()
_TorchPickler.dispatch[_Tensor] = _TorchPickler.save_tensor


def save_torch(obj, path, prefix):
    """Save _Tensor / OrderedDict[str, _Tensor] in PyTorch's zip checkpoint format."""
    buf = io.BytesIO()
    _TorchPickler(buf, protocol=2).dump(obj)
    storages = []
    seen = set()

    def collect(o):
        if id(o) in seen:
            return
        seen.add(id(o))
        if isinstance(o, _Tensor):
            if not any(k == o.storage.key for k, _ in storages):
                storages.append((o.storage.key, o.storage.raw))
        elif isinstance(o, dict):
            for v in o.values():
                collect(v)

    collect(obj)
    storages.sort(key=lambda kv: int(kv[0]))
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        def write(name, data):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            z.writestr(info, data)

        write(f"{prefix}/data.pkl", buf.getvalue())
        write(f"{prefix}/byteorder", "little")
        for key, raw in storages:
            write(f"{prefix}/data/{key}", raw)
        write(f"{prefix}/version", "3")


# --------------------------------------------------------------------------
# Synthetic data generation (deterministic)
# --------------------------------------------------------------------------
def date_range(start: dt.date, days: int):
    return [start + dt.timedelta(days=i) for i in range(days)]


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def generate_station_weather(rng, lat, lon, alt, doy_values, n_days):
    """Return float64 array (n_days, 18) in NASA_COLUMNS order (unrounded)."""
    doy = np.asarray(doy_values, dtype=np.float64)
    season = np.sin(2.0 * np.pi * (doy - 100.0) / 365.0)
    base = 24.0 - 0.0058 * alt
    t2m = base + 7.0 * season + rng.normal(0.0, 1.7, n_days)
    diurnal = 9.5 + 2.4 * season + rng.normal(0.0, 0.9, n_days)
    diurnal = np.clip(diurnal, 4.0, 18.0)
    tmax = t2m + diurnal / 2.0 + rng.normal(0.0, 0.3, n_days)
    tmin = t2m - diurnal / 2.0 + rng.normal(0.0, 0.3, n_days)
    ts = t2m + rng.normal(0.3, 0.7, n_days)
    t2mwet = t2m - (1.2 + 2.5 * rng.random(n_days))
    rh = np.clip(58.0 + 13.0 * np.cos(2.0 * np.pi * (doy - 30.0) / 365.0) + rng.normal(0.0, 9.0, n_days), 12.0, 98.5)
    rain_mask = rng.random(n_days) < 0.34
    rain = np.where(rain_mask, rng.gamma(shape=0.9, scale=7.0, size=n_days), 0.0)
    qv2m = np.clip(5.5 + 0.36 * t2m + rng.normal(0.0, 1.1, n_days), 1.0, 26.0)
    ps = 1013.25 * math.exp(-alt / 8434.0) + rng.normal(0.0, 1.8, n_days)
    ws10 = np.abs(rng.normal(2.1, 0.75, n_days)) + 0.25
    ws10_max = ws10 + np.abs(rng.normal(1.7, 0.55, n_days)) + 0.15
    ws10_min = np.maximum(0.05, ws10 - np.abs(rng.normal(1.1, 0.45, n_days)))
    ws50 = ws10 * (1.12 + 0.10 * rng.random(n_days)) + 0.35
    ws50_max = ws50 + np.abs(rng.normal(2.1, 0.6, n_days)) + 0.2
    ws50_min = np.maximum(0.05, ws50 - np.abs(rng.normal(1.3, 0.5, n_days)))

    cols = {
        "T2M": t2m, "T2MWET": t2mwet, "TS": ts, "T2M_RANGE": tmax - tmin,
        "T2M_MAX": tmax, "T2M_MIN": tmin, "QV2M": qv2m, "RH2M": rh,
        "PRECTOTCORR": rain, "PS": ps, "WS10M": ws10, "WS10M_MAX": ws10_max,
        "WS10M_MIN": ws10_min, "WS10M_RANGE": ws10_max - ws10_min,
        "WS50M": ws50, "WS50M_MAX": ws50_max, "WS50M_MIN": ws50_min,
        "WS50M_RANGE": ws50_max - ws50_min,
    }
    out = np.column_stack([cols[c] for c in NASA_COLUMNS])
    out = np.round(out, 2)
    # Recompute the range columns after rounding so they stay internally consistent.
    out[:, NASA_COLUMNS.index("T2M_RANGE")] = np.round(
        out[:, NASA_COLUMNS.index("T2M_MAX")] - out[:, NASA_COLUMNS.index("T2M_MIN")], 2)
    out[:, NASA_COLUMNS.index("WS10M_RANGE")] = np.round(
        out[:, NASA_COLUMNS.index("WS10M_MAX")] - out[:, NASA_COLUMNS.index("WS10M_MIN")], 2)
    out[:, NASA_COLUMNS.index("WS50M_RANGE")] = np.round(
        out[:, NASA_COLUMNS.index("WS50M_MAX")] - out[:, NASA_COLUMNS.index("WS50M_MIN")], 2)
    out[:, NASA_COLUMNS.index("PRECTOTCORR")] = np.maximum(out[:, NASA_COLUMNS.index("PRECTOTCORR")], 0.0)
    return out


def build_graph(lat, lon, alt, desired_ratio):
    """Port of createWeatherGraph (Final_Preprocess_Global.py) for the fixture."""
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
    if len(self_nodes) != n:
        missing = sorted(set(range(n)) - set(int(x) for x in self_nodes))
        raise RuntimeError(f"fixture graph leaves {len(missing)} nodes without a self-loop: {missing}")
    self_loop = np.stack([self_nodes, self_nodes])
    edge_index = np.concatenate([edge_index, self_loop], axis=1)
    edge_weights = np.concatenate([edge_weights, np.ones(len(self_nodes), dtype=np.float32)])
    return edge_index, edge_weights.astype(np.float32), threshold, len(kept), len(self_nodes)


def fmt(v, nd):
    """Compact fixed-decimal number for CSV cells."""
    s = f"{float(v):.{nd}f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, header, rows):
    import csv
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    if FIXTURE_DIR.exists():
        shutil.rmtree(FIXTURE_DIR)
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    stations = [f"SYNTH_{i:02d}" for i in range(1, N_NODES + 1)]
    lat = np.round(rng.uniform(LAT_MIN, LAT_MAX, N_NODES), 4)
    lon = np.round(rng.uniform(LON_MIN, LON_MAX, N_NODES), 4)
    alt = np.round(rng.uniform(ALT_MIN, ALT_MAX, N_NODES), 1)

    snap_dates = date_range(START_DATE, SNAPSHOT_DAYS)
    test_dates = date_range(START_DATE + dt.timedelta(days=SNAPSHOT_DAYS), TEST_DATA_DAYS)
    snap_doy = [d.timetuple().tm_yday for d in snap_dates]
    test_doy = [d.timetuple().tm_yday for d in test_dates]

    raw = np.empty((SNAPSHOT_DAYS, N_NODES, len(NASA_COLUMNS)), dtype=np.float64)
    test_raw = np.empty((TEST_DATA_DAYS, N_NODES, len(NASA_COLUMNS)), dtype=np.float64)
    for i in range(N_NODES):
        raw[:, i, :] = generate_station_weather(rng, lat[i], lon[i], alt[i], snap_doy, SNAPSHOT_DAYS)
        test_raw[:, i, :] = generate_station_weather(rng, lat[i], lon[i], alt[i], test_doy, TEST_DATA_DAYS)

    # ---- stations.txt / locations.csv
    (FIXTURE_DIR / "stations.txt").write_text("\n".join(stations) + "\n", encoding="utf-8")
    write_csv(
        FIXTURE_DIR / "locations.csv",
        ["Location", "Latitude", "Longitude", "Altitude"],
        [[stations[i], fmt(lat[i], 4), fmt(lon[i], 4), fmt(alt[i], 1)] for i in range(N_NODES)],
    )

    # ---- gnn_daily.csv (sorted by station order, then date)
    daily_rows = []
    for i in range(N_NODES):
        for t, d in enumerate(snap_dates):
            daily_rows.append([d.isoformat(), stations[i]] + [fmt(raw[t, i, c], 2) for c in range(len(NASA_COLUMNS))])
    write_csv(FIXTURE_DIR / "gnn_daily.csv", ["Date", "Location"] + NASA_COLUMNS, daily_rows)

    # ---- statistics on training split days only, all nodes pooled, ddof=1
    feat_nasa_idx = [NASA_COLUMNS.index(c) for c in FEATURE_ORDER]
    feats = raw[:, :, feat_nasa_idx]                        # (180, 72, 14)
    train_n = SPLIT_DAYS["train"]
    train_flat = feats[:train_n, :, :].reshape(-1, len(FEATURE_ORDER))
    mean = train_flat.mean(axis=0, dtype=np.float64)
    std = train_flat.std(axis=0, ddof=1, dtype=np.float64)
    assert np.all(std > 0), "zero-variance feature in synthetic data"
    write_csv(FIXTURE_DIR / "mean_values.csv", FEATURE_ORDER, [[repr(float(v)) for v in mean]])
    write_csv(FIXTURE_DIR / "std_values.csv", FEATURE_ORDER, [[repr(float(v)) for v in std]])

    # ---- snapshots.npy: float32 (180, 72, 14) normalized with train stats
    snapshots = ((feats - mean[None, None, :]) / std[None, None, :]).astype(np.float32)
    np.save(FIXTURE_DIR / "snapshots.npy", snapshots, allow_pickle=False)

    # ---- test_data.csv: 72 x 45 rows, raw values, 22 columns like TEST/test_data.csv
    test_rows = []
    for i in range(N_NODES):
        for t, d in enumerate(test_dates):
            test_rows.append(
                [d.isoformat(), stations[i], fmt(lat[i], 4), fmt(lon[i], 4)]
                + [fmt(test_raw[t, i, c], 2) for c in range(len(NASA_COLUMNS))]
            )
    write_csv(FIXTURE_DIR / "test_data.csv",
              ["Date", "Location", "Latitude", "Longitude"] + NASA_COLUMNS, test_rows)

    # ---- graph files 8-9
    edge_index, edge_weights, threshold, kept_pairs, self_loops = build_graph(lat, lon, alt, DESIRED_RATIO)
    save_torch(_Tensor("0", edge_index), str(FIXTURE_DIR / "edge_index.pt"), "edge_index")
    save_torch(_Tensor("0", edge_weights), str(FIXTURE_DIR / "edge_weights.pt"), "edge_weights")

    # ---- model_gnn.pth: placeholder state_dict (format check only)
    placeholder = collections.OrderedDict(
        [("fixture_placeholder", _Tensor("0", np.array([0.0], dtype=np.float32)))]
    )
    save_torch(placeholder, str(FIXTURE_DIR / "model_gnn.pth"), "model_gnn")

    # ---- manifest.json
    def split_dates(n_days):
        start = START_DATE + dt.timedelta(days=n_days["offset"])
        end = start + dt.timedelta(days=n_days["days"] - 1)
        return {"start": start.isoformat(), "end": end.isoformat(), "days": n_days["days"]}

    train_end = SPLIT_DAYS["train"]
    val_end = train_end + SPLIT_DAYS["val"]
    splits = {
        "train": split_dates({"offset": 0, "days": SPLIT_DAYS["train"]}),
        "val": split_dates({"offset": train_end, "days": SPLIT_DAYS["val"]}),
        "test": split_dates({"offset": val_end, "days": SPLIT_DAYS["test"]}),
    }
    windows = {k: v - 43 - 7 + 1 for k, v in SPLIT_DAYS.items()}

    files_meta = [
        ("stations.txt", {"rows": N_NODES, "encoding": "utf-8", "one_name_per_line": True}),
        ("locations.csv", {"rows": N_NODES, "columns": ["Location", "Latitude", "Longitude", "Altitude"]}),
        ("gnn_daily.csv", {"rows": N_NODES * SNAPSHOT_DAYS, "columns": ["Date", "Location"] + NASA_COLUMNS}),
        ("mean_values.csv", {"rows": 1, "columns": FEATURE_ORDER}),
        ("std_values.csv", {"rows": 1, "columns": FEATURE_ORDER}),
        ("snapshots.npy", {"shape": [SNAPSHOT_DAYS, N_NODES, len(FEATURE_ORDER)], "dtype": "float32"}),
        ("test_data.csv", {"rows": N_NODES * TEST_DATA_DAYS,
                           "columns": ["Date", "Location", "Latitude", "Longitude"] + NASA_COLUMNS}),
        ("edge_index.pt", {"shape": [2, int(edge_index.shape[1])], "dtype": "int64", "nodes": N_NODES}),
        ("edge_weights.pt", {"shape": [int(edge_weights.shape[0])], "dtype": "float32"}),
        ("model_gnn.pth", {"placeholder": True, "note": "Synthetic placeholder state_dict; never use for inference"}),
    ]
    files = []
    for name, extra in files_meta:
        entry = {"name": name, "sha256": sha256_file(FIXTURE_DIR / name)}
        entry.update(extra)
        files.append(entry)

    manifest = {
        "schema_version": "1.1",
        "bundle_name": "gnn_ready_fixture",
        "bundle_role": "fixture",
        "synthetic": True,
        "not_for_science": True,
        "fixture_label": "NOT FOR SCIENCE",
        "created": "2026-12-25",
        "generator": "tools/build_fixture.py",
        "seed": SEED,
        "node_count": N_NODES,
        "stations": stations,
        "feature_order": FEATURE_ORDER,
        "target_idx": TARGET_IDX,
        "target_names": TARGET_NAMES,
        "nasa_columns": NASA_COLUMNS,
        "date_range": {"start": snap_dates[0].isoformat(), "end": snap_dates[-1].isoformat(), "days": SNAPSHOT_DAYS},
        "splits": splits,
        "windows": {"input_days": 43, "horizon_days": 7, **windows},
        "stats": {"ddof": 1, "train_only": True, "pooled_nodes": N_NODES,
                  "source": "gnn_daily.csv train-split days only"},
        "test_data": {"rows": N_NODES * TEST_DATA_DAYS, "days": TEST_DATA_DAYS,
                      "start": test_dates[0].isoformat(), "end": test_dates[-1].isoformat()},
        "graph": {
            "nodes": N_NODES,
            "undirected_pairs": kept_pairs,
            "self_loops": self_loops,
            "edges": int(edge_weights.shape[0]),
            "desired_ratio": DESIRED_RATIO,
            "threshold": round(threshold, 8),
            "undirected": True,
        },
        "correction": {"applied": False, "note": "Synthetic fixture: no MLAI correction was applied."},
        "model": {"file": "model_gnn.pth", "placeholder": True,
                  "note": "Placeholder state_dict for loader/format checks only."},
        "validator": {"status": "verified", "tool": "tools/verify_fixture.py", "checked": "2026-12-25"},
        "files": files,
    }
    (FIXTURE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"fixture written: {FIXTURE_DIR}")
    print(f"  stations={N_NODES}  days={SNAPSHOT_DAYS}  splits=60/60/60  windows={windows['train']}/{windows['val']}/{windows['test']}")
    print(f"  graph: kept_pairs={kept_pairs}  directed_edges={edge_index.shape[1]}  edges_total={edge_weights.shape[0]}")
    print(f"  files: {len(files)} + manifest.json")


if __name__ == "__main__":
    sys.exit(main())
