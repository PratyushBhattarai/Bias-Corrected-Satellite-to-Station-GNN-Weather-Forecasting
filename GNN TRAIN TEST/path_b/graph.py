# -*- coding: utf-8 -*-
"""Deterministic graph builder for Person B (GNN & Training).

Port of Final_Preprocess_Global.createWeatherGraph for 72 nodes.

Reads locations.csv from a bundle folder and writes edge_index.pt /
edge_weights.pt — the graph structure the STGCN uses to pass messages
between connected stations.

Connection rule (two stations connect if either is true):
    - altitude similarity: exp(−|alt_i − alt_j| / max_alt_diff) is high
    - within 5 km of each other (haversine distance)

Only the top desired_ratio (0.33) of edges by weight are kept, plus one
self-loop per node. All edges are undirected (both directions stored).

Output:
    edge_index.pt  int64  (2, E)
    edge_weights.pt  float32  (E,)

Usage:
    python -m path_b.graph --bundle tests/fixtures/gnn_ready_fixture
"""

from __future__ import annotations

import argparse
import csv
import math
import hashlib
import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Contract constants (keep in sync with contract/GNN_READY_CONTRACT.md)
# ---------------------------------------------------------------------------
DESIRED_RATIO = 0.33
N_NODES = 72
SEED = 42


class GraphError(Exception):
    """A graph-building error."""


def check(cond, msg):
    if not cond:
        raise GraphError(msg)


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points in kilometres."""
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def build_graph(lat, lon, alt, desired_ratio):
    """Deterministic graph: altitude similarity + 5 km boost.

    Returns edge_index (int64 (2, E)) and edge_weights (float32 (E,)).
    """
    n = len(alt)
    max_alt_diff = float(np.max(alt) - np.min(alt))
    pairs, weights = [], []
    for i in range(n):
        for j in range(i + 1, n):
            sim = math.exp(-abs(float(alt[i]) - float(alt[j])) / max_alt_diff)
            if haversine_km(float(lat[i]), float(lon[i]),
                            float(lat[j]), float(lon[j])) <= 5.0:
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
    edge_index = np.concatenate([np.stack([src, dst]),
                                 np.stack([dst, src])], axis=1)
    edge_weights = np.concatenate([kept_w, kept_w])

    self_nodes = np.unique(edge_index[0])
    self_loop = np.stack([self_nodes, self_nodes])
    edge_index = np.concatenate([edge_index, self_loop], axis=1)
    edge_weights = np.concatenate([edge_weights,
                                   np.ones(len(self_nodes), dtype=np.float32)])

    return edge_index, edge_weights.astype(np.float32), threshold


def _read_locations(bundle_dir):
    """Read locations.csv; return (stations, lat, lon, alt)."""
    p = Path(bundle_dir) / "locations.csv"
    check(p.is_file(), f"locations.csv missing: {p}")
    with open(p, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    check(len(rows) >= 2, "locations.csv: header + at least one row")
    header = rows[0]
    check(header == ["Location", "Latitude", "Longitude", "Altitude"],
          f"locations.csv header mismatch: {header}")
    data = rows[1:]
    check(len(data) == N_NODES,
          f"locations.csv must have {N_NODES} rows (got {len(data)})")
    stations = [r[0] for r in data]
    lat = np.array([float(r[1]) for r in data])
    lon = np.array([float(r[2]) for r in data])
    alt = np.array([float(r[3]) for r in data])
    return stations, lat, lon, alt


def _save_torch_zip(path, arrays):
    """Save numpy arrays as a PyTorch checkpoint (.pt/.pth).

    Uses torch.save when torch is available (produces standard format
    loadable by torch.load). Falls back to a minimal zip checkpoint that
    bundle.py's load_torch_zip can read without torch.
    """
    path = Path(path)
    try:
        import torch  # noqa: F401
        # Single tensor per file: arrays has one element per call
        arr = arrays[0]
        tensor = torch.from_numpy(np.ascontiguousarray(arr))
        torch.save(tensor, str(path))
        return
    except Exception:
        pass

    # Fallback: minimal zip checkpoint (no torch needed)
    import io
    import pickle
    import zipfile

    prefix = path.stem + "/"
    buffer = io.BytesIO()
    pickle.dump(arrays, buffer, protocol=2)
    pkl_bytes = buffer.getvalue()

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(prefix + "byteorder", b"little")
        z.writestr(prefix + "data.pkl", pkl_bytes)
        for i, arr in enumerate(arrays):
            raw = np.ascontiguousarray(arr).tobytes()
            z.writestr(prefix + f"data/{i}", raw)


def build_and_save(bundle_dir, out_dir=None, desired_ratio=DESIRED_RATIO,
                   write_hashes=False):
    """Build the graph from locations.csv and save edge files.

    Parameters
    ----------
    bundle_dir : str or Path
        Folder containing locations.csv.
    out_dir : str or Path, optional
        Folder to write edge_index.pt / edge_weights.pt. Defaults to
        bundle_dir itself.
    desired_ratio : float
        Fraction of edges to keep (default 0.33).
    write_hashes : bool
        If True, also print SHA-256 of the written files (for verifying
        against manifest.json).

    Returns
    -------
    dict with edge counts and threshold.
    """
    b = Path(bundle_dir)
    stations, lat, lon, alt = _read_locations(b)

    edge_index, edge_weights, threshold = build_graph(lat, lon, alt,
                                                      desired_ratio)

    check(edge_index.shape[0] == 2, "edge_index must be (2, E)")
    check(edge_index.shape[1] == edge_weights.shape[0],
          "edge_index and edge_weights length mismatch")
    check(int(edge_index.min()) >= 0 and int(edge_index.max()) < N_NODES,
          "node indices must be in 0..71")

    out = Path(out_dir) if out_dir else b
    out.mkdir(parents=True, exist_ok=True)

    ei_path = out / "edge_index.pt"
    ew_path = out / "edge_weights.pt"

    _save_torch_zip(ei_path, [edge_index])
    _save_torch_zip(ew_path, [edge_weights])

    result = {
        "nodes": N_NODES,
        "edges": int(edge_index.shape[1]),
        "undirected_pairs": int((edge_index.shape[1] - N_NODES) // 2),
        "self_loops": N_NODES,
        "threshold": float(threshold),
        "edge_index_path": str(ei_path),
        "edge_weights_path": str(ew_path),
    }

    if write_hashes:
        for name, pth in (("edge_index.pt", ei_path),
                          ("edge_weights.pt", ew_path)):
            h = hashlib.sha256(pth.read_bytes()).hexdigest()
            result[f"{name}_sha256"] = h

    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build the deterministic 72-node weather graph.")
    parser.add_argument("--bundle", required=True,
                        help="bundle folder containing locations.csv")
    parser.add_argument("--out", default=None,
                        help="output folder (defaults to bundle folder)")
    parser.add_argument("--desired-ratio", type=float, default=DESIRED_RATIO,
                        help="fraction of edges to keep (default 0.33)")
    parser.add_argument("--hashes", action="store_true",
                        help="print SHA-256 of written files")
    args = parser.parse_args(argv)

    result = build_and_save(args.bundle, args.out,
                            desired_ratio=args.desired_ratio,
                            write_hashes=args.hashes)

    print(f"Graph built: {result['nodes']} nodes, "
          f"{result['edges']} edges "
          f"({result['undirected_pairs']} undirected pairs + "
          f"{result['self_loops']} self-loops), "
          f"threshold={result['threshold']:.8f}")
    print(f"  {result['edge_index_path']}")
    print(f"  {result['edge_weights_path']}")
    if args.hashes:
        for name in ("edge_index.pt", "edge_weights.pt"):
            h = hashlib.sha256(Path(result[f"{name[:-3]}_path"]).read_bytes()).hexdigest()
            print(f"  {name} sha256: {h}")


if __name__ == "__main__":
    main()
