# -*- coding: utf-8 -*-
"""Main_Test.py — Forecast entry point for Person B (GNN & Training) — B7.

Takes a trained STGCN checkpoint and produces a 7-day forecast for all N
nodes (or a single nearest station) using the last 43 days of test_data.csv.

Usage:
    # Fixture smoke test
    python Main_Test.py --bundle tests/fixtures/gnn_ready_fixture \
        --model runs/fixture/model_gnn_best.pt --out runs/fixture_forecast

    # Real bundle (corrected)
    python Main_Test.py --bundle <shared>/gnn_ready \
        --model runs/corrected/model_gnn_best.pt --out runs/forecast_corrected

    # Real bundle (raw control)
    python Main_Test.py --bundle <shared>/gnn_ready_raw_baseline \
        --model runs/raw/model_gnn_best.pt --out runs/forecast_raw

Outputs:
    test_predictions.csv — dates, station names, T2M_MAX, T2M_MIN for 7 days
    Shape: (7, N, 2) full, or (7, 2) for nearest station (--single-station)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Contract constants (keep in sync with contract/GNN_READY_CONTRACT.md)
# ---------------------------------------------------------------------------
TARGET_IDX = [3, 4]
TARGET_NAMES = ["T2M_MAX", "T2M_MIN"]
INPUT_DAYS = 43
HORIZON_DAYS = 7


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="7-day forecast entry point for the N-agnostic STGCN.")
    parser.add_argument("--bundle", required=True,
                        help="Path to bundle folder (fixture or real gnn_ready/)")
    parser.add_argument("--model", required=True,
                        help="Path to trained model_gnn_best.pt checkpoint")
    parser.add_argument("--out", required=True,
                        help="Output folder for test_predictions.csv")
    parser.add_argument("--single-station", action="store_true",
                        help="If set, output only the nearest station (7, 2) "
                             "instead of all nodes (7, N, 2)")
    parser.add_argument("--lat", type=float, default=28.6616,
                        help="Latitude for nearest-station lookup (default: 28.6616)")
    parser.add_argument("--lon", type=float, default=80.6392,
                        help="Longitude for nearest-station lookup (default: 80.6392)")
    args = parser.parse_args(argv)

    # ------------------------------------------------------------------
    # Add GNN TRAIN TEST/ to sys.path so path_b modules are importable
    # ------------------------------------------------------------------
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from path_b.bundle import load_bundle
    from path_b.model import build_model

    # ------------------------------------------------------------------
    # Load bundle
    # ------------------------------------------------------------------
    bundle_dir = Path(args.bundle)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading bundle: {bundle_dir}")
    bundle = load_bundle(bundle_dir)
    n = bundle.n
    print(f"  stations: {n}, snapshots: {bundle.snapshots.shape}")
    print(f"  target_idx: {TARGET_IDX} = {TARGET_NAMES}")

    # ------------------------------------------------------------------
    # Load trained model
    # ------------------------------------------------------------------
    model, edge_index, edge_weights = build_model(
        n, bundle.edge_index, bundle.edge_weights, device="cpu")
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    edge_index = edge_index
    edge_weights = edge_weights

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model parameters: {n_params:,}")
    print(f"  checkpoint: {args.model}")

    # ------------------------------------------------------------------
    # Prepare input: last 43 days of snapshots
    # ------------------------------------------------------------------
    snapshots = bundle.snapshots  # (days, N, 14) float32, already normalized
    total_days = snapshots.shape[0]

    if total_days < INPUT_DAYS:
        raise ValueError(
            f"Bundle has {total_days} days, need at least {INPUT_DAYS} "
            f"for input window")

    input_window = snapshots[-INPUT_DAYS:]  # (43, N, 14)
    x = torch.from_numpy(input_window).unsqueeze(0)  # (1, 43, N, 14)

    print(f"  input window: last {INPUT_DAYS} days "
          f"({total_days - INPUT_DAYS} -> {total_days - 1})")

    # ------------------------------------------------------------------
    # Run inference: 7-day forecast
    # ------------------------------------------------------------------
    with torch.no_grad():
        y_pred = model(x, edge_index, edge_weights)  # (1, 7, N, 2)

    y_pred = y_pred.squeeze(0).numpy()  # (7, N, 2)

    # ------------------------------------------------------------------
    # Denormalize: y_hat = pred * std[t] + mean[t]  (no clipping - temperatures)
    # ------------------------------------------------------------------
    y_pred_denorm = np.zeros_like(y_pred)
    for ti, t in enumerate(TARGET_IDX):
        y_pred_denorm[:, :, ti] = (
            y_pred[:, :, ti] * bundle.std[t] + bundle.mean[t]
        )

    print(f"  output shape: {y_pred_denorm.shape}  (7 days x {n} nodes x 2 targets)")
    print(f"  no clipping applied (both targets are temperatures)")

    # ------------------------------------------------------------------
    # Get forecast dates (days after the last snapshot day)
    # ------------------------------------------------------------------
    # Read dates from stations order — snapshots are daily from manifest start
    manifest = bundle.manifest
    start_date = datetime.fromisoformat(manifest["date_range"]["start"])
    last_snapshot_date = start_date + timedelta(days=total_days - 1)
    forecast_dates = [
        (last_snapshot_date + timedelta(days=d + 1)).strftime("%Y-%m-%d")
        for d in range(HORIZON_DAYS)
    ]

    print(f"  forecast dates: {forecast_dates[0]} -> {forecast_dates[-1]}")

    # ------------------------------------------------------------------
    # Save full output: (7, N, 2)
    # ------------------------------------------------------------------
    predictions_path = out_dir / "test_predictions.csv"
    with open(predictions_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        # Header: Date, Location, T2M_MAX, T2M_MIN (repeated for each day)
        # We write long format: Date, Location, Variable, Value
        writer.writerow(["Date", "Location", "Variable", "Value"])
        for d in range(HORIZON_DAYS):
            date_str = forecast_dates[d]
            for node_idx in range(n):
                station_name = bundle.stations[node_idx]
                writer.writerow([
                    date_str,
                    station_name,
                    "T2M_MAX",
                    f"{y_pred_denorm[d, node_idx, 0]:.4f}",
                ])
                writer.writerow([
                    date_str,
                    station_name,
                    "T2M_MIN",
                    f"{y_pred_denorm[d, node_idx, 1]:.4f}",
                ])

    print(f"  full predictions saved: {predictions_path}")
    print(f"    rows: {HORIZON_DAYS * n * 2} ({HORIZON_DAYS} days x {n} stations x 2 variables)")

    # ------------------------------------------------------------------
    # Single-station output: nearest station to --lat/--lon (7, 2)
    # ------------------------------------------------------------------
    if args.single_station:
        # Haversine distance to find nearest station
        lat_rad = np.radians(bundle.lat)
        lon_rad = np.radians(bundle.lon)
        lat1 = np.radians(args.lat)
        lon1 = np.radians(args.lon)

        dlat = lat_rad - lat1
        dlon = lon_rad - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat_rad) * np.sin(dlon / 2) ** 2
        c = 2 * np.arcsin(np.sqrt(a))
        distances = 6371.0088 * c  # km

        nearest_idx = int(np.argmin(distances))
        nearest_station = bundle.stations[nearest_idx]
        nearest_distance = float(distances[nearest_idx])

        print(f"\n  Nearest station: {nearest_station} "
              f"({nearest_distance:.1f} km from ({args.lat}, {args.lon}))")

        single_path = out_dir / "test_predictions_nearest_station.csv"
        with open(single_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Date", "Variable", "Value"])
            for d in range(HORIZON_DAYS):
                writer.writerow([
                    forecast_dates[d],
                    "T2M_MAX",
                    f"{y_pred_denorm[d, nearest_idx, 0]:.4f}",
                ])
                writer.writerow([
                    forecast_dates[d],
                    "T2M_MIN",
                    f"{y_pred_denorm[d, nearest_idx, 1]:.4f}",
                ])

        print(f"  single-station predictions saved: {single_path}")
        print(f"    shape: ({HORIZON_DAYS}, 2)")

    # ------------------------------------------------------------------
    # Save forecast metadata
    # ------------------------------------------------------------------
    metadata = {
        "bundle": str(bundle_dir.resolve()),
        "model": str(Path(args.model).resolve()),
        "model_sha256": sha256_file(Path(args.model)),
        "target_idx": TARGET_IDX,
        "target_names": TARGET_NAMES,
        "n_nodes": n,
        "input_days": INPUT_DAYS,
        "horizon_days": HORIZON_DAYS,
        "forecast_dates": forecast_dates,
        "last_snapshot_date": last_snapshot_date.strftime("%Y-%m-%d"),
        "output_shape": [HORIZON_DAYS, n, 2],
        "single_station": args.single_station,
        "nearest_station": (
            {"name": bundle.stations[nearest_idx], "distance_km": nearest_distance}
            if args.single_station else None
        ),
        "clipping": "none (both targets are temperatures)",
    }
    meta_path = out_dir / "forecast_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n  metadata saved: {meta_path}")
    print(f"\nForecast complete.")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
