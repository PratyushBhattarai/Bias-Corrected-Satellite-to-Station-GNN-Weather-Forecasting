# -*- coding: utf-8 -*-
"""Test-window evaluation for Person B (GNN & Training) — B6.

Loads a trained STGCN checkpoint, runs inference on the test split of a
gnn_ready bundle, denormalizes predictions with the bundle's own stats
(no clipping — both targets are temperatures), and computes MAE / RMSE /
bias per target and overall, plus lead-day and elevation tables.

Usage:
    # Fixture smoke test
    python -m path_b.evaluate --bundle tests/fixtures/gnn_ready_fixture \
        --checkpoint runs/fixture/model_gnn_best.pt --out runs/fixture_eval

    # Real bundle (corrected)
    python -m path_b.evaluate --bundle <shared>/gnn_ready \
        --checkpoint runs/corrected/model_gnn_best.pt --out runs/eval_corrected

    # Real bundle (raw control)
    python -m path_b.evaluate --bundle <shared>/gnn_ready_raw_baseline \
        --checkpoint runs/raw/model_gnn_best.pt --out runs/eval_raw
"""

from __future__ import annotations

import json
import math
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


def denormalize(pred_normalized: np.ndarray, mean: np.ndarray, std: np.ndarray,
                target_idx: list[int]) -> np.ndarray:
    """Denormalize predictions/targets: ŷ = pred × std[t] + mean[t].

    Parameters
    ----------
    pred_normalized : np.ndarray
        Shape (..., N, len(target_idx)) — normalized values.
    mean, std : np.ndarray
        Shape (14,) — bundle train-only stats for all 14 features.
    target_idx : list[int]
        Indices into the 14 features (e.g. [3, 4]).

    Returns
    -------
    np.ndarray : Same shape as pred_normalized, denormalized.
    """
    t_idx = np.asarray(target_idx, dtype=np.int64)
    return pred_normalized * std[None, None, t_idx] + mean[None, None, t_idx]


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - true)))


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def bias(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(pred - true))


def elevation_bands(alt: np.ndarray, n_bands: int = 4):
    """Split nodes into elevation bands by quantiles.

    Returns list of (band_name, node_indices) tuples.
    """
    n = len(alt)
    quantiles = np.quantile(alt, np.linspace(0, 1, n_bands + 1))
    bands = []
    for b in range(n_bands):
        lo = quantiles[b]
        hi = quantiles[b + 1]
        if b == n_bands - 1:
            mask = (alt >= lo) & (alt <= hi)
        else:
            mask = (alt >= lo) & (alt < hi)
        indices = np.where(mask)[0]
        bands.append((f"{lo:.0f}–{hi:.0f} m", indices))
    return bands


def evaluate_bundle(bundle_dir: str | Path, checkpoint_path: str | Path,
                    out_dir: str | Path, device: str = "cpu",
                    save_plots: bool = False):
    """Evaluate a trained model on a bundle's test split.

    Parameters
    ----------
    bundle_dir : str | Path
        Path to bundle folder (fixture or real gnn_ready/).
    checkpoint_path : str | Path
        Path to model_gnn_best.pt state_dict from B5 train.py.
    out_dir : str | Path
        Output folder for metrics JSON and optional plots.
    device : str
        "cpu" or "cuda".
    save_plots : bool
        If True, attempt to save matplotlib plots (requires matplotlib).

    Returns
    -------
    dict : evaluation results.
    """
    bundle_dir = Path(bundle_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Import path_b modules
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from path_b.bundle import load_bundle
    from path_b.model import build_model
    from path_b.dataset import GNNDataset

    # ------------------------------------------------------------------
    # Load bundle and model
    # ------------------------------------------------------------------
    bundle = load_bundle(bundle_dir)
    n = bundle.n
    device_t = torch.device(device)

    model, edge_index, edge_weights = build_model(
        n, bundle.edge_index, bundle.edge_weights, device=device)
    state = torch.load(checkpoint_path, map_location=device_t, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    edge_index = edge_index.to(device_t)
    edge_weights = edge_weights.to(device_t)

    print(f"Bundle: {bundle_dir}")
    print(f"  stations: {n}, snapshots: {bundle.snapshots.shape}")
    print(f"  target_idx: {TARGET_IDX} = {TARGET_NAMES}")
    print(f"  checkpoint: {checkpoint_path}")
    print(f"  device: {device}")

    # ------------------------------------------------------------------
    # Test dataset
    # ------------------------------------------------------------------
    test_ds = GNNDataset(bundle, split="test")
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=32, shuffle=False, num_workers=0)

    print(f"  test windows: {len(test_ds)}")

    # ------------------------------------------------------------------
    # Run inference on all test windows
    # ------------------------------------------------------------------
    all_preds = []   # list of (7, N, 2) denormalized
    all_targets = [] # list of (7, N, 2) denormalized

    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device_t)   # (B, 43, N, 14)
            y_batch = y_batch.to(device_t)   # (B, 7, N, 2)

            pred = model(x_batch, edge_index, edge_weights)  # (B, 7, N, 2)

            # Move to numpy
            pred_np = pred.detach().cpu().numpy()    # (B, 7, N, 2)
            y_np = y_batch.detach().cpu().numpy()    # (B, 7, N, 2)

            # Denormalize both predictions and targets
            pred_den = denormalize(pred_np, bundle.mean, bundle.std, TARGET_IDX)
            y_den = denormalize(y_np, bundle.mean, bundle.std, TARGET_IDX)

            for b in range(pred_den.shape[0]):
                all_preds.append(pred_den[b])   # (7, N, 2)
                all_targets.append(y_den[b])    # (7, N, 2)

    # Stack: (n_windows, 7, N, 2)
    all_preds = np.stack(all_preds, axis=0)
    all_targets = np.stack(all_targets, axis=0)

    n_windows = all_preds.shape[0]
    print(f"  evaluated {n_windows} test windows")
    print(f"  pred shape: {all_preds.shape}, target shape: {all_targets.shape}")

    # ------------------------------------------------------------------
    # Overall metrics per target and overall
    # ------------------------------------------------------------------
    results = {}

    # Flatten all windows, days, nodes: (n_windows * 7 * N, 2)
    pred_flat = all_preds.reshape(-1, 2)
    target_flat = all_targets.reshape(-1, 2)

    per_target = {}
    for ti, t_name in enumerate(TARGET_NAMES):
        p = pred_flat[:, ti]
        t = target_flat[:, ti]
        per_target[t_name] = {
            "MAE": mae(p, t),
            "RMSE": rmse(p, t),
            "Bias": bias(p, t),
        }

    # Overall across both targets
    overall_pred = pred_flat.ravel()
    overall_target = target_flat.ravel()
    results["overall"] = {
        "MAE": mae(overall_pred, overall_target),
        "RMSE": rmse(overall_pred, overall_target),
        "Bias": bias(overall_pred, overall_target),
    }
    results["per_target"] = per_target

    print("\n=== Overall metrics (denormalized, all test windows) ===")
    for t_name, m in per_target.items():
        print(f"  {t_name}: MAE={m['MAE']:.4f}  RMSE={m['RMSE']:.4f}  Bias={m['Bias']:.4f}")
    print(f"  Overall: MAE={results['overall']['MAE']:.4f}  "
          f"RMSE={results['overall']['RMSE']:.4f}  Bias={results['overall']['Bias']:.4f}")

    # ------------------------------------------------------------------
    # Lead-day table (metrics for each of the 7 forecast days)
    # ------------------------------------------------------------------
    lead_day = []
    for lead in range(HORIZON_DAYS):
        p = all_preds[:, lead, :, :].reshape(-1, 2)
        t = all_targets[:, lead, :, :].reshape(-1, 2)
        entry = {"lead_day": lead + 1}
        for ti, t_name in enumerate(TARGET_NAMES):
            entry[t_name] = {
                "MAE": mae(p[:, ti], t[:, ti]),
                "RMSE": rmse(p[:, ti], t[:, ti]),
                "Bias": bias(p[:, ti], t[:, ti]),
            }
        entry["overall"] = {
            "MAE": mae(p.ravel(), t.ravel()),
            "RMSE": rmse(p.ravel(), t.ravel()),
            "Bias": bias(p.ravel(), t.ravel()),
        }
        lead_day.append(entry)

    results["lead_day"] = lead_day

    print("\n=== Lead-day metrics ===")
    for entry in lead_day:
        ld = entry["lead_day"]
        ov = entry["overall"]
        print(f"  Day {ld}: MAE={ov['MAE']:.4f}  RMSE={ov['RMSE']:.4f}  Bias={ov['Bias']:.4f}")

    # ------------------------------------------------------------------
    # Elevation table (metrics grouped by elevation bands)
    # ------------------------------------------------------------------
    alt = bundle.alt  # (N,)
    bands = elevation_bands(alt, n_bands=4)

    elevation = []
    for band_name, node_indices in bands:
        if len(node_indices) == 0:
            continue
        # Select predictions/targets for these nodes only
        p = all_preds[:, :, node_indices, :].reshape(-1, 2)  # (n_windows*7*len(nodes), 2)
        t = all_targets[:, :, node_indices, :].reshape(-1, 2)
        entry = {"band": band_name, "n_nodes": int(len(node_indices))}
        for ti, t_name in enumerate(TARGET_NAMES):
            entry[t_name] = {
                "MAE": mae(p[:, ti], t[:, ti]),
                "RMSE": rmse(p[:, ti], t[:, ti]),
                "Bias": bias(p[:, ti], t[:, ti]),
            }
        entry["overall"] = {
            "MAE": mae(p.ravel(), t.ravel()),
            "RMSE": rmse(p.ravel(), t.ravel()),
            "Bias": bias(p.ravel(), t.ravel()),
        }
        elevation.append(entry)

    results["elevation"] = elevation

    print("\n=== Elevation band metrics ===")
    for entry in elevation:
        print(f"  {entry['band']} ({entry['n_nodes']} nodes): "
              f"MAE={entry['overall']['MAE']:.4f}  "
              f"RMSE={entry['overall']['RMSE']:.4f}  "
              f"Bias={entry['overall']['Bias']:.4f}")

    # ------------------------------------------------------------------
    # Save metrics JSON
    # ------------------------------------------------------------------
    results["bundle"] = str(bundle_dir.resolve())
    results["checkpoint"] = str(Path(checkpoint_path).resolve())
    results["n_windows"] = n_windows
    results["target_idx"] = TARGET_IDX
    results["target_names"] = TARGET_NAMES

    metrics_path = out_dir / "evaluation_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nMetrics saved: {metrics_path}")

    # ------------------------------------------------------------------
    # Optional plots
    # ------------------------------------------------------------------
    if save_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            # Loss by lead day
            fig, ax = plt.subplots(figsize=(8, 5))
            leads = [e["lead_day"] for e in lead_day]
            mae_vals = [e["overall"]["MAE"] for e in lead_day]
            rmse_vals = [e["overall"]["RMSE"] for e in lead_day]
            ax.plot(leads, mae_vals, "o-", label="MAE")
            ax.plot(leads, rmse_vals, "s-", label="RMSE")
            ax.set_xlabel("Lead day")
            ax.set_ylabel("°C")
            ax.set_title("Error by lead day (all test windows)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_dir / "lead_day_metrics.png", dpi=150)
            plt.close(fig)

            # Per-target MAE by lead day
            fig, ax = plt.subplots(figsize=(8, 5))
            for ti, t_name in enumerate(TARGET_NAMES):
                vals = [e[t_name]["MAE"] for e in lead_day]
                ax.plot(leads, vals, "o-", label=t_name)
            ax.set_xlabel("Lead day")
            ax.set_ylabel("MAE (°C)")
            ax.set_title("MAE by lead day and target")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(out_dir / "per_target_lead_day.png", dpi=150)
            plt.close(fig)

            print(f"Plots saved to {out_dir}")
        except ImportError:
            print("matplotlib not available — skipping plots")

    return results


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(
        description="Evaluate trained STGCN on a gnn_ready bundle test split.")
    parser.add_argument("--bundle", required=True,
                        help="Path to bundle folder (fixture or real gnn_ready/)")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to model_gnn_best.pt from B5 train.py")
    parser.add_argument("--out", required=True,
                        help="Output folder for metrics JSON and plots")
    parser.add_argument("--device", default="cpu",
                        help="Device: cpu or cuda (default: cpu)")
    parser.add_argument("--plots", action="store_true",
                        help="Save matplotlib plots (requires matplotlib)")
    args = parser.parse_args(argv)

    evaluate_bundle(args.bundle, args.checkpoint, args.out,
                    device=args.device, save_plots=args.plots)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
