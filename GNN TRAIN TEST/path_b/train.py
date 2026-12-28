# -*- coding: utf-8 -*-
"""CLI training loop for Person B (GNN & Training) — B5.

Trains the N-agnostic STGCN on a gnn_ready bundle (fixture or real).
MSE loss on the 2 normalized targets (TARGET_IDX = [3, 4] = T2M_MAX, T2M_MIN).
Saves the best validation checkpoint.

Usage:
    # Fixture smoke test
    python -m path_b.train --bundle tests/fixtures/gnn_ready_fixture --out runs/fixture --epochs 2 --seed 42

    # Real bundle (corrected)
    python -m path_b.train --bundle <shared>/gnn_ready --out runs/corrected --epochs 50 --seed 42

    # Real bundle (raw control)
    python -m path_b.train --bundle <shared>/gnn_ready_raw_baseline --out runs/raw --epochs 50 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Contract constants (keep in sync with contract/GNN_READY_CONTRACT.md)
# ---------------------------------------------------------------------------
TARGET_IDX = [3, 4]
TARGET_NAMES = ["T2M_MAX", "T2M_MIN"]
INPUT_DAYS = 43
HORIZON_DAYS = 7
SEED_DEFAULT = 42


def set_seed(seed: int):
    """Set deterministic seed for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_one_epoch(model, loader, optimizer, criterion, device, edge_index, edge_weights):
    """Train for one epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)   # (B, 43, N, 14)
        y_batch = y_batch.to(device)   # (B, 7, N, 2)

        optimizer.zero_grad()
        pred = model(x_batch, edge_index, edge_weights)  # (B, 7, N, 2)
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def validate(model, loader, criterion, device, edge_index, edge_weights):
    """Validate. Returns average loss."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            pred = model(x_batch, edge_index, edge_weights)
            loss = criterion(pred, y_batch)
            total_loss += loss.item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train the N-agnostic STGCN on a gnn_ready bundle.")
    parser.add_argument("--bundle", required=True,
                        help="Path to bundle folder (fixture or real gnn_ready/)")
    parser.add_argument("--out", required=True,
                        help="Output folder for checkpoints and logs")
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT,
                        help="Random seed (default: 42)")
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of training epochs (default: 10)")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate (default: 1e-3)")
    parser.add_argument("--device", default="cpu",
                        help="Device: cpu or cuda (default: cpu)")
    args = parser.parse_args(argv)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    set_seed(args.seed)
    device = torch.device(args.device)

    bundle_dir = Path(args.bundle)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Import here so we can add path_b to sys.path from the CLI
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from path_b.bundle import load_bundle
    from path_b.model import build_model, TARGET_IDX as MODEL_TARGET_IDX
    from path_b.dataset import GNNDataset, build_datasets, INPUT_DAYS as DS_INPUT_DAYS, HORIZON_DAYS as DS_HORIZON_DAYS

    # Sanity-check contract constants match across modules
    assert MODEL_TARGET_IDX == TARGET_IDX, "model TARGET_IDX mismatch"
    assert DS_INPUT_DAYS == INPUT_DAYS, "dataset INPUT_DAYS mismatch"
    assert DS_HORIZON_DAYS == HORIZON_DAYS, "dataset HORIZON_DAYS mismatch"

    # ------------------------------------------------------------------
    # Load bundle
    # ------------------------------------------------------------------
    print(f"Loading bundle: {bundle_dir}")
    bundle = load_bundle(bundle_dir)
    print(f"  {bundle.n} stations, snapshots {bundle.snapshots.shape}")
    print(f"  target_idx: {TARGET_IDX} = {TARGET_NAMES}")

    # ------------------------------------------------------------------
    # Build datasets and dataloaders
    # ------------------------------------------------------------------
    datasets = build_datasets(bundle)
    train_loader = torch.utils.data.DataLoader(
        datasets["train"], batch_size=args.batch_size, shuffle=True,
        num_workers=0, drop_last=False)
    val_loader = torch.utils.data.DataLoader(
        datasets["val"], batch_size=args.batch_size, shuffle=False,
        num_workers=0, drop_last=False)

    print(f"  train windows: {len(datasets['train'])}, "
          f"val windows: {len(datasets['val'])}")

    # ------------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------------
    model, edge_index, edge_weights = build_model(
        bundle.n, bundle.edge_index, bundle.edge_weights, device=args.device)
    edge_index = edge_index.to(device)
    edge_weights = edge_weights.to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model parameters: {n_params:,}")
    print(f"  device: {device}, epochs: {args.epochs}, batch: {args.batch_size}, lr: {args.lr}")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    best_val_loss = float("inf")
    best_epoch = -1
    best_state = None
    history = {"train": [], "val": []}

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            edge_index, edge_weights)
        val_loss = validate(
            model, val_loader, criterion, device, edge_index, edge_weights)
        history["train"].append(train_loss)
        history["val"].append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

        dt = time.time() - t0
        print(f"  epoch {epoch:3d}/{args.epochs}  "
              f"train={train_loss:.6f}  val={val_loss:.6f}  "
              f"({dt:.1f}s)  {'*' if val_loss == best_val_loss else ''}")

    # ------------------------------------------------------------------
    # Save best checkpoint
    # ------------------------------------------------------------------
    ckpt_path = out_dir / "model_gnn_best.pt"
    torch.save(best_state, ckpt_path)

    # Save training history + metadata
    metadata = {
        "bundle": str(bundle_dir.resolve()),
        "bundle_schema": bundle.manifest.get("schema_version"),
        "target_idx": TARGET_IDX,
        "target_names": TARGET_NAMES,
        "n_nodes": bundle.n,
        "n_parameters": n_params,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "final_train_loss": history["train"][-1],
        "final_val_loss": history["val"][-1],
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "history": history,
    }
    meta_path = out_dir / "training_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nTraining complete.")
    print(f"  best epoch: {best_epoch}, best val loss: {best_val_loss:.6f}")
    print(f"  checkpoint: {ckpt_path}")
    print(f"  metadata: {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
