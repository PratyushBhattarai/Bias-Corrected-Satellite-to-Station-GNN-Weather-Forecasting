# -*- coding: utf-8 -*-
"""N-agnostic STGCN for 72-node weather forecasting (contract v1.2).

Architecture:
    STConv(N, 14, 64, 128, kt=9) ->
    STConv(N, 128, 256, 64, kt=7) ->
    STConv(N, 64, 32, 16, kt=5) ->
    Linear(16, 2)

Input:  (B, 43, N, 14)
Output: (B, 7, N, 2)  -> targets are TARGET_IDX = [3, 4] = T2M_MAX, T2M_MIN

N is derived from the bundle's stations.txt, never hardcoded to 320.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Contract constants (keep in sync with contract/GNN_READY_CONTRACT.md)
# ---------------------------------------------------------------------------
FEATURE_ORDER = [
    "T2M", "T2MWET", "TS", "T2M_MAX", "T2M_MIN", "RH2M", "PRECTOTCORR",
    "PS", "WS10M", "WS10M_MAX", "WS10M_MIN", "WS50M", "WS50M_MAX", "WS50M_MIN",
]
TARGET_IDX = [3, 4]
TARGET_NAMES = ["T2M_MAX", "T2M_MIN"]

INPUT_DAYS = 43
HORIZON_DAYS = 7
N_FEATURES = 14
N_TARGETS = 2


class GraphConv(nn.Module):
    """Simple graph convolution: aggregate neighbour features via edge_index.

    For each directed edge (u, v) with weight w, node v receives w * x[u].
    Result is normalised by in-degree.
    """

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.W = nn.Linear(in_ch, out_ch, bias=False)
        nn.init.xavier_uniform_(self.W.weight)

    def forward(self, x, edge_index, edge_weights):
        # x: (B, T, N, in_ch)
        out = self.W(x)  # (B, T, N, out_ch)
        B, T, N, C = out.shape

        src = edge_index[0]  # (E,)
        dst = edge_index[1]  # (E,)
        w = edge_weights.view(1, 1, -1, 1)  # (1, 1, E, 1)

        # Gather source features and weight by edge: (B, T, E, out_ch)
        msg = out[:, :, src, :] * w

        # Flatten (B, T) for scatter_add_, then scatter to destination nodes
        msg_flat = msg.reshape(B * T, -1, C)  # (B*T, E, C)
        agg_flat = torch.zeros(B * T, N, C, dtype=out.dtype, device=out.device)
        dst_idx = dst.view(1, -1, 1).expand(B * T, -1, C)  # (B*T, E, C)
        agg_flat.scatter_add_(1, dst_idx, msg_flat)

        # Normalise by in-degree
        deg_flat = torch.zeros(B * T, N, 1, dtype=out.dtype, device=out.device)
        w_flat = w.view(1, -1, 1).expand(B * T, -1, 1)  # (B*T, E, 1)
        deg_flat.scatter_add_(1,
                              dst.view(1, -1, 1).expand(B * T, -1, 1),
                              w_flat)
        deg_flat = deg_flat.clamp(min=1e-8)
        agg_flat = agg_flat / deg_flat

        agg = agg_flat.reshape(B, T, N, C)
        return agg


class TemporalConv(nn.Module):
    """1D convolution along the time axis, applied independently per node."""

    def __init__(self, in_ch, out_ch, kernel_size, stride=1):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(
            in_ch, out_ch,
            kernel_size=(kernel_size, 1),
            stride=(stride, 1),
            padding=(pad, 0),
        )
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.constant_(self.conv.bias, 0.0)

    def forward(self, x):
        # x: (B, T, N, C) -> conv2d expects (B, C, T, N)
        x = x.permute(0, 3, 1, 2)  # (B, C, T, N)
        x = self.conv(x)           # (B, Cout, T', N)
        x = x.permute(0, 2, 3, 1)  # (B, T', N, Cout)
        return x


class STConv(nn.Module):
    """Spatio-temporal convolution block: TempConv -> GraphConv -> TempConv."""

    def __init__(self, N, in_ch, hidden_ch, out_ch, kt):
        super().__init__()
        self.tc1 = TemporalConv(in_ch, hidden_ch, kt)
        self.gc = GraphConv(hidden_ch, hidden_ch)
        self.tc2 = TemporalConv(hidden_ch, out_ch, kt)
        self.ln = nn.LayerNorm([N, out_ch])
        self.relu = nn.ReLU()

        # Residual projection when channel count changes
        self.residual = None
        if in_ch != out_ch:
            self.residual = TemporalConv(in_ch, out_ch, kernel_size=1)

    def forward(self, x, edge_index, edge_weights):
        residual = x
        out = self.tc1(x)
        out = self.relu(out)
        out = self.gc(out, edge_index, edge_weights)
        out = self.relu(out)
        out = self.tc2(out)
        if self.residual is not None:
            residual = self.residual(residual)
        out = out + residual
        out = self.ln(out)
        out = self.relu(out)
        return out


class STGCN(nn.Module):
    """N-agnostic STGCN for weather forecasting.

    Parameters match the contract architecture. N is derived from the bundle,
    never hardcoded to 320.
    """

    def __init__(self, N):
        super().__init__()
        self.N = N
        self.st1 = STConv(N, 14, 64, 128, kt=9)
        self.st2 = STConv(N, 128, 256, 64, kt=7)
        self.st3 = STConv(N, 64, 32, 16, kt=5)
        self.head = nn.Linear(16, 2)

    def forward(self, x, edge_index, edge_weights):
        # x: (B, 43, N, 14)
        out = self.st1(x, edge_index, edge_weights)   # (B, 43, N, 128)
        out = self.st2(out, edge_index, edge_weights) # (B, 43, N, 64)
        out = self.st3(out, edge_index, edge_weights) # (B, 43, N, 16)

        # Take the last HORIZON_DAYS time steps: (B, 7, N, 16)
        out = out[:, -HORIZON_DAYS:, :, :]

        # Per-node linear head on the feature dim: (B, 7, N, 16) -> (B, 7, N, 2)
        out = self.head(out)
        return out


def build_model(N, edge_index, edge_weights, device="cpu"):
    """Build an STGCN for N nodes and move edge tensors to `device`."""
    model = STGCN(N).to(device)
    edge_index = torch.as_tensor(edge_index, dtype=torch.int64, device=device)
    edge_weights = torch.as_tensor(edge_weights, dtype=torch.float32, device=device)
    return model, edge_index, edge_weights
