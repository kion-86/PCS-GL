# -*- coding: utf-8 -*-
"""
pcsga_forecast_baselines_optimized.py

Optimized forecasting baseline models for PCS-GA downstream utility experiments.

The uploaded baseline file contains many predictors under a common interface,
including VAR, LSTM, GCN, GCNLSTM, DCRNN, ASTGCN/ASTGNN, GraphWaveNet, MTGNN,
MegaCRN, and iTransformer-style models. This file keeps the same data interface
but makes the implementations more robust for one-click PCS-GA experiments.

Input:
    occ: [B, N, S]
    prc: [B, N, S]

Output:
    y_hat: [B, N]

Default baseline list:
    VAR, LassoVAR, LSTM, GCN, GCNLSTM, DCRNN,
    ASTGCN, ASTGNN, GraphWaveNet, MTGNN, MegaCRN, ITransformer

Models intentionally not included:
    - TPA: the uploaded implementation contains a shape/debug-print issue.
    - FGN: the uploaded implementation hard-codes cuda:0 and is unstable across devices.
    - MR variants: they depend on a MultiRelationFusion module that may not exist in
      the current PCS-GA project folder.
"""

from __future__ import annotations

import math
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int = 2023) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_adj_sym(adj_dense: torch.Tensor, add_self_loop: bool = True, eps: float = 1e-8) -> torch.Tensor:
    adj = adj_dense.float()
    if add_self_loop:
        adj = adj + torch.eye(adj.shape[0], device=adj.device, dtype=adj.dtype)
    deg = adj.sum(dim=1).clamp_min(eps)
    deg_inv_sqrt = torch.pow(deg, -0.5)
    return deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]


def normalize_adj_row(adj_dense: torch.Tensor, add_self_loop: bool = True, eps: float = 1e-8) -> torch.Tensor:
    adj = adj_dense.float()
    if add_self_loop:
        adj = adj + torch.eye(adj.shape[0], device=adj.device, dtype=adj.dtype)
    deg = adj.sum(dim=1, keepdim=True).clamp_min(eps)
    return adj / deg


class VAR(nn.Module):
    def __init__(self, num_nodes: int = 247, seq_len: int = 12, num_features: int = 2):
        super().__init__()
        self.linear = nn.Linear(num_nodes * seq_len * num_features, num_nodes)

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        x = torch.cat([occ, prc], dim=-1).reshape(occ.shape[0], -1)
        return self.linear(x)


class LassoVAR(nn.Module):
    def __init__(self, num_nodes: int = 247, seq_len: int = 12, num_features: int = 2, l1_weight: float = 1e-4):
        super().__init__()
        self.linear = nn.Linear(num_nodes * seq_len * num_features, num_nodes)
        self.l1_weight = l1_weight

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        x = torch.cat([occ, prc], dim=-1).reshape(occ.shape[0], -1)
        return self.linear(x)

    def regularization_loss(self) -> torch.Tensor:
        return self.l1_weight * torch.mean(torch.abs(self.linear.weight))


class LSTM(nn.Module):
    """Shared node-wise LSTM predictor."""

    def __init__(self, num_nodes: int = 247, seq_len: int = 12, hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(2, hidden_dim, num_layers=num_layers, batch_first=True)
        self.decoder = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        b, n, s = occ.shape
        x = torch.stack([occ, prc], dim=-1).reshape(b * n, s, 2)
        h, _ = self.lstm(x)
        return self.decoder(h[:, -1]).reshape(b, n)


class GCN(nn.Module):
    """Temporal MLP encoder followed by two fixed-graph convolution layers."""

    def __init__(self, adj_dense: torch.Tensor, seq_len: int = 12, hidden_dim: int = 64):
        super().__init__()
        self.register_buffer("A", normalize_adj_sym(adj_dense))
        self.temporal_encoder = nn.Sequential(
            nn.Linear(seq_len * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gcn1 = nn.Linear(hidden_dim, hidden_dim)
        self.gcn2 = nn.Linear(hidden_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, 1)

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        x = torch.cat([occ, prc], dim=-1)
        h = self.temporal_encoder(x)
        h = F.relu(torch.matmul(self.A, self.gcn1(h)))
        h = F.relu(torch.matmul(self.A, self.gcn2(h)))
        return self.decoder(h).squeeze(-1)


class GCNLSTM(nn.Module):
    """Node-wise temporal LSTM followed by fixed graph smoothing."""

    def __init__(self, adj_dense: torch.Tensor, seq_len: int = 12, hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.register_buffer("A", normalize_adj_sym(adj_dense))
        self.lstm = nn.LSTM(2, hidden_dim, num_layers=num_layers, batch_first=True)
        self.gcn1 = nn.Linear(hidden_dim, hidden_dim)
        self.gcn2 = nn.Linear(hidden_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, 1)

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        b, n, s = occ.shape
        x = torch.stack([occ, prc], dim=-1).reshape(b * n, s, 2)
        h, _ = self.lstm(x)
        h = h[:, -1].reshape(b, n, -1)
        h = F.relu(torch.matmul(self.A, self.gcn1(h)))
        h = F.relu(torch.matmul(self.A, self.gcn2(h)))
        return self.decoder(h).squeeze(-1)


class DCRNN(nn.Module):
    """Lightweight diffusion recurrent baseline."""

    def __init__(self, adj_dense: torch.Tensor, seq_len: int = 12, hidden_dim: int = 64):
        super().__init__()
        self.register_buffer("A_f", normalize_adj_row(adj_dense))
        self.register_buffer("A_b", normalize_adj_row(adj_dense.t()))
        self.input_proj = nn.Linear(6, hidden_dim)
        self.gru_cell = nn.GRUCell(hidden_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, 1)
        self.hidden_dim = hidden_dim

    def graph_features(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,N,2]
        xf = torch.matmul(self.A_f, x)
        xb = torch.matmul(self.A_b, x)
        return torch.cat([x, xf, xb], dim=-1)  # [B,N,6]

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        b, n, s = occ.shape
        h = torch.zeros(b * n, self.hidden_dim, device=occ.device, dtype=occ.dtype)
        for t in range(s):
            x_t = torch.stack([occ[:, :, t], prc[:, :, t]], dim=-1)
            g_t = self.input_proj(self.graph_features(x_t)).reshape(b * n, self.hidden_dim)
            h = self.gru_cell(g_t, h)
        return self.decoder(h).reshape(b, n)


class ASTGCN(nn.Module):
    """Compact ASTGCN-style temporal-conv + graph-conv baseline."""

    def __init__(self, adj_dense: torch.Tensor, seq_len: int = 12, hidden_dim: int = 64, blocks: int = 2):
        super().__init__()
        self.register_buffer("A", normalize_adj_row(adj_dense))
        self.input_proj = nn.Conv2d(2, hidden_dim, kernel_size=(1, 1))
        self.blocks = nn.ModuleList()
        for _ in range(blocks):
            self.blocks.append(nn.ModuleDict({
                "temp": nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(1, 3), padding=(0, 1)),
                "lin": nn.Linear(hidden_dim, hidden_dim),
                "bn": nn.BatchNorm2d(hidden_dim),
            }))
        self.out = nn.Conv2d(hidden_dim, 1, kernel_size=(1, 1))

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        x = torch.stack([occ, prc], dim=1)  # [B,2,N,S]
        h = F.relu(self.input_proj(x))
        for block in self.blocks:
            res = h
            h = F.relu(block["temp"](h))
            h2 = h.permute(0, 3, 2, 1)  # [B,S,N,C]
            h2 = torch.matmul(self.A, h2)
            h2 = block["lin"](h2)
            h = h2.permute(0, 3, 2, 1)
            h = block["bn"](F.relu(h + res))
        y = self.out(h).squeeze(1).mean(dim=-1)
        return y


class ASTGNN(nn.Module):
    """Transformer-over-time + graph smoothing baseline."""

    def __init__(
        self,
        adj_dense: torch.Tensor,
        seq_len: int = 12,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.register_buffer("A", normalize_adj_sym(adj_dense))
        self.input_proj = nn.Linear(2, hidden_dim)
        self.node_emb = nn.Parameter(torch.randn(adj_dense.shape[0], hidden_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.gcn = nn.Linear(hidden_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, 1)

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        b, n, s = occ.shape
        x = torch.stack([occ, prc], dim=-1).reshape(b * n, s, 2)
        h = self.input_proj(x)
        h = self.encoder(h)[:, -1].reshape(b, n, -1)
        h = h + self.node_emb.unsqueeze(0)
        h = F.relu(torch.matmul(self.A, self.gcn(h)))
        return self.decoder(h).squeeze(-1)


class SimpleGraphConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, num_supports: int):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(c_in, c_out, kernel_size=(1, 1)) for _ in range(num_supports)])

    def forward(self, x: torch.Tensor, supports: List[torch.Tensor]) -> torch.Tensor:
        out = 0
        for A, conv in zip(supports, self.convs):
            x_g = torch.einsum("nm,bcmt->bcnt", A, x)
            out = out + conv(x_g)
        return out


class GraphWaveNet(nn.Module):
    """Compact GraphWaveNet baseline with fixed bidirectional supports."""

    def __init__(
        self,
        adj_dense: torch.Tensor,
        seq_len: int = 12,
        residual_channels: int = 32,
        dilation_channels: int = 32,
        skip_channels: int = 64,
        end_channels: int = 128,
        blocks: int = 2,
        layers: int = 2,
        kernel_size: int = 2,
    ):
        super().__init__()
        self.register_buffer("A", normalize_adj_sym(adj_dense))
        self.blocks = blocks
        self.layers = layers
        self.start_conv = nn.Conv2d(2, residual_channels, kernel_size=(1, 1))

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.gconvs = nn.ModuleList()
        self.bn = nn.ModuleList()

        self.receptive_field = 1
        for _ in range(blocks):
            for i in range(layers):
                dilation = 2 ** i
                self.filter_convs.append(nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=(1, dilation)))
                self.gate_convs.append(nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=(1, dilation)))
                self.residual_convs.append(nn.Conv2d(dilation_channels, residual_channels, (1, 1)))
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, (1, 1)))
                self.gconvs.append(SimpleGraphConv(dilation_channels, residual_channels, num_supports=2))
                self.bn.append(nn.BatchNorm2d(residual_channels))
                self.receptive_field += (kernel_size - 1) * dilation

        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, (1, 1))
        self.end_conv_2 = nn.Conv2d(end_channels, 1, (1, 1))

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        b, n, s = occ.shape
        x = torch.stack([occ, prc], dim=1)
        if s < self.receptive_field:
            x = F.pad(x, (self.receptive_field - s, 0, 0, 0))
        x = self.start_conv(x)
        supports = [self.A, self.A.t()]
        skip = None
        idx = 0
        for _ in range(self.blocks):
            for _ in range(self.layers):
                residual = x
                filt = torch.tanh(self.filter_convs[idx](x))
                gate = torch.sigmoid(self.gate_convs[idx](x))
                h = filt * gate
                skip_h = self.skip_convs[idx](h)
                skip = skip_h if skip is None else skip[:, :, :, -skip_h.size(3):] + skip_h
                gc = self.gconvs[idx](h, supports)
                res = self.residual_convs[idx](h)
                residual = residual[:, :, :, -gc.size(3):]
                x = self.bn[idx](gc + res + residual)
                idx += 1
        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x).squeeze(1).mean(dim=-1)
        return x


class MTGNNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, num_supports: int, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.temporal = nn.Conv2d(channels, channels, (1, kernel_size), dilation=(1, dilation), padding=(0, pad))
        self.graph = SimpleGraphConv(channels, channels, num_supports=num_supports)
        self.res_conv = nn.Conv2d(channels, channels, (1, 1))
        self.skip_conv = nn.Conv2d(channels, channels, (1, 1))
        self.bn = nn.BatchNorm2d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, supports: List[torch.Tensor]):
        residual = x
        h = F.relu(self.temporal(x))
        if h.size(-1) != residual.size(-1):
            min_t = min(h.size(-1), residual.size(-1))
            h = h[..., -min_t:]
            residual = residual[..., -min_t:]
        h = F.relu(self.graph(h, supports))
        skip = self.skip_conv(h)
        out = self.bn(self.res_conv(h) + residual)
        return self.dropout(out), skip


class MTGNN(nn.Module):
    """Compact MTGNN baseline with fixed and adaptive adjacency."""

    def __init__(
        self,
        adj_dense: torch.Tensor,
        seq_len: int = 12,
        channels: int = 32,
        embed_dim: int = 10,
        blocks: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_nodes = adj_dense.shape[0]
        self.register_buffer("A_fixed", normalize_adj_sym(adj_dense))
        self.nodevec1 = nn.Parameter(torch.randn(self.num_nodes, embed_dim) * 0.1)
        self.nodevec2 = nn.Parameter(torch.randn(embed_dim, self.num_nodes) * 0.1)
        self.start_conv = nn.Conv2d(2, channels, (1, 1))
        self.blocks = nn.ModuleList([
            MTGNNBlock(channels, kernel_size, dilation=2 ** i, num_supports=2, dropout=dropout)
            for i in range(blocks)
        ])
        self.end_conv_1 = nn.Conv2d(channels, channels, (1, 1))
        self.end_conv_2 = nn.Conv2d(channels, 1, (1, 1))

    def get_adaptive_adj(self) -> torch.Tensor:
        A = F.relu(torch.mm(self.nodevec1, self.nodevec2))
        A = F.softmax(A, dim=1)
        A = A - torch.diag(torch.diag(A))
        return A

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        x = torch.stack([occ, prc], dim=1)
        x = self.start_conv(x)
        supports = [self.A_fixed, self.get_adaptive_adj().to(x.device)]
        skip_total = None
        for block in self.blocks:
            x, skip = block(x, supports)
            skip_total = skip if skip_total is None else skip_total[..., -skip.size(-1):] + skip
        x = F.relu(skip_total)
        x = F.relu(self.end_conv_1(x))
        return self.end_conv_2(x).squeeze(1).mean(dim=-1)


class MegaCRNCell(nn.Module):
    """Compact memory-enhanced graph GRU cell."""

    def __init__(self, input_dim: int, hidden_dim: int, mem_dim: int):
        super().__init__()
        self.in_proj = nn.Linear(input_dim + mem_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor, memory_context: torch.Tensor) -> torch.Tensor:
        # x: [B,N,input_dim], h: [B,N,H], memory_context: [N,mem_dim]
        b, n, _ = x.shape
        mem = memory_context.unsqueeze(0).expand(b, -1, -1)
        z = F.relu(self.in_proj(torch.cat([x, mem], dim=-1)))
        return self.gru(z.reshape(b * n, -1), h.reshape(b * n, -1)).reshape(b, n, -1)


class MegaCRN(nn.Module):
    """Compact MegaCRN-style memory recurrent predictor."""

    def __init__(self, num_nodes: int = 247, seq_len: int = 12, hidden_dim: int = 64, mem_num: int = 10, mem_dim: int = 32):
        super().__init__()
        self.num_nodes = num_nodes
        self.memory = nn.Parameter(torch.randn(mem_num, mem_dim) * 0.1)
        self.node_query = nn.Parameter(torch.randn(num_nodes, mem_dim) * 0.1)
        self.cell = MegaCRNCell(input_dim=2, hidden_dim=hidden_dim, mem_dim=mem_dim)
        self.decoder = nn.Linear(hidden_dim, 1)
        self.hidden_dim = hidden_dim

    def memory_context(self) -> torch.Tensor:
        att = torch.softmax(torch.matmul(self.node_query, self.memory.t()), dim=-1)
        return torch.matmul(att, self.memory)

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        b, n, s = occ.shape
        h = torch.zeros(b, n, self.hidden_dim, device=occ.device, dtype=occ.dtype)
        mem_ctx = self.memory_context()
        for t in range(s):
            x_t = torch.stack([occ[:, :, t], prc[:, :, t]], dim=-1)
            h = self.cell(x_t, h, mem_ctx)
        return self.decoder(h).squeeze(-1)


class ITransformer(nn.Module):
    """iTransformer-style inverted attention over variables/nodes."""

    def __init__(self, num_nodes: int = 247, seq_len: int = 12, hidden_dim: int = 64, num_layers: int = 2, num_heads: int = 4):
        super().__init__()
        self.num_nodes = num_nodes
        self.token_proj = nn.Linear(seq_len * 2, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.decoder = nn.Linear(hidden_dim, 1)

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        x = torch.cat([occ, prc], dim=-1)  # [B,N,2S]
        h = self.token_proj(x)             # [B,N,D]
        h = self.encoder(h)                # attention over nodes
        return self.decoder(h).squeeze(-1)


DEFAULT_BASELINE_MODELS = [
    "VAR",
    "LassoVAR",
    "LSTM",
    "GCN",
    "GCNLSTM",
    "DCRNN",
    "ASTGCN",
    "ASTGNN",
    "GraphWaveNet",
    "MTGNN",
    "MegaCRN",
    "ITransformer",
]


def build_baseline(
    model_name: str,
    num_nodes: int,
    seq_len: int,
    adj_dense: torch.Tensor,
    hidden_dim: int = 64,
) -> nn.Module:
    name = model_name.lower()

    if name == "var":
        return VAR(num_nodes=num_nodes, seq_len=seq_len)
    if name == "lassovar":
        return LassoVAR(num_nodes=num_nodes, seq_len=seq_len)
    if name == "lstm":
        return LSTM(num_nodes=num_nodes, seq_len=seq_len, hidden_dim=hidden_dim)
    if name == "gcn":
        return GCN(adj_dense=adj_dense, seq_len=seq_len, hidden_dim=hidden_dim)
    if name in {"gcnlstm", "gcn_lstm", "lstm-gcn"}:
        return GCNLSTM(adj_dense=adj_dense, seq_len=seq_len, hidden_dim=hidden_dim)
    if name == "dcrnn":
        return DCRNN(adj_dense=adj_dense, seq_len=seq_len, hidden_dim=hidden_dim)
    if name == "astgcn":
        return ASTGCN(adj_dense=adj_dense, seq_len=seq_len, hidden_dim=hidden_dim)
    if name == "astgnn":
        return ASTGNN(adj_dense=adj_dense, seq_len=seq_len, hidden_dim=hidden_dim)
    if name == "graphwavenet":
        return GraphWaveNet(adj_dense=adj_dense, seq_len=seq_len)
    if name == "mtgnn":
        return MTGNN(adj_dense=adj_dense, seq_len=seq_len)
    if name == "megacrn":
        return MegaCRN(num_nodes=num_nodes, seq_len=seq_len, hidden_dim=hidden_dim)
    if name in {"itransformer", "itransformer_lite"}:
        return ITransformer(num_nodes=num_nodes, seq_len=seq_len, hidden_dim=hidden_dim)

    raise ValueError(f"Unknown baseline model: {model_name}")
