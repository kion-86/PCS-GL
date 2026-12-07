# -*- coding: utf-8 -*-
"""
models/pcs_ga.py

PCS-GA v3 model components.

This version keeps the PCS-GA v2 temporal-fidelity upgrades and adds the
"strong contribution" spatial-dependency route:

1) price-conditioned generator / discriminator;
2) adaptive graph + physical/functional soft-prior graph mixer;
3) temporal transition loss, frequency loss, local volatility discriminator;
4) graph-temporal encoder trained as a lightweight graph autoencoder;
5) latent graph matching / contrastive alignment between real and synthetic segments.

The new graph latent module is designed to strengthen structure-consistent
synthetic generation beyond simple correlation-matrix matching.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------
# Graph utilities
# ---------------------------------------------------------------------
def row_normalize(a: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    a = torch.clamp(a, min=0.0)
    return a / (a.sum(dim=-1, keepdim=True) + eps)


def topk_row_mask(a: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0 or k >= a.size(-1):
        return torch.ones_like(a)
    _, indices = torch.topk(a, k=k, dim=-1)
    mask = torch.zeros_like(a)
    mask.scatter_(-1, indices, 1.0)
    return mask


class AdaptiveDependencyGraph(nn.Module):
    """Global learned adaptive dependency graph from node embeddings."""

    def __init__(self, num_nodes: int, embed_dim: int = 16, topk: int = 20, temperature: float = 1.0):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.topk = int(topk)
        self.temperature = float(temperature)
        self.emb_src = nn.Parameter(torch.randn(num_nodes, embed_dim) * 0.1)
        self.emb_dst = nn.Parameter(torch.randn(num_nodes, embed_dim) * 0.1)

    def forward(self) -> torch.Tensor:
        score = F.relu(self.emb_src @ self.emb_dst.t()) / max(self.temperature, 1e-6)
        a = torch.softmax(score, dim=-1)
        mask = topk_row_mask(a, self.topk)
        a = a * mask
        a = row_normalize(a)
        return a


class SoftPriorGraphMixer(nn.Module):
    """Fuse adaptive graph with physical/functional soft priors."""

    def __init__(
        self,
        a_phy: torch.Tensor,
        a_func: torch.Tensor,
        lambda_phy: float = 0.7,
        lambda_func: float = 0.3,
        topk: int = 20,
        learnable_lambdas: bool = False,
    ):
        super().__init__()
        self.register_buffer("a_phy", row_normalize(a_phy.float()))
        self.register_buffer("a_func", row_normalize(a_func.float()))
        self.topk = int(topk)
        if learnable_lambdas:
            self.lambda_phy = nn.Parameter(torch.tensor(float(lambda_phy)))
            self.lambda_func = nn.Parameter(torch.tensor(float(lambda_func)))
        else:
            self.register_buffer("lambda_phy", torch.tensor(float(lambda_phy)))
            self.register_buffer("lambda_func", torch.tensor(float(lambda_func)))

    def forward(self, a_adp: torch.Tensor) -> torch.Tensor:
        a = (
            a_adp
            + torch.clamp(self.lambda_phy, min=0.0) * self.a_phy
            + torch.clamp(self.lambda_func, min=0.0) * self.a_func
        )
        mask = topk_row_mask(a, self.topk)
        eye = torch.eye(a.size(0), device=a.device, dtype=a.dtype)
        mask = torch.maximum(mask, eye)
        a = row_normalize(a * mask)
        return a

    def candidate_mask(self) -> torch.Tensor:
        mask = ((self.a_phy > 0) | (self.a_func > 0)).float()
        eye = torch.eye(mask.size(0), device=mask.device, dtype=mask.dtype)
        return torch.maximum(mask, eye)


# ---------------------------------------------------------------------
# Core generator/discriminators
# ---------------------------------------------------------------------
class TemporalSmoothingRefiner(nn.Module):
    """Denoising/refinement head with residual smoothing fusion."""

    def __init__(self, hidden_dim: int, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(1, hidden_dim, kernel_size=kernel_size, padding=pad),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden_dim, 1, kernel_size=kernel_size, padding=pad),
        )
        # alpha near 0.7-0.8: retain raw values but allow smoothing.
        self.alpha_logit = nn.Parameter(torch.tensor(0.85))

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        # raw: [B, N, S]
        b, n, s = raw.shape
        x = raw.reshape(b * n, 1, s)
        smooth_res = self.conv(x).reshape(b, n, s)
        smooth = torch.sigmoid(smooth_res)
        alpha = torch.sigmoid(self.alpha_logit)
        return alpha * raw + (1.0 - alpha) * smooth


class PCSGAGenerator(nn.Module):
    """Price-conditioned, graph-aware generator with temporal refinement."""

    def __init__(self, num_nodes: int, segment_len: int, seq_len: int, noise_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.segment_len = int(segment_len)
        self.seq_len = int(seq_len)
        self.noise_dim = int(noise_dim)
        self.hidden_dim = int(hidden_dim)

        in_dim = noise_dim + 3  # price, hist_condition, time_position
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.graph_proj = nn.Linear(hidden_dim, hidden_dim)
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.refiner = TemporalSmoothingRefiner(hidden_dim=max(8, hidden_dim // 2), kernel_size=5)

    def _history_condition(self, hist_demand: torch.Tensor, segment_len: int) -> torch.Tensor:
        # hist_demand: [B, N, L]
        b, n, l = hist_demand.shape
        if segment_len <= l:
            return hist_demand[:, :, :segment_len]
        last = hist_demand[:, :, -1:].repeat(1, 1, segment_len - l)
        return torch.cat([hist_demand, last], dim=-1)

    def forward(self, z: torch.Tensor, price_seg: torch.Tensor, hist_demand: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        # z: [B, N, S, Z], price_seg: [B, N, S], hist: [B,N,L]
        b, n, s, _ = z.shape
        hist_cond = self._history_condition(hist_demand, s)
        pos = torch.linspace(0.0, 1.0, s, device=z.device, dtype=z.dtype).view(1, 1, s).repeat(b, n, 1)
        x = torch.cat([z, price_seg.unsqueeze(-1), hist_cond.unsqueeze(-1), pos.unsqueeze(-1)], dim=-1)
        h = self.input_proj(x)  # [B,N,S,H]

        # graph propagation at each time step
        h_g = torch.einsum("ij,bjsh->bish", graph, h)
        h = F.leaky_relu(self.graph_proj(h + h_g), negative_slope=0.2)

        # temporal conv per node
        h1 = h.reshape(b * n, s, self.hidden_dim).transpose(1, 2)  # [B*N,H,S]
        h1 = self.temporal_conv(h1).transpose(1, 2).reshape(b, n, s, self.hidden_dim)
        h = h + h1
        raw = torch.sigmoid(self.output_head(h).squeeze(-1))
        refined = self.refiner(raw)
        return torch.clamp(refined, 0.0, 1.0)


class PCSGADiscriminator(nn.Module):
    """Global price-conditioned graph discriminator."""

    def __init__(self, num_nodes: int, hidden_dim: int = 64):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.hidden_dim = int(hidden_dim)
        self.input_proj = nn.Linear(3, hidden_dim)  # demand, price, position
        self.graph_proj = nn.Linear(hidden_dim, hidden_dim)
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, demand_seg: torch.Tensor, price_seg: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        b, n, s = demand_seg.shape
        pos = torch.linspace(0.0, 1.0, s, device=demand_seg.device, dtype=demand_seg.dtype).view(1, 1, s).repeat(b, n, 1)
        x = torch.stack([demand_seg, price_seg, pos], dim=-1)
        h = self.input_proj(x)
        h_g = torch.einsum("ij,bjsh->bish", graph, h)
        h = F.leaky_relu(self.graph_proj(h + h_g), 0.2)
        h1 = h.reshape(b * n, s, self.hidden_dim).transpose(1, 2)
        h1 = self.temporal_conv(h1).transpose(1, 2).reshape(b, n, s, self.hidden_dim)
        h = h + h1
        pooled = h.mean(dim=(1, 2))
        return self.out(pooled).squeeze(-1)


class LocalVolatilityDiscriminator(nn.Module):
    """Local discriminator over first-order differences, targeting unrealistic short-term jumps."""

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.input_proj = nn.Linear(3, hidden_dim)  # delta_demand, delta_price, position
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self.hidden_dim = int(hidden_dim)

    def forward(self, demand_seg: torch.Tensor, price_seg: torch.Tensor) -> torch.Tensor:
        dd = demand_seg[:, :, 1:] - demand_seg[:, :, :-1]
        dp = price_seg[:, :, 1:] - price_seg[:, :, :-1]
        b, n, s1 = dd.shape
        pos = torch.linspace(0.0, 1.0, s1, device=dd.device, dtype=dd.dtype).view(1, 1, s1).repeat(b, n, 1)
        x = torch.stack([dd, dp, pos], dim=-1)
        h = self.input_proj(x)
        h = h.reshape(b * n, s1, self.hidden_dim).transpose(1, 2)
        h = self.temporal_conv(h).transpose(1, 2).reshape(b, n, s1, self.hidden_dim)
        pooled = h.mean(dim=(1, 2))
        return self.out(pooled).squeeze(-1)


# ---------------------------------------------------------------------
# Strong contribution module: latent graph dependency encoder
# ---------------------------------------------------------------------
class GraphDependencyEncoder(nn.Module):
    """
    Lightweight graph-temporal encoder for latent dependency alignment.

    The encoder learns node-level and graph-level latent representations from
    multivariate demand segments under a graph structure. It is trained on real
    segments by reconstructing their dependency/correlation pattern, and then
    used as a frozen feature extractor for generator-side latent matching.
    """

    def __init__(self, hidden_dim: int = 64, latent_dim: int = 32):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.input_proj = nn.Linear(3, hidden_dim)  # demand, price, position
        self.graph_proj = nn.Linear(hidden_dim, hidden_dim)
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.node_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.graph_proj_out = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, demand_seg: torch.Tensor, price_seg: torch.Tensor, graph: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # demand_seg, price_seg: [B,N,S]
        b, n, s = demand_seg.shape
        pos = torch.linspace(0.0, 1.0, s, device=demand_seg.device, dtype=demand_seg.dtype).view(1, 1, s).repeat(b, n, 1)
        x = torch.stack([demand_seg, price_seg, pos], dim=-1)  # [B,N,S,3]
        h = self.input_proj(x)
        h_g = torch.einsum("ij,bjsh->bish", graph, h)
        h = F.leaky_relu(self.graph_proj(h + h_g), negative_slope=0.2)

        h1 = h.reshape(b * n, s, self.hidden_dim).transpose(1, 2)
        h1 = self.temporal_conv(h1).transpose(1, 2).reshape(b, n, s, self.hidden_dim)
        h = h + h1

        node_feat = h.mean(dim=2)  # [B,N,H]
        node_z = self.node_proj(node_feat)  # [B,N,D]
        node_z = F.normalize(node_z, dim=-1)
        graph_z = self.graph_proj_out(node_z.mean(dim=1))
        graph_z = F.normalize(graph_z, dim=-1)
        return node_z, graph_z

    @staticmethod
    def reconstruct_dependency(node_z: torch.Tensor) -> torch.Tensor:
        # node_z: [B,N,D] -> predicted dependency matrix [N,N], averaged across batch.
        dep = torch.einsum("bnd,bmd->bnm", node_z, node_z)
        dep = dep.mean(dim=0)
        return torch.clamp(dep, -1.0, 1.0)


# ---------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------
def gradient_penalty(score_fn, real: torch.Tensor, fake: torch.Tensor, *extra, lambda_gp: float = 10.0) -> torch.Tensor:
    b = real.size(0)
    alpha_shape = [b] + [1] * (real.dim() - 1)
    alpha = torch.rand(*alpha_shape, device=real.device, dtype=real.dtype)
    inter = (alpha * real + (1.0 - alpha) * fake.detach()).requires_grad_(True)
    score = score_fn(inter, *extra)
    grad_outputs = torch.ones_like(score)
    gradients = torch.autograd.grad(
        outputs=score,
        inputs=inter,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.reshape(b, -1)
    return lambda_gp * ((gradients.norm(2, dim=1) - 1.0) ** 2).mean()


def corr_matrix_torch(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # x: [B,N,S] -> corr over B*S for each node
    b, n, s = x.shape
    y = x.permute(1, 0, 2).reshape(n, b * s)
    y = y - y.mean(dim=1, keepdim=True)
    y = y / (y.std(dim=1, keepdim=True) + eps)
    corr = (y @ y.t()) / max(y.size(1) - 1, 1)
    return torch.clamp(corr, -1.0, 1.0)


def dependency_pattern_loss(real: torch.Tensor, fake: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    cr = corr_matrix_torch(real)
    cf = corr_matrix_torch(fake)
    diff = cr - cf
    if mask is not None:
        diff = diff * mask
        return diff.pow(2).sum() / (mask.sum() + 1e-6)
    return diff.pow(2).mean()


def stat_fidelity_loss(real: torch.Tensor, fake: torch.Tensor, quantiles=(0.5, 0.9, 0.95, 0.99)) -> torch.Tensor:
    rv = real.reshape(-1)
    fv = fake.reshape(-1)
    loss = torch.abs(rv.mean() - fv.mean()) + torch.abs(rv.std() - fv.std())
    for q in quantiles:
        rq = torch.quantile(rv, q)
        fq = torch.quantile(fv, q)
        loss = loss + torch.abs(rq - fq)
    return loss


def volatility_fidelity_loss(real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    dr = torch.abs(real[:, :, 1:] - real[:, :, :-1]).reshape(-1)
    df = torch.abs(fake[:, :, 1:] - fake[:, :, :-1]).reshape(-1)
    return torch.abs(dr.mean() - df.mean()) + torch.abs(torch.quantile(dr, 0.95) - torch.quantile(df, 0.95))


def temporal_transition_loss(real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    """TimeGAN-style stepwise transition loss over first differences."""
    dr = real[:, :, 1:] - real[:, :, :-1]
    df = fake[:, :, 1:] - fake[:, :, :-1]
    return F.l1_loss(df, dr)


def frequency_loss(real: torch.Tensor, fake: torch.Tensor, high_frac: float = 0.5) -> torch.Tensor:
    """High-frequency magnitude alignment using rFFT along time."""
    r = torch.fft.rfft(real.float(), dim=-1)
    f = torch.fft.rfft(fake.float(), dim=-1)
    rm = torch.abs(r)
    fm = torch.abs(f)
    k = rm.size(-1)
    start = int(k * (1.0 - high_frac))
    start = max(1, min(start, k - 1))
    return F.l1_loss(fm[:, :, start:], rm[:, :, start:])


def soft_range_penalty(fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    rv = real.reshape(-1)
    q01 = torch.quantile(rv, 0.01)
    q99 = torch.quantile(rv, 0.99)
    return F.relu(q01 - fake).pow(2).mean() + F.relu(fake - q99).pow(2).mean()


def price_regime_fidelity_loss(real: torch.Tensor, fake: torch.Tensor, price: torch.Tensor) -> torch.Tensor:
    pv = price.reshape(-1)
    rv = real.reshape(-1)
    fv = fake.reshape(-1)
    q1 = torch.quantile(pv, 1.0 / 3.0)
    q2 = torch.quantile(pv, 2.0 / 3.0)
    masks = [pv <= q1, (pv > q1) & (pv <= q2), pv > q2]
    loss = real.new_tensor(0.0)
    cnt = 0
    for m in masks:
        if m.sum() < 10:
            continue
        r = rv[m]
        f = fv[m]
        loss = loss + torch.abs(r.mean() - f.mean()) + torch.abs(torch.quantile(r, 0.95) - torch.quantile(f, 0.95))
        cnt += 1
    return loss / max(cnt, 1)


def graph_smooth_refinement_loss(fake: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
    """Mild graph-temporal denoising regularizer."""
    gf = torch.einsum("ij,bjs->bis", graph, fake)
    return F.smooth_l1_loss(fake, gf)


def graph_autoencoder_loss(
    encoder: GraphDependencyEncoder,
    real: torch.Tensor,
    price: torch.Tensor,
    graph: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Train graph encoder by reconstructing real dependency/correlation pattern."""
    node_z, _ = encoder(real, price, graph)
    pred_dep = encoder.reconstruct_dependency(node_z)
    target_dep = corr_matrix_torch(real).detach()
    diff = pred_dep - target_dep
    if mask is not None:
        diff = diff * mask
        return diff.pow(2).sum() / (mask.sum() + 1e-6)
    return diff.pow(2).mean()


def latent_graph_matching_loss(
    real_node_z: torch.Tensor,
    real_graph_z: torch.Tensor,
    fake_node_z: torch.Tensor,
    fake_graph_z: torch.Tensor,
) -> torch.Tensor:
    """Align fake and real graph-structured latent representations."""
    return F.mse_loss(fake_graph_z, real_graph_z.detach()) + 0.5 * F.mse_loss(fake_node_z, real_node_z.detach())


def graph_contrastive_loss(real_graph_z: torch.Tensor, fake_graph_z: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """InfoNCE-style paired contrastive loss for graph-level embeddings.

    Positive pair: fake sample and its paired real segment from the same start/condition.
    Negatives: other real segments in the mini-batch.
    """
    real_z = F.normalize(real_graph_z.detach(), dim=-1)
    fake_z = F.normalize(fake_graph_z, dim=-1)
    logits = fake_z @ real_z.t() / max(float(temperature), 1e-6)
    labels = torch.arange(logits.size(0), device=logits.device)
    return F.cross_entropy(logits, labels)


@torch.no_grad()
def make_noise(batch_size: int, num_nodes: int, segment_len: int, noise_dim: int, device: torch.device) -> torch.Tensor:
    return torch.randn(batch_size, num_nodes, segment_len, noise_dim, device=device)
