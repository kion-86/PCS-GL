# -*- coding: utf-8 -*-
"""
GAN_baselines_STEVCDP.py

Paper-supported GAN baseline classes adapted for ST-EVCDP synthetic demand
sequence generation.

Data convention
---------------
occ/demand : torch.Tensor [B, N, S]
    Demand ratio = occupancy / charger_count. For ST-EVCDP it should be in [0, 1].
prc/price  : torch.Tensor [B, N, S]
    Price sequence used as conditional input.
output     : torch.Tensor [B, N, S]
    Generated demand ratio.

Selected baselines
------------------
1. vanilla_gan_mlp: Goodfellow et al. GAN (2014).
2. wgan_gp_mlp: Gulrajani et al. WGAN-GP (2017).
3. cwgan_gp_mlp: CGAN + WGAN-GP; Chatterjee-style conditional WGAN-GP.
4. cwgan_gp_gru: RGAN/RCGAN-style recurrent conditional WGAN-GP.
5. timegan_lite: simplified TimeGAN-style components.

Important task-specific adaptation
----------------------------------
The generator can apply a final sigmoid output constraint. This is not part of
all original GAN papers; it is a task-specific physical feasibility adaptation
because ST-EVCDP demand is occupancy/count and should lie in [0, 1].

Use output_constraint="none" for raw unconstrained GAN outputs. Use
output_constraint="sigmoid" if you want physically valid demand ratios by
construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List

import torch
import torch.nn as nn


def weights_init_xavier(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Conv1d)):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def make_noise(batch_size: int, z_dim: int, device: torch.device) -> torch.Tensor:
    return torch.randn(batch_size, z_dim, device=device)


def apply_output_constraint(x: torch.Tensor, mode: str = "none") -> torch.Tensor:
    mode = (mode or "none").lower()
    if mode == "none":
        return x
    if mode == "sigmoid":
        return torch.sigmoid(x)
    if mode == "softclip":
        return 0.5 * (torch.tanh(x) + 1.0)
    raise ValueError(f"Unknown output_constraint: {mode}")


class MLPGenerator(nn.Module):
    def __init__(self, node: int, seq: int, z_dim: int = 32, hidden: int = 256,
                 condition: bool = True, output_constraint: str = "none"):
        super().__init__()
        self.node = node
        self.seq = seq
        self.z_dim = z_dim
        self.condition = condition
        self.output_constraint = output_constraint
        cond_dim = node * seq if condition else 0
        self.net = nn.Sequential(
            nn.Linear(z_dim + cond_dim, hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden, node * seq),
        )
        self.apply(weights_init_xavier)

    def forward(self, prc: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        b = prc.shape[0]
        if z is None:
            z = make_noise(b, self.z_dim, prc.device)
        xs = [z]
        if self.condition:
            xs.append(prc.reshape(b, -1))
        out = self.net(torch.cat(xs, dim=1)).reshape(b, self.node, self.seq)
        return apply_output_constraint(out, self.output_constraint)


class MLPDiscriminator(nn.Module):
    def __init__(self, node: int, seq: int, hidden: int = 256, condition: bool = True):
        super().__init__()
        self.condition = condition
        in_dim = node * seq * (2 if condition else 1)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden, 1),
        )
        self.apply(weights_init_xavier)

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        b = occ.shape[0]
        if self.condition:
            x = torch.cat([occ.reshape(b, -1), prc.reshape(b, -1)], dim=1)
        else:
            x = occ.reshape(b, -1)
        return self.net(x).reshape(-1)


class MLPCritic(MLPDiscriminator):
    pass


class PacMLPCritic(nn.Module):
    def __init__(self, node: int, seq: int, hidden: int = 256, condition: bool = True, pac: int = 2):
        super().__init__()
        self.pac = max(1, int(pac))
        self.condition = condition
        base_dim = node * seq * (2 if condition else 1)
        self.net = nn.Sequential(
            nn.Linear(base_dim * self.pac, hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden, 1),
        )
        self.apply(weights_init_xavier)

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        b = occ.shape[0]
        usable = (b // self.pac) * self.pac
        if usable == 0:
            raise ValueError(f"Batch size {b} is smaller than pac={self.pac}")
        occ = occ[:usable]
        prc = prc[:usable]
        if self.condition:
            x = torch.cat([occ.reshape(usable, -1), prc.reshape(usable, -1)], dim=1)
        else:
            x = occ.reshape(usable, -1)
        x = x.reshape(usable // self.pac, -1)
        return self.net(x).reshape(-1)


class GRUGenerator(nn.Module):
    def __init__(self, node: int, seq: int, z_dim: int = 32, hidden: int = 128,
                 condition: bool = True, output_constraint: str = "none"):
        super().__init__()
        self.node = node
        self.seq = seq
        self.z_dim = z_dim
        self.condition = condition
        self.output_constraint = output_constraint
        in_dim = z_dim + (node if condition else 0)
        self.rnn = nn.GRU(input_size=in_dim, hidden_size=hidden, num_layers=2, batch_first=True)
        self.out = nn.Linear(hidden, node)
        self.apply(weights_init_xavier)

    def forward(self, prc: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, n, s = prc.shape
        if z is None:
            z = make_noise(b, self.z_dim, prc.device)
        z_seq = z.unsqueeze(1).repeat(1, s, 1)
        if self.condition:
            p_seq = prc.transpose(1, 2).contiguous()
            x = torch.cat([p_seq, z_seq], dim=-1)
        else:
            x = z_seq
        h, _ = self.rnn(x)
        out = self.out(h).transpose(1, 2).contiguous()
        return apply_output_constraint(out, self.output_constraint)


class GRUCritic(nn.Module):
    def __init__(self, node: int, seq: int, hidden: int = 128, condition: bool = True):
        super().__init__()
        self.condition = condition
        in_dim = node * (2 if condition else 1)
        self.rnn = nn.GRU(input_size=in_dim, hidden_size=hidden, num_layers=2, batch_first=True)
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.LeakyReLU(0.2, inplace=True), nn.Linear(hidden, 1))
        self.apply(weights_init_xavier)

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        occ_seq = occ.transpose(1, 2).contiguous()
        if self.condition:
            prc_seq = prc.transpose(1, 2).contiguous()
            x = torch.cat([occ_seq, prc_seq], dim=-1)
        else:
            x = occ_seq
        h, _ = self.rnn(x)
        return self.out(h[:, -1]).reshape(-1)


class TimeGANEmbedder(nn.Module):
    def __init__(self, node: int, hidden: int = 128):
        super().__init__()
        self.rnn = nn.GRU(input_size=node * 2, hidden_size=hidden, batch_first=True)
        self.out = nn.Linear(hidden, hidden)
        self.apply(weights_init_xavier)

    def forward(self, occ: torch.Tensor, prc: torch.Tensor) -> torch.Tensor:
        x = torch.cat([occ, prc], dim=1).transpose(1, 2).contiguous()
        h, _ = self.rnn(x)
        return torch.tanh(self.out(h))


class TimeGANRecovery(nn.Module):
    def __init__(self, node: int, hidden: int = 128, output_constraint: str = "none"):
        super().__init__()
        self.output_constraint = output_constraint
        self.rnn = nn.GRU(input_size=hidden, hidden_size=hidden, batch_first=True)
        self.out = nn.Linear(hidden, node)
        self.apply(weights_init_xavier)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y, _ = self.rnn(h)
        out = self.out(y).transpose(1, 2).contiguous()
        return apply_output_constraint(out, self.output_constraint)


class TimeGANSupervisor(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.rnn = nn.GRU(input_size=hidden, hidden_size=hidden, batch_first=True)
        self.out = nn.Linear(hidden, hidden)
        self.apply(weights_init_xavier)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y, _ = self.rnn(h)
        return torch.tanh(self.out(y))


class TimeGANLatentGenerator(nn.Module):
    def __init__(self, node: int, seq: int, z_dim: int = 32, hidden: int = 128):
        super().__init__()
        self.node = node
        self.seq = seq
        self.z_dim = z_dim
        self.rnn = nn.GRU(input_size=node + z_dim, hidden_size=hidden, batch_first=True)
        self.out = nn.Linear(hidden, hidden)
        self.apply(weights_init_xavier)

    def forward(self, prc: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, n, s = prc.shape
        if z is None:
            z = make_noise(b, self.z_dim, prc.device)
        z_seq = z.unsqueeze(1).repeat(1, s, 1)
        prc_seq = prc.transpose(1, 2).contiguous()
        x = torch.cat([prc_seq, z_seq], dim=-1)
        h, _ = self.rnn(x)
        return torch.tanh(self.out(h))


class TimeGANDiscriminator(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.rnn = nn.GRU(input_size=hidden, hidden_size=hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)
        self.apply(weights_init_xavier)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y, _ = self.rnn(h)
        return self.out(y[:, -1]).reshape(-1)


@dataclass
class TimeGANLiteBundle:
    embedder: TimeGANEmbedder
    recovery: TimeGANRecovery
    supervisor: TimeGANSupervisor
    generator: TimeGANLatentGenerator
    discriminator: TimeGANDiscriminator

    def modules(self) -> List[nn.Module]:
        return [self.embedder, self.recovery, self.supervisor, self.generator, self.discriminator]


@dataclass
class GANPair:
    generator: nn.Module
    discriminator: nn.Module
    gan_type: str
    condition: bool = True
    pac: int = 1


def build_gan_pair(model_name: str, node: int, seq: int, z_dim: int = 32, hidden: int = 256,
                   pac: int = 2, output_constraint: str = "none") -> GANPair:
    model_name = model_name.lower()
    if model_name == "vanilla_gan_mlp":
        return GANPair(MLPGenerator(node, seq, z_dim, hidden, True, output_constraint),
                       MLPDiscriminator(node, seq, hidden, True), "vanilla", True, 1)
    if model_name == "wgan_gp_mlp":
        return GANPair(MLPGenerator(node, seq, z_dim, hidden, False, output_constraint),
                       MLPCritic(node, seq, hidden, False), "wgan_gp", False, 1)
    if model_name == "cwgan_gp_mlp":
        return GANPair(MLPGenerator(node, seq, z_dim, hidden, True, output_constraint),
                       MLPCritic(node, seq, hidden, True), "wgan_gp", True, 1)
    if model_name == "pac_cwgan_gp_mlp":
        return GANPair(MLPGenerator(node, seq, z_dim, hidden, True, output_constraint),
                       PacMLPCritic(node, seq, hidden, True, pac), "wgan_gp", True, pac)
    if model_name == "cwgan_gp_gru":
        return GANPair(GRUGenerator(node, seq, z_dim, max(64, hidden // 2), True, output_constraint),
                       GRUCritic(node, seq, max(64, hidden // 2), True), "wgan_gp", True, 1)
    if model_name == "rcgan_gru":
        return GANPair(GRUGenerator(node, seq, z_dim, max(64, hidden // 2), True, output_constraint),
                       GRUCritic(node, seq, max(64, hidden // 2), True), "vanilla", True, 1)
    raise ValueError(f"Unknown model_name: {model_name}")


def build_timegan_lite(node: int, seq: int, z_dim: int = 32, hidden: int = 128,
                       output_constraint: str = "none") -> TimeGANLiteBundle:
    return TimeGANLiteBundle(
        embedder=TimeGANEmbedder(node=node, hidden=hidden),
        recovery=TimeGANRecovery(node=node, hidden=hidden, output_constraint=output_constraint),
        supervisor=TimeGANSupervisor(hidden=hidden),
        generator=TimeGANLatentGenerator(node=node, seq=seq, z_dim=z_dim, hidden=hidden),
        discriminator=TimeGANDiscriminator(hidden=hidden),
    )


DEFAULT_PAPER_SUPPORTED_BASELINES = [
    "vanilla_gan_mlp",
    "wgan_gp_mlp",
    "cwgan_gp_mlp",
    "cwgan_gp_gru",
    "timegan_lite",
]

OPTIONAL_BASELINES = ["pac_cwgan_gp_mlp", "rcgan_gru"]
