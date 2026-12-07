# -*- coding: utf-8 -*-
"""Self-contained 24-step price-conditioned CWGAN-GP-MLP and TimeGAN-lite wrappers."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from GAN_baselines_STEVCDP import build_gan_pair, build_timegan_lite

LR = 5e-5


def step(optimizer: torch.optim.Optimizer, loss: torch.Tensor) -> float:
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite baseline loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gradients = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    if not gradients or any(not torch.isfinite(g).all() for g in gradients):
        raise FloatingPointError("Missing or nonfinite gradients")
    optimizer.step()
    return float(loss.detach())


def range_loss(fake: torch.Tensor) -> torch.Tensor:
    return F.relu(fake - 1.0).square().mean() + F.relu(-fake).square().mean()


class CWGAN:
    def __init__(self, nodes: int, length: int):
        pair = build_gan_pair("cwgan_gp_mlp", nodes, length, z_dim=32, hidden=128)
        self.modules = {"generator": pair.generator.cuda(), "critic": pair.discriminator.cuda()}
        self.optimizers = {
            key: torch.optim.Adam(module.parameters(), lr=LR, betas=(0.5, 0.9))
            for key, module in self.modules.items()
        }

    def train_batch(self, real: torch.Tensor, price: torch.Tensor, phase: str):
        G, D = self.modules.values()
        penalties = []
        for _ in range(3):
            detached = G(price).detach()
            blend = torch.rand(len(real), 1, 1, device=real.device)
            interpolated = (blend * real + (1.0 - blend) * detached).requires_grad_(True)
            score = D(interpolated, price)
            (grad,) = torch.autograd.grad(score.sum(), interpolated, create_graph=True)
            gp = (grad.flatten(1).norm(dim=1) - 1.0).square().mean()
            loss = D(detached, price).mean() - D(real, price).mean() + 10.0 * gp
            penalties.append(step(self.optimizers["critic"], loss))
        fake = G(price)
        g_loss = -D(fake, price).mean() + 0.5 * range_loss(fake)
        return {"critic_mean": sum(penalties) / len(penalties), "generator": step(self.optimizers["generator"], g_loss)}

    def draw(self, price: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return self.modules["generator"](price, noise)


class TimeGAN:
    def __init__(self, nodes: int, length: int):
        bundle = build_timegan_lite(nodes, length, z_dim=32, hidden=128)
        self.modules = {
            name: module.cuda()
            for name, module in zip(
                ("embedder", "recovery", "supervisor", "generator", "discriminator"),
                bundle.modules(),
            )
        }
        E, R, S, G, D = self.modules.values()
        self.optimizers = {
            "autoencoder": torch.optim.Adam([*E.parameters(), *R.parameters()], lr=LR),
            "supervisor": torch.optim.Adam(S.parameters(), lr=LR),
            "generator": torch.optim.Adam([*G.parameters(), *S.parameters()], lr=LR),
            "discriminator": torch.optim.Adam(D.parameters(), lr=LR),
        }

    def train_batch(self, real: torch.Tensor, price: torch.Tensor, phase: str):
        E, R, S, G, D = self.modules.values()
        if phase == "autoencoder":
            return {phase: step(self.optimizers[phase], F.mse_loss(R(E(real, price)), real))}
        observed = E(real, price).detach()
        if phase == "supervisor":
            loss = F.mse_loss(S(observed)[:, :-1], observed[:, 1:])
            return {phase: step(self.optimizers[phase], loss)}
        logits_real = D(observed)
        logits_fake = D(S(G(price)).detach())
        loss = F.softplus(-logits_real).mean() + F.softplus(logits_fake).mean()
        d_loss = step(self.optimizers["discriminator"], loss)
        latent = S(G(price))
        fake = R(latent)
        moment = (fake.mean() - real.mean()).abs() + (fake.std() - real.std()).abs()
        loss = F.softplus(-D(latent)).mean() + 10.0 * moment + 0.5 * range_loss(fake)
        return {"discriminator": d_loss, "generator": step(self.optimizers["generator"], loss)}

    def draw(self, price: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return self.modules["recovery"](self.modules["supervisor"](self.modules["generator"](price, noise)))


def standardizer(price: np.ndarray, eligible: np.ndarray, S: int):
    weights = np.zeros(len(price) - S + 1, dtype=np.float64)
    weights[eligible] = 1.0
    weights = np.convolve(weights, np.ones(S))
    values = price.astype(np.float64)
    total = weights.sum() * price.shape[1]
    mean = (values.sum(axis=1) @ weights) / total
    std = (np.square(values - mean).sum(axis=1) @ weights / total) ** 0.5 + 1e-6
    return float(mean), float(std)
