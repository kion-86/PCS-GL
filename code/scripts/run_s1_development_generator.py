# -*- coding: utf-8 -*-
"""Conditioning window builder and DiffusionDevelopment training/sampling wrapper."""

from __future__ import annotations

import numpy as np
import torch

from scripts.run_s1_diffusion_probe import objective, sample


def conditions(demand: np.ndarray, price: np.ndarray, starts: np.ndarray, L: int, S: int):
    idx = starts[:, None] + np.arange(S)
    history = starts[:, None] - L + np.arange(L)
    if history.min() < 0 or idx.max() >= len(demand):
        raise AssertionError("Condition history or target window exceeds split boundary")
    return tuple(
        torch.from_numpy(np.ascontiguousarray(x.transpose(0, 2, 1))).cuda()
        for x in (demand[idx], demand[history], price[idx])
    )


def diffusion_args(history: torch.Tensor, price: torch.Tensor):
    history = history.transpose(1, 2).mul(2.0).sub(1.0)
    price = price.transpose(1, 2)
    B, S = price.shape[:2]
    pos = torch.linspace(0.0, 1.0, S, device=price.device).view(1, S, 1).expand(B, -1, -1)
    return history, price, pos


class DiffusionDevelopment:
    def __init__(self, core, options: dict):
        self.core = core
        self.optimizers = {
            "G": torch.optim.AdamW(core.parameters(), lr=options["lr"], weight_decay=options["weight_decay"])
        }

    def train_step(self, real: torch.Tensor, history: torch.Tensor, price: torch.Tensor):
        self.core.train()
        real = real.transpose(1, 2).mul(2.0).sub(1.0)
        t = torch.randint(0, self.core.num_timesteps, (len(real),), device=real.device)
        loss, _ = objective(self.core, real, t, torch.randn_like(real), *diffusion_args(history, price))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite diffusion loss")
        optim = self.optimizers["G"]
        optim.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.core.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        return {"G": float(loss.detach()), "grad_norm": float(norm)}

    def draw(self, history: torch.Tensor, price: torch.Tensor):
        self.core.eval()
        z = torch.randn(len(price), price.shape[2], price.shape[1], device=price.device)
        return sample(self.core, z, *diffusion_args(history, price))
