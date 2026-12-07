# -*- coding: utf-8 -*-
"""Self-contained conditional projection adapter utilities for Diffusion-TS (ICLR 2024)."""

from __future__ import annotations

import torch


def make_core(N: int, S: int, cfg: dict, cls, proj_cls):
    hidden = cfg["hidden_dim"]
    core = cls(
        seq_length=S,
        feature_size=N,
        n_layer_enc=cfg["encoder_layers"],
        n_layer_dec=cfg["decoder_layers"],
        d_model=hidden,
        n_heads=4,
        timesteps=cfg["training_diffusion_steps"],
        sampling_timesteps=cfg["sampling_steps"],
        loss_type="l1",
        beta_schedule="cosine",
        kernel_size=1,
        padding_size=0,
    )
    # Embed explicit history, 24-step TOU price trajectory, and normalized horizon position.
    core.model.emb = proj_cls(3 * N + 1, hidden)
    return core.cuda()


def model_output(core, noisy: torch.Tensor, time: torch.Tensor, history: torch.Tensor, price: torch.Tensor, position: torch.Tensor):
    tail = history[:, -1:].expand(-1, noisy.shape[1] - history.shape[1], -1)
    aligned = torch.cat((history, tail), dim=1)
    features = torch.cat((noisy, aligned, price, position), dim=-1)
    trend, season = core.model(features, time)
    return trend + season


def objective(core, target: torch.Tensor, time: torch.Tensor, noise: torch.Tensor, history: torch.Tensor, price: torch.Tensor, position: torch.Tensor):
    noisy = core.q_sample(x_start=target, t=time, noise=noise)
    output = model_output(core, noisy, time, history, price, position)
    target_fft = torch.fft.fft(target.transpose(1, 2), norm="forward")
    output_fft = torch.fft.fft(output.transpose(1, 2), norm="forward")
    freq = (output_fft.real - target_fft.real).abs() + (output_fft.imag - target_fft.imag).abs()
    term = (output - target).abs().mean((1, 2)) + core.ff_weight * freq.mean((1, 2))
    return (term * core.loss_weight[time]).mean(), output


@torch.no_grad()
def sample(core, initial_noise: torch.Tensor, history: torch.Tensor, price: torch.Tensor, position: torch.Tensor):
    """Upstream eta=0 DDIM sampler with immutable history/price/position conditioning."""
    times = torch.linspace(-1, core.num_timesteps - 1, core.sampling_timesteps + 1)
    times = list(reversed(times.int().tolist()))
    x = initial_noise
    for current, next_time in zip(times, times[1:]):
        t = torch.full((x.shape[0],), current, device=x.device, dtype=torch.long)
        raw = model_output(core, x, t, history, price, position)
        start = raw.clamp(-1.0, 1.0)
        if next_time < 0:
            return start.add(1.0).div(2.0), raw.add(1.0).div(2.0)
        noise = core.predict_noise_from_start(x, t, start)
        alpha = core.alphas_cumprod[next_time]
        x = alpha.sqrt() * start + (1.0 - alpha).sqrt() * noise
    raise AssertionError("No DDIM step executed")
