# -*- coding: utf-8 -*-
"""Materialize non-generative and GAN baselines (Random Resampling/Duplication, Jittering, CWGAN-GP-MLP, TimeGAN-lite) on 70% train split."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Dict

import numpy as np
import torch

REPO_CODE = Path(__file__).resolve().parents[1]
if str(REPO_CODE) not in sys.path:
    sys.path.insert(0, str(REPO_CODE))

from pragmatic_r1.common import (
    RUNTIME_ROOT,
    SEG_LEN,
    SEQ_LEN,
    ensure_output_dirs,
    load_dataset_splits,
    save_json,
    setup_cuda_dlls,
    sha256_file,
)
from scripts.run_s1_development_generator import conditions
from scripts.run_s2_gan24_probe import CWGAN, TimeGAN, standardizer


def materialize_resampling_baseline(dataset: str, seed: int) -> Dict[str, object]:
    method = "Random Resampling" if dataset == "ST-EVCDP" else "Random Duplication"
    safe = method.replace(" ", "_")
    out_dir = RUNTIME_ROOT / "generators" / f"{dataset}_{safe}_seed{seed}"
    meta_file = out_dir / "meta.json"
    if meta_file.is_file() and (out_dir / "starts.npy").is_file():
        return json.loads(meta_file.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset_splits(dataset, include_test=False)
    eligible = ds["eligible_starts"]
    rng = np.random.Generator(np.random.PCG64(seed))
    sampled_starts = rng.choice(eligible, size=len(eligible), replace=True).astype(np.int64)
    np.save(out_dir / "starts.npy", sampled_starts)
    meta = {
        "dataset": dataset,
        "method": method,
        "variant": "with-replacement",
        "seed": seed,
        "train_updates": 0,
        "train_seconds": 0.0,
        "synthesis_seconds": 0.0,
        "peak_vram_mib": 0.0,
        "parameter_count": 0,
        "generated_path": "NA",
        "starts_path": str(out_dir / "starts.npy"),
    }
    save_json(meta_file, meta)
    return meta


def materialize_jitter_baseline(dataset: str = "UrbanEV", seed: int = 2020, fraction: float = 0.10) -> Dict[str, object]:
    out_dir = RUNTIME_ROOT / "generators" / f"{dataset}_Jittering_seed{seed}"
    meta_file = out_dir / "meta.json"
    if meta_file.is_file() and (out_dir / "generated.npy").is_file():
        return json.loads(meta_file.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset_splits(dataset, include_test=False)
    tr_d = ds["train_demand"]
    eligible = ds["eligible_starts"]

    t0 = perf_counter()
    inc = np.diff(tr_d.astype(np.float64), axis=0)
    sigma = fraction * np.sqrt(np.square(inc).mean(axis=0))
    rng = np.random.Generator(np.random.PCG64(seed))
    output = np.empty((len(eligible), tr_d.shape[1], SEG_LEN), dtype=np.float32)
    outside = 0
    for left in range(0, len(eligible), 64):
        idx = eligible[left:left + 64, None] + np.arange(SEG_LEN)
        val = tr_d[idx].transpose(0, 2, 1)
        raw = val + rng.standard_normal(val.shape) * sigma[None, :, None]
        outside += int(np.count_nonzero((raw < 0.0) | (raw > 1.0)))
        output[left:left + len(idx)] = np.clip(raw, 0.0, 1.0).astype(np.float32)
    elapsed = perf_counter() - t0

    np.save(out_dir / "generated.npy", output)
    np.save(out_dir / "starts.npy", eligible)
    meta = {
        "dataset": dataset,
        "method": "Jittering",
        "variant": "gaussian-train-increment-rms",
        "seed": seed,
        "train_updates": 0,
        "train_seconds": 0.0,
        "synthesis_seconds": elapsed,
        "peak_vram_mib": 0.0,
        "parameter_count": 0,
        "raw_outside": float(outside / output.size),
        "generated_path": str(out_dir / "generated.npy"),
        "starts_path": str(out_dir / "starts.npy"),
        "generated_sha256": sha256_file(out_dir / "generated.npy"),
    }
    save_json(meta_file, meta)
    return meta


def train_gan_baseline(dataset: str, method: str, seed: int = 2020, epochs: int = 100, batch_size: int = 64) -> Dict[str, object]:
    assert method in ("CWGAN-GP-MLP", "TimeGAN-lite")
    safe_name = method.replace(" ", "_")
    out_dir = RUNTIME_ROOT / "generators" / f"{dataset}_{safe_name}_seed{seed}"
    meta_file = out_dir / "meta.json"
    if meta_file.is_file() and (out_dir / "generated.npy").is_file() and (out_dir / "last.pt").is_file():
        return json.loads(meta_file.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset_splits(dataset, include_test=False)
    tr_d = ds["train_demand"]
    tr_p = ds["train_price"]
    eligible = ds["eligible_starts"]
    scale = standardizer(tr_p, eligible, SEG_LEN)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = (CWGAN if method == "CWGAN-GP-MLP" else TimeGAN)(tr_d.shape[1], SEG_LEN)
    param_count = sum(p.numel() for m in model.modules.values() for p in m.parameters())

    phases = [("adversarial", epochs)]
    if method == "TimeGAN-lite":
        phases = [("autoencoder", epochs // 3), ("supervisor", epochs // 3)] + phases

    sampler = np.random.default_rng(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    g_updates = 0
    for phase, n_ep in phases:
        for _ in range(n_ep):
            shuf = sampler.permutation(eligible)
            for left in range(0, len(eligible) - batch_size + 1, batch_size):
                starts = shuf[left:left + batch_size]
                target, _, p = conditions(tr_d, tr_p, starts, SEQ_LEN, SEG_LEN)
                model.train_batch(target, (p - scale[0]) / scale[1], phase)
                if phase == "adversarial":
                    g_updates += 1
    torch.cuda.synchronize()
    train_sec = perf_counter() - t0
    peak_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))

    torch.save(
        {"modules": {k: m.state_dict() for k, m in model.modules.items()}, "scale": scale},
        out_dir / "last.pt",
    )

    for m in model.modules.values():
        m.eval()
    rng = torch.Generator(device="cuda").manual_seed(81723)
    output = np.empty((len(eligible), tr_p.shape[1], SEG_LEN), dtype=np.float32)
    outside = 0
    t_s0 = perf_counter()
    with torch.no_grad():
        for left in range(0, len(eligible), batch_size):
            rows = eligible[left:left + batch_size, None] + np.arange(SEG_LEN)
            p = torch.from_numpy(np.ascontiguousarray(tr_p[rows].transpose(0, 2, 1))).cuda()
            z = torch.randn(len(p), 32, device="cuda", generator=rng)
            draw = model.draw((p - scale[0]) / scale[1], z)
            outside += int(((draw < 0.0) | (draw > 1.0)).sum())
            output[left:left + len(p)] = draw.cpu().numpy()
    torch.cuda.synchronize()
    syn_sec = perf_counter() - t_s0

    np.save(out_dir / "generated.npy", output)
    np.save(out_dir / "starts.npy", eligible)
    meta = {
        "dataset": dataset,
        "method": method,
        "variant": "aligned-price-24-step",
        "seed": seed,
        "price_scale": list(scale),
        "train_updates": g_updates,
        "train_seconds": train_sec,
        "synthesis_seconds": syn_sec,
        "peak_vram_mib": peak_mib,
        "parameter_count": int(param_count),
        "raw_outside": float(outside / output.size),
        "checkpoint_path": str(out_dir / "last.pt"),
        "generated_path": str(out_dir / "generated.npy"),
        "starts_path": str(out_dir / "starts.npy"),
        "generated_sha256": sha256_file(out_dir / "generated.npy"),
    }
    save_json(meta_file, meta)
    print(f"[{dataset} {method}] updates={g_updates} train={train_sec:.1f}s syn={syn_sec:.2f}s outside={meta['raw_outside']:.4f}", flush=True)
    return meta


# Backward-compatible aliases
def materialize_urbanev_jitter(seed: int = 2020, fraction: float = 0.10) -> Dict[str, object]:
    return materialize_jitter_baseline("UrbanEV", seed=seed, fraction=fraction)


def train_urbanev_gan_baseline(method: str, seed: int = 2020, epochs: int = 100, batch_size: int = 64) -> Dict[str, object]:
    return train_gan_baseline("UrbanEV", method=method, seed=seed, epochs=epochs, batch_size=batch_size)


if __name__ == "__main__":
    setup_cuda_dlls()
    ensure_output_dirs()
    materialize_urbanev_jitter()
    train_urbanev_gan_baseline("CWGAN-GP-MLP")
    train_urbanev_gan_baseline("TimeGAN-lite")
