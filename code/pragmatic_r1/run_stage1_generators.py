# -*- coding: utf-8 -*-
"""Stage 1 orchestrator: train/materialize PCS-GA (Full + A1-A9 ablations) and competing generators, and compute Z2-Z5 diagnostics."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

REPO_CODE = Path(__file__).resolve().parents[1]
if str(REPO_CODE) not in sys.path:
    sys.path.insert(0, str(REPO_CODE))

from pragmatic_r1.common import (
    REPO_ROOT,
    RUNTIME_ROOT,
    SEG_LEN,
    SEQ_LEN,
    TABLES_ROOT,
    ensure_output_dirs,
    load_dataset_splits,
    save_json,
    setup_cuda_dlls,
    sha256_file,
)
from pragmatic_r1.metrics_and_stats import (
    compute_discriminative_score,
    compute_z2_fidelity,
    compute_z3_novelty,
    compute_z4_boundary_and_regime,
)
from pragmatic_r1.pcsga_clean import (
    load_pcsga_for_eval,
    sample_pcsga_windows,
    train_or_load_pcsga,
)
from pragmatic_r1.urban_baselines import (
    materialize_jitter_baseline,
    materialize_resampling_baseline,
    train_gan_baseline,
)
from scripts.run_s1_development_generator import DiffusionDevelopment, conditions
from scripts.run_s1_diffusion_probe import make_core
from scripts.run_s2_gan24_probe import CWGAN, TimeGAN


def _load_diffusion_upstream(root: str) -> Optional[Tuple[object, object, str]]:
    cand = Path(os.environ.get("DIFFUSION_TS_ROOT", root))
    if not cand.is_absolute():
        cand = REPO_ROOT / cand
    if not cand.is_dir():
        print(
            f"[Info] Optional external Diffusion-TS checkout not found at {cand}; "
            "skipping Diffusion-TS (adapted) unless DIFFUSION_TS_ROOT is provided.",
            flush=True,
        )
        return None
    source = cand.resolve()
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from Models.interpretable_diffusion.gaussian_diffusion import Diffusion_TS
    from Models.interpretable_diffusion.model_utils import Conv_MLP
    import einops

    return Diffusion_TS, Conv_MLP, einops.__version__


def train_or_load_diffusion_baseline(
    dataset: str,
    seed: int,
    diff_upstream: Tuple[object, object, str],
    opts: dict,
    epochs: int = 100,
    batch_size: int = 64,
) -> Dict[str, object]:
    out_dir = RUNTIME_ROOT / "generators" / f"{dataset}_DiffusionTS_seed{seed}"
    meta_file = out_dir / "meta.json"
    if meta_file.is_file() and (out_dir / "generated.npy").is_file() and (out_dir / "last.pt").is_file():
        return json.loads(meta_file.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset_splits(dataset, include_test=False)
    tr_d, tr_p = ds["train_demand"], ds["train_price"]
    eligible = ds["eligible_starts"]

    cls, proj_cls, _ = diff_upstream
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    core = make_core(tr_d.shape[1], SEG_LEN, opts, cls, proj_cls)
    adapter = DiffusionDevelopment(core, opts)
    param_count = sum(p.numel() for p in core.parameters())

    sampler = np.random.default_rng(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    updates = 0
    for _ in range(epochs):
        shuf = sampler.permutation(eligible)
        for left in range(0, len(eligible) - batch_size + 1, batch_size):
            starts = shuf[left:left + batch_size]
            real, hist, prc = conditions(tr_d, tr_p, starts, SEQ_LEN, SEG_LEN)
            adapter.train_step(real, hist, prc)
            updates += 1
    torch.cuda.synchronize()
    train_sec = perf_counter() - t0
    peak_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    torch.save(core.state_dict(), out_dir / "last.pt")

    torch.manual_seed(81723)
    output = np.empty((len(eligible), tr_d.shape[1], SEG_LEN), dtype=np.float32)
    outside = 0
    t_s0 = perf_counter()
    with torch.no_grad():
        for left in range(0, len(eligible), batch_size):
            starts = eligible[left:left + batch_size]
            _, hist, prc = conditions(tr_d, tr_p, starts, SEQ_LEN, SEG_LEN)
            draw, raw = adapter.draw(hist, prc)
            draw, raw = draw.transpose(1, 2), raw.transpose(1, 2)
            outside += int(((raw < 0.0) | (raw > 1.0)).sum().item())
            output[left:left + len(starts)] = np.clip(draw.cpu().numpy(), 0.0, 1.0)
    torch.cuda.synchronize()
    syn_sec = perf_counter() - t_s0

    np.save(out_dir / "generated.npy", output)
    np.save(out_dir / "starts.npy", eligible)
    meta = {
        "dataset": dataset,
        "method": "Diffusion-TS (adapted)",
        "variant": "history-price-position",
        "seed": seed,
        "train_updates": updates,
        "train_seconds": train_sec,
        "synthesis_seconds": syn_sec,
        "peak_vram_mib": peak_mib,
        "parameter_count": int(param_count),
        "checkpoint_path": str(out_dir / "last.pt"),
        "generated_path": str(out_dir / "generated.npy"),
        "starts_path": str(out_dir / "starts.npy"),
        "generated_sha256": sha256_file(out_dir / "generated.npy"),
    }
    save_json(meta_file, meta)
    return meta


def collect_all_assets(diff_upstream: Optional[Tuple[object, object, str]], contract: dict) -> List[Dict[str, object]]:
    assets: List[Dict[str, object]] = []
    diff_opts = contract["Diffusion-TS (adapted)"]["model_options"]

    # 1. UrbanEV baselines & PCS-GA Full (seed=2020)
    assets.append(materialize_resampling_baseline("UrbanEV", seed=2020))
    assets.append(materialize_jitter_baseline("UrbanEV", seed=2020))
    assets.append(train_gan_baseline("UrbanEV", "CWGAN-GP-MLP", seed=2020))
    assets.append(train_gan_baseline("UrbanEV", "TimeGAN-lite", seed=2020))
    if diff_upstream is not None:
        assets.append(train_or_load_diffusion_baseline("UrbanEV", 2020, diff_upstream, diff_opts))
    assets.append(train_or_load_pcsga("UrbanEV", variant="Full", seed=2020, g_steps=1500))

    # 2. ST-EVCDP baselines & PCS-GA Full across 3 generator seeds (2021, 2022, 2023)
    assets.append(materialize_resampling_baseline("ST-EVCDP", seed=2023))
    assets.append(materialize_jitter_baseline("ST-EVCDP", seed=2023))
    assets.append(train_gan_baseline("ST-EVCDP", "CWGAN-GP-MLP", seed=2023))
    assets.append(train_gan_baseline("ST-EVCDP", "TimeGAN-lite", seed=2023))
    if diff_upstream is not None:
        assets.append(train_or_load_diffusion_baseline("ST-EVCDP", 2023, diff_upstream, diff_opts))

    for g_seed in (2023, 2021, 2022):
        assets.append(train_or_load_pcsga("ST-EVCDP", variant="Full", seed=g_seed, g_steps=1600))

    # 3. ST-EVCDP 10-variant ablations A1..A9 (seed=2023)
    for var in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9"):
        steps = None if var == "A4" else 1500
        assets.append(train_or_load_pcsga("ST-EVCDP", variant=var, seed=2023, g_steps=steps))

    return assets


@torch.no_grad()
def _draw_val_windows(
    asset: Dict[str, object],
    ds: Dict[str, object],
    val_starts: np.ndarray,
    diff_upstream: Optional[Tuple[object, object, str]],
) -> Tuple[np.ndarray, float, int]:
    val_d, val_p = ds["val_demand"], ds["val_price"]
    n_nodes = int(ds["num_nodes"])
    method = str(asset["method"])
    variant = str(asset["variant"])

    if method in ("Random Resampling", "Random Duplication"):
        tr_d = ds["train_demand"]
        starts = np.load(asset["starts_path"])
        pos = np.linspace(0, len(starts) - 1, len(val_starts), dtype=np.int64)
        s_idx = starts[pos, None] + np.arange(SEG_LEN)
        return tr_d[s_idx].transpose(0, 2, 1).copy(), 0.0, 0

    if method == "Jittering":
        inc = np.diff(ds["train_demand"].astype(np.float64), axis=0)
        sigma = 0.10 * np.sqrt(np.square(inc).mean(axis=0))
        rng = np.random.Generator(np.random.PCG64(int(asset["seed"])))
        raw = val_d[val_starts[:, None] + np.arange(SEG_LEN)].transpose(0, 2, 1)
        out = np.clip(raw + rng.standard_normal(raw.shape) * sigma[None, :, None], 0.0, 1.0).astype(np.float32)
        outside = float(np.mean((raw < 0) | (raw > 1)))
        return out, outside, 0

    if method == "PCS-GA":
        bundle, p_mean, p_std, n_scale = load_pcsga_for_eval(asset, ds)
        idx_h = val_starts[:, None] - SEQ_LEN + np.arange(SEQ_LEN)
        if variant == "A4":
            perm = np.random.Generator(np.random.PCG64(int(asset["seed"]))).permutation(len(val_starts))
            idx_p = val_starts[perm, None] + np.arange(SEG_LEN)
        else:
            idx_p = val_starts[:, None] + np.arange(SEG_LEN)
        h_np = np.ascontiguousarray(val_d[idx_h].transpose(0, 2, 1))
        p_np = np.ascontiguousarray(val_p[idx_p].transpose(0, 2, 1))
        syn, _ = sample_pcsga_windows(bundle, h_np, p_np, p_mean, p_std, sample_seed=81723, noise_scale=n_scale)
        return syn, 0.0, int(asset["parameter_count"])

    if method in ("CWGAN-GP-MLP", "TimeGAN-lite"):
        model = (CWGAN if method == "CWGAN-GP-MLP" else TimeGAN)(n_nodes, SEG_LEN)
        state = torch.load(asset["checkpoint_path"], map_location="cuda", weights_only=False)
        mod_dict = state["modules"] if "modules" in state else state
        for k, sub in model.modules.items():
            sub.load_state_dict(mod_dict[k])
            sub.eval()
        p_mean, p_std = state["scale"]
        params = sum(p.numel() for m in model.modules.values() for p in m.parameters())
        rng = torch.Generator(device="cuda").manual_seed(81723)
        rows = val_starts[:, None] + np.arange(SEG_LEN)
        p_t = torch.from_numpy(np.ascontiguousarray(val_p[rows].transpose(0, 2, 1))).cuda()
        z = torch.randn(len(p_t), 32, device="cuda", generator=rng)
        draw = model.draw((p_t - p_mean) / p_std, z)
        outside = float(((draw < 0.0) | (draw > 1.0)).float().mean().item())
        return np.clip(draw.cpu().numpy(), 0.0, 1.0), outside, int(params)

    if method.startswith("Diffusion"):
        assert diff_upstream is not None
        cls, proj_cls, _ = diff_upstream
        contract = json.loads((REPO_CODE / "configs" / "v5_conditional_assets.json").read_text(encoding="utf-8"))
        opts = contract["Diffusion-TS (adapted)"]["model_options"]
        core = make_core(n_nodes, SEG_LEN, opts, cls, proj_cls)
        core.load_state_dict(torch.load(asset["checkpoint_path"], map_location="cuda", weights_only=True))
        adapter = DiffusionDevelopment(core, opts)
        params = sum(p.numel() for p in core.parameters())
        chunks = []
        outside = 0
        torch.manual_seed(81723)
        for i in range(0, len(val_starts), 16):
            _, h_t, p_t = conditions(val_d, val_p, val_starts[i:i + 16], SEQ_LEN, SEG_LEN)
            out, raw = adapter.draw(h_t, p_t)
            out, raw = out.transpose(1, 2), raw.transpose(1, 2)
            outside += int(((raw < 0.0) | (raw > 1.0)).sum().item())
            chunks.append(np.clip(out.cpu().numpy(), 0.0, 1.0))
        arr = np.concatenate(chunks, axis=0)
        return arr, float(outside / arr.size), int(params)

    raise ValueError(f"Unsupported method {method}")


def evaluate_all_generators(assets: List[Dict[str, object]], diff_upstream: Optional[Tuple[object, object, str]]) -> None:
    out_json = TABLES_ROOT / "json" / "generation_quality_Z2_Z5.json"
    out_csv = TABLES_ROOT / "tables" / "table1_and_Z2_Z5_generation.csv"
    splits_cache = {d: load_dataset_splits(d, include_test=False) for d in ("ST-EVCDP", "UrbanEV")}
    records: List[Dict[str, object]] = []
    flat_rows: List[Dict[str, object]] = []

    n_eval = 96
    for asset in assets:
        dname = str(asset["dataset"])
        ds = splits_cache[dname]
        tr_d, tr_p = ds["train_demand"], ds["train_price"]
        va_d, va_p = ds["val_demand"], ds["val_price"]
        starts = np.load(asset["starts_path"])
        pos = np.linspace(0, len(starts) - 1, n_eval, dtype=np.int64)
        sel_starts = starts[pos]

        tr_real_96 = tr_d[sel_starts[:, None] + np.arange(SEG_LEN)].transpose(0, 2, 1)
        tr_prc_96 = tr_p[sel_starts[:, None] + np.arange(SEG_LEN)].transpose(0, 2, 1)

        if asset["generated_path"] == "NA":
            tr_syn_96 = tr_real_96.copy()
            raw_out_tr = 0.0
        else:
            syn_mmap = np.load(asset["generated_path"], mmap_mode="r")
            raw_sub = np.asarray(syn_mmap[pos], dtype=np.float32)
            raw_out_tr = float(np.mean((raw_sub < 0.0) | (raw_sub > 1.0)))
            tr_syn_96 = np.clip(raw_sub, 0.0, 1.0)

        val_starts = np.linspace(SEQ_LEN, len(va_d) - SEG_LEN, n_eval, dtype=np.int64)
        va_real_96 = va_d[val_starts[:, None] + np.arange(SEG_LEN)].transpose(0, 2, 1)
        va_prc_96 = va_p[val_starts[:, None] + np.arange(SEG_LEN)].transpose(0, 2, 1)
        va_syn_96, raw_out_va, param_cnt = _draw_val_windows(asset, ds, val_starts, diff_upstream)
        if "parameter_count" in asset and int(asset["parameter_count"]) > 0:
            param_cnt = int(asset["parameter_count"])

        z2_tr = compute_z2_fidelity(tr_real_96, tr_syn_96, raw_outside=raw_out_tr)
        z2_va = compute_z2_fidelity(va_real_96, va_syn_96, raw_outside=raw_out_va)
        disc = compute_discriminative_score(tr_real_96, tr_syn_96, va_real_96, va_syn_96)
        z3_syn = compute_z3_novelty(tr_d, tr_syn_96, SEG_LEN)
        z3_val_ref = compute_z3_novelty(tr_d, va_real_96, SEG_LEN)

        prev_tr = tr_d[np.maximum(sel_starts - 1, 0)]
        prev_va = va_d[val_starts - 1]
        z4_tr = compute_z4_boundary_and_regime(tr_real_96, tr_syn_96, prev_tr, tr_prc_96, ds["price_terciles"])
        z4_va = compute_z4_boundary_and_regime(va_real_96, va_syn_96, prev_va, va_prc_96, ds["price_terciles"])

        records.append({
            "dataset": dname,
            "method": asset["method"],
            "variant": asset["variant"],
            "seed": asset["seed"],
            "parameter_count": param_cnt,
            "z2_train": z2_tr,
            "z2_val": z2_va,
            "discriminative": disc,
            "z3_syn_to_train": z3_syn,
            "z3_val_real_to_train": z3_val_ref,
            "z4_train": z4_tr,
            "z4_val": z4_va,
        })
        flat_rows.append({
            "dataset": dname,
            "method": asset["method"],
            "variant": asset["variant"],
            "seed": asset["seed"],
            "params": param_cnt,
            "train_sec": round(float(asset["train_seconds"]), 2),
            "synth_sec": round(float(asset["synthesis_seconds"]), 3),
            "peak_vram_mib": round(float(asset["peak_vram_mib"]), 1),
            "val_PRD": round(z2_va["PRD"], 3),
            "val_RMSE": round(z2_va["paired_RMSE"], 5),
            "val_MAE": round(z2_va["paired_MAE"], 5),
            "val_W1": round(z2_va["mean_nodewise_W1"], 5),
            "val_CorrRMSE": round(z2_va["corr_offdiag_RMSE"], 5),
            "val_ACF12_err": round(z2_va["ACF_lags1_12_err"], 5),
            "disc_score": round(disc["disc_score_abs_half"], 5),
            "raw_outside_val": round(raw_out_va, 5),
            "z3_exact_dup": round(z3_syn["exact_dup_rate"], 4),
            "z3_nn_median": round(z3_syn["nn_rmse_median"], 5),
            "z4_trans_MAE": round(z4_va["transition_MAE"], 5),
            "z4_regime_q95_MAE": round(z4_tr["regime_q95_MAE"], 5),
        })

    save_json(out_json, {"records": records})
    save_json(RUNTIME_ROOT / "generators" / "all_assets_manifest.json", {"assets": assets})
    pd.DataFrame(flat_rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved generation diagnostics to {out_csv}", flush=True)


def main() -> None:
    setup_cuda_dlls()
    ensure_output_dirs()
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    contract = json.loads((REPO_CODE / "configs" / "v5_conditional_assets.json").read_text(encoding="utf-8"))
    diff_upstream = _load_diffusion_upstream(contract["diffusion_checkout"])

    t0 = perf_counter()
    assets = collect_all_assets(diff_upstream, contract)
    evaluate_all_generators(assets, diff_upstream)
    print(f"Stage 1 complete in {(perf_counter() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
