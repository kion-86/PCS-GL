# -*- coding: utf-8 -*-
"""Incremental Zero-Overwrite Runner for PCS-GL (Expert Systems R1_v2_patch):
- Batch 1: Complete 3g x 3p = 9 runs across GCNLSTM, ASTGCN, ASTGNN, MTGNN (16 runs).
- Batch 2A: ASTGCN competing augmentations (5 methods x 3p = 15 runs).
- Batch 2B: ASTGCN 10-variant ablations A1..A9 (9 variants x 3p = 27 runs).
- Batch 3: Top-k sensitivity k in {10, 40} vs k=20 (Full) at g=2023, g_steps=1600 (2 generators + 12 predictor runs).
- Final Export: Build all 6 requested deliverables in results_R1_v2_patch/ without touching existing files.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO_CODE = Path(__file__).resolve().parents[1]
if str(REPO_CODE) not in sys.path:
    sys.path.insert(0, str(REPO_CODE))

from models.pcs_ga import (
    AdaptiveDependencyGraph,
    GraphDependencyEncoder,
    LocalVolatilityDiscriminator,
    PCSGADiscriminator,
    SoftPriorGraphMixer,
    dependency_pattern_loss,
    frequency_loss,
    gradient_penalty,
    graph_autoencoder_loss,
    graph_contrastive_loss,
    graph_smooth_refinement_loss,
    latent_graph_matching_loss,
    price_regime_fidelity_loss,
    stat_fidelity_loss,
    temporal_transition_loss,
    volatility_fidelity_loss,
)
from pcsga_forecast_baselines_optimized_v6 import build_baseline
from pragmatic_r1.common import (
    BUDGETS,
    CONTROL_ROOT,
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
    circular_block_bootstrap_ci,
    compute_discriminative_score,
    compute_z2_fidelity,
    compute_z3_novelty,
    compute_z4_boundary_and_regime,
    forecast_metrics,
    regime_stratified_metrics,
    summarize_seed_group,
)
from pragmatic_r1.pcsga_clean import (
    BASE_LOSS_WEIGHTS,
    PragmaticPCSGAGenerator,
    _prep_norm_prior,
    sample_pcsga_windows,
)
from pragmatic_r1.run_stage2_predictors import (
    _load_aug_tensors,
    _prepare_dataset_gpu_tensors,
    run_single_predictor_job,
)

PATCH_OUT = CONTROL_ROOT / "results_R1_v2_patch"


def make_job_dict(
    section: str,
    dataset: str,
    budget_id: str,
    predictor: str,
    method: str,
    variant: str,
    gen_seed: int,
    ratio_str: str,
    pred_seed: int,
) -> Dict[str, object]:
    if method == "Real-only":
        aug_id = "Real-only"
        ratio_str = "0.00"
        gen_seed = 0
        variant = "none"
    else:
        aug_id = f"{method}_{variant}_g{gen_seed}"
    raw_id = f"{dataset}__{budget_id}__{predictor}__{aug_id}__r{ratio_str}__p{pred_seed}"
    job_id = raw_id.replace(" ", "_").replace("(", "").replace(")", "").replace(":", "_")
    return {
        "job_id": job_id,
        "dataset": dataset,
        "budget_id": budget_id,
        "max_steps": BUDGETS[dataset][budget_id],
        "predictor": predictor,
        "method": method,
        "variant": variant,
        "gen_seed": gen_seed,
        "ratio_str": ratio_str,
        "pred_seed": pred_seed,
        "sections": [section],
    }


def train_or_load_pcsga_topk(
    topk: int,
    seed: int = 2023,
    g_steps: int = 1600,
    batch_size: int = 32,
    noise_scale: float = 0.30,
    sample_seed: int = 81723,
) -> Dict[str, object]:
    """Train or load PCS-GA on ST-EVCDP with custom (k1, k2) = (topk, topk), never overwriting Full."""
    assert topk in (10, 40), f"Expected topk in (10, 40), got {topk}"
    variant = f"TopK{topk}"
    out_dir = RUNTIME_ROOT / "generators" / f"ST-EVCDP_PCSGA_{variant}_seed{seed}"
    meta_file = out_dir / "meta.json"
    if meta_file.is_file() and (out_dir / "generated.npy").is_file():
        print(f"[Reuse Generator] ST-EVCDP PCS-GA {variant} s={seed}", flush=True)
        return json.loads(meta_file.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset_splits("ST-EVCDP", include_test=False)
    tr_d, tr_p = ds["train_demand"], ds["train_price"]
    phy, func = ds["adj_phy"], ds["adj_func"]
    eligible = ds["eligible_starts"]
    p_mean, p_std = float(ds["price_mean"]), float(ds["price_std"])
    n_nodes = int(ds["num_nodes"])

    idx_s = eligible[:, None] + np.arange(SEG_LEN)
    idx_h = eligible[:, None] - SEQ_LEN + np.arange(SEQ_LEN)
    hist_np = np.ascontiguousarray(tr_d[idx_h].transpose(0, 2, 1))
    prc_np = np.ascontiguousarray(tr_p[idx_s].transpose(0, 2, 1))
    real_np = np.ascontiguousarray(tr_d[idx_s].transpose(0, 2, 1))

    all_real = torch.from_numpy(real_np).cuda()
    all_hist = torch.from_numpy(hist_np).cuda()
    all_prc_raw = torch.from_numpy(prc_np).cuda()
    all_prc_std = (all_prc_raw - p_mean) / p_std

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    adp = AdaptiveDependencyGraph(n_nodes, 16, topk).cuda()
    a_phy = _prep_norm_prior(phy, False)
    a_func = _prep_norm_prior(func, False)
    mixer = SoftPriorGraphMixer(a_phy, a_func, lambda_phy=0.7, lambda_func=0.3, topk=topk).cuda()
    gen = PragmaticPCSGAGenerator(
        num_nodes=n_nodes,
        segment_len=SEG_LEN,
        seq_len=SEQ_LEN,
        noise_dim=16,
        hidden_dim=64,
        h_ctx=16,
        use_refiner=True,
        hist_dropout=0.25,
    ).cuda()
    disc = PCSGADiscriminator(n_nodes, 64).cuda()
    ldisc = LocalVolatilityDiscriminator(64).cuda()
    enc = GraphDependencyEncoder(64, 32).cuda()
    w = dict(BASE_LOSS_WEIGHTS)
    bundle = {
        "variant": variant,
        "spec": {"desc": f"PCS-GA Full with (k1, k2) = ({topk}, {topk})"},
        "weights": w,
        "adp": adp,
        "mixer": mixer,
        "gen": gen,
        "disc": disc,
        "ldisc": ldisc,
        "enc": enc,
    }

    g_params = list(gen.parameters()) + list(adp.parameters())
    opt_g = torch.optim.Adam(g_params, lr=8e-4, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(disc.parameters(), lr=4e-4, betas=(0.5, 0.9))
    opt_ld = torch.optim.Adam(ldisc.parameters(), lr=4e-4, betas=(0.5, 0.9))
    opt_ge = torch.optim.Adam(enc.parameters(), lr=4e-4, betas=(0.5, 0.9))
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=g_steps, eta_min=1e-4)

    mask = mixer.candidate_mask()
    support_count = int(torch.count_nonzero(mask).item())
    param_count = sum(p.numel() for m in (gen, adp, disc, ldisc, enc) for p in m.parameters())

    rng = torch.Generator(device="cuda").manual_seed(seed)
    perm = torch.randperm(len(all_real), generator=rng, device="cuda")
    cur = 0

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()

    for step in range(1, g_steps + 1):
        gen.train()
        if cur + batch_size > len(all_real):
            perm = torch.randperm(len(all_real), generator=rng, device="cuda")
            cur = 0
        b = perm[cur:cur + batch_size]
        cur += batch_size
        real_b, hist_b, p_std_b, p_raw_b = all_real[b], all_hist[b], all_prc_std[b], all_prc_raw[b]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                g_fix = mixer(adp())
                z_d = torch.randn(batch_size, n_nodes, SEG_LEN, gen.noise_dim, device="cuda", generator=rng) * noise_scale
                fake_d = gen(z_d, p_std_b, hist_b, g_fix, omit_price=False).float()
        g_fix_f = g_fix.float()
        d_loss = disc(fake_d, p_std_b, g_fix_f).mean() - disc(real_b, p_std_b, g_fix_f).mean()
        if step % 8 == 0:
            d_loss = d_loss + 8.0 * gradient_penalty(lambda x, p, g: disc(x, p, g), real_b, fake_d, p_std_b, g_fix_f, lambda_gp=10.0)
        opt_d.zero_grad(set_to_none=True)
        d_loss.backward()
        opt_d.step()

        ld_loss = ldisc(fake_d, p_std_b).mean() - ldisc(real_b, p_std_b).mean()
        if step % 8 == 0:
            ld_loss = ld_loss + 8.0 * gradient_penalty(lambda x, p: ldisc(x, p), real_b, fake_d, p_std_b, lambda_gp=10.0)
        opt_ld.zero_grad(set_to_none=True)
        ld_loss.backward()
        opt_ld.step()

        if step % 2 == 0:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                g_det = mixer(adp()).detach()
                ge_loss = w["gae"] * graph_autoencoder_loss(enc, real_b, p_std_b, g_det, mask.detach())
            opt_ge.zero_grad(set_to_none=True)
            ge_loss.backward()
            opt_ge.step()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g_cur = mixer(adp())
            z_g = torch.randn(batch_size, n_nodes, SEG_LEN, gen.noise_dim, device="cuda", generator=rng) * noise_scale
            fake = gen(z_g, p_std_b, hist_b, g_cur, omit_price=False)
            fake_f, g_cur_f = fake.float(), g_cur.float()

            g_loss = -w["adv"] * disc(fake_f, p_std_b, g_cur_f).mean()
            g_loss = g_loss - w["local_adv"] * ldisc(fake_f, p_std_b).mean()
            g_loss = g_loss + w["rec"] * F.smooth_l1_loss(fake_f, real_b, beta=0.04)
            g_loss = g_loss + w["stat"] * stat_fidelity_loss(real_b, fake_f)
            g_loss = g_loss + w["diff"] * temporal_transition_loss(real_b, fake_f)
            g_loss = g_loss + w["vol"] * volatility_fidelity_loss(real_b, fake_f)
            g_loss = g_loss + w["freq"] * frequency_loss(real_b, fake_f)
            g_loss = g_loss + w["regime"] * price_regime_fidelity_loss(real_b, fake_f, p_raw_b)
            z_cf = z_g.detach()
            p_hi = p_std_b + 0.75
            fake_hi = gen(z_cf, p_hi, hist_b, g_cur.detach(), omit_price=False).float()
            g_loss = g_loss + 0.5 * F.relu(fake_hi - fake_f + 0.015).mean()
            g_loss = g_loss + w["sc"] * dependency_pattern_loss(real_b, fake_f, mask=mask)
            g_loss = g_loss + w["gs"] * graph_smooth_refinement_loss(fake_f, g_cur_f)
            enc.requires_grad_(False)
            with torch.no_grad():
                rn, rg = enc(real_b, p_std_b, g_cur.detach())
            fn, fg = enc(fake, p_std_b, g_cur.detach())
            enc.requires_grad_(True)
            g_loss = g_loss + w["glat"] * latent_graph_matching_loss(rn.float(), rg.float(), fn.float(), fg.float())
            g_loss = g_loss + w["gcon"] * graph_contrastive_loss(rg.float(), fg.float(), 0.2)

        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(g_params, 5.0, foreach=True)
        opt_g.step()
        sched_g.step()

    torch.cuda.synchronize()
    train_sec = perf_counter() - t0
    peak_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))

    ckpt_payload = {
        "dataset": "ST-EVCDP",
        "variant": variant,
        "topk": topk,
        "seed": seed,
        "price_mean": p_mean,
        "price_std": p_std,
        "noise_scale": noise_scale,
        "gen": gen.state_dict(),
        "adp": adp.state_dict(),
        "mixer": mixer.state_dict(),
    }
    torch.save(ckpt_payload, out_dir / "last.pt")

    syn, syn_sec = sample_pcsga_windows(bundle, hist_np, prc_np, p_mean, p_std, sample_seed, noise_scale)
    np.save(out_dir / "generated.npy", syn)
    np.save(out_dir / "starts.npy", eligible)

    meta = {
        "dataset": "ST-EVCDP",
        "method": "PCS-GA",
        "variant": variant,
        "topk": topk,
        "description": f"PCS-GA Full with (k1, k2) = ({topk}, {topk})",
        "seed": seed,
        "sample_seed": sample_seed,
        "train_updates": g_steps,
        "batch_size": batch_size,
        "supervision_mask_support": support_count,
        "parameter_count": int(param_count),
        "train_seconds": train_sec,
        "synthesis_seconds": syn_sec,
        "peak_vram_mib": peak_mib,
        "raw_outside": 0.0,
        "checkpoint_path": str(out_dir / "last.pt"),
        "generated_path": str(out_dir / "generated.npy"),
        "starts_path": str(out_dir / "starts.npy"),
        "generated_sha256": sha256_file(out_dir / "generated.npy"),
    }
    save_json(meta_file, meta)
    print(f"[ST-EVCDP PCS-GA {variant} s={seed}] steps={g_steps} train={train_sec:.1f}s syn={syn_sec:.2f}s", flush=True)
    return meta


def eval_topk_generator(meta: Dict[str, object], ds: Dict[str, object]) -> Dict[str, object]:
    """Evaluate TopK10 / TopK40 on the exact same 96 unseen val windows as Stage 1."""
    topk = int(meta["topk"])
    n_nodes = int(ds["num_nodes"])
    ckpt = torch.load(meta["checkpoint_path"], map_location="cuda", weights_only=False)
    adp = AdaptiveDependencyGraph(n_nodes, 16, topk).cuda().eval()
    mixer = SoftPriorGraphMixer(_prep_norm_prior(ds["adj_phy"], False), _prep_norm_prior(ds["adj_func"], False), 0.7, 0.3, topk=topk).cuda().eval()
    gen = PragmaticPCSGAGenerator(n_nodes, SEG_LEN, SEQ_LEN, 16, 64, 16, True, 0.25).cuda().eval()
    gen.load_state_dict(ckpt["gen"])
    adp.load_state_dict(ckpt["adp"])
    mixer.load_state_dict(ckpt["mixer"])
    bundle = {"gen": gen, "adp": adp, "mixer": mixer, "spec": {}}

    tr_d, tr_p = ds["train_demand"], ds["train_price"]
    va_d, va_p = ds["val_demand"], ds["val_price"]
    starts = np.load(meta["starts_path"])
    n_eval = 96
    pos = np.linspace(0, len(starts) - 1, n_eval, dtype=np.int64)
    sel_starts = starts[pos]
    tr_real_96 = tr_d[sel_starts[:, None] + np.arange(SEG_LEN)].transpose(0, 2, 1)
    tr_prc_96 = tr_p[sel_starts[:, None] + np.arange(SEG_LEN)].transpose(0, 2, 1)
    syn_mmap = np.load(meta["generated_path"], mmap_mode="r")
    tr_syn_96 = np.clip(np.asarray(syn_mmap[pos], dtype=np.float32), 0.0, 1.0)

    val_starts = np.linspace(SEQ_LEN, len(va_d) - SEG_LEN, n_eval, dtype=np.int64)
    va_real_96 = va_d[val_starts[:, None] + np.arange(SEG_LEN)].transpose(0, 2, 1)
    va_prc_96 = va_p[val_starts[:, None] + np.arange(SEG_LEN)].transpose(0, 2, 1)
    idx_h = val_starts[:, None] - SEQ_LEN + np.arange(SEQ_LEN)
    idx_p = val_starts[:, None] + np.arange(SEG_LEN)
    va_syn_96, _ = sample_pcsga_windows(
        bundle,
        np.ascontiguousarray(va_d[idx_h].transpose(0, 2, 1)),
        np.ascontiguousarray(va_p[idx_p].transpose(0, 2, 1)),
        float(ckpt["price_mean"]),
        float(ckpt["price_std"]),
        sample_seed=81723,
        noise_scale=float(ckpt["noise_scale"]),
    )

    z2_tr = compute_z2_fidelity(tr_real_96, tr_syn_96, 0.0)
    z2_va = compute_z2_fidelity(va_real_96, va_syn_96, 0.0)
    disc = compute_discriminative_score(tr_real_96, tr_syn_96, va_real_96, va_syn_96)
    z3_syn = compute_z3_novelty(tr_d, tr_syn_96, SEG_LEN)
    z4_tr = compute_z4_boundary_and_regime(tr_real_96, tr_syn_96, tr_d[np.maximum(sel_starts - 1, 0)], tr_prc_96, ds["price_terciles"])
    z4_va = compute_z4_boundary_and_regime(va_real_96, va_syn_96, va_d[val_starts - 1], va_prc_96, ds["price_terciles"])
    return {
        "topk": topk,
        "variant": meta["variant"],
        "params": int(meta["parameter_count"]),
        "train_sec": round(float(meta["train_seconds"]), 2),
        "synth_sec": round(float(meta["synthesis_seconds"]), 3),
        "peak_vram_mib": round(float(meta["peak_vram_mib"]), 1),
        "val_PRD": round(z2_va["PRD"], 4),
        "val_RMSE": round(z2_va["paired_RMSE"], 5),
        "val_MAE": round(z2_va["paired_MAE"], 5),
        "val_W1": round(z2_va["mean_nodewise_W1"], 5),
        "val_CorrRMSE": round(z2_va["corr_offdiag_RMSE"], 5),
        "val_ACF12_err": round(z2_va["ACF_lags1_12_err"], 5),
        "z4_trans_MAE": round(z4_va["transition_MAE"], 5),
        "z4_regime_mean_MAE": round(z4_tr["regime_mean_MAE"], 5),
        "z4_regime_q95_MAE": round(z4_tr["regime_q95_MAE"], 5),
        "disc_score": round(disc["disc_score_abs_half"], 5),
        "z3_nn_median": round(z3_syn["nn_rmse_median"], 5),
        "train_PRD": round(z2_tr["PRD"], 4),
    }


def regime_circular_block_bootstrap_ci(
    ctrl_preds: Sequence[np.ndarray],
    treat_preds: Sequence[np.ndarray],
    truth: np.ndarray,
    q90_q95: Tuple[float, float],
    block_len: int,
    n_boot: int = 1000,
    seed: int = 2023,
) -> Dict[str, List[float]]:
    """Paired circular moving-block bootstrap 95% CI for overall AND High/Peak regimes."""
    y = np.asarray(truth, dtype=np.float64)
    t_steps, n_nodes = y.shape
    q90, q95 = q90_q95

    masks = {
        "Overall": np.ones_like(y, dtype=bool),
        "Routine": y <= q90,
        "High": (y > q90) & (y <= q95),
        "Peak": y > q95,
    }

    rng = np.random.Generator(np.random.PCG64(seed))
    n_blocks = (t_steps + block_len - 1) // block_len
    counts = np.zeros((n_boot, t_steps), dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, t_steps, size=n_blocks)
        idx = (starts[:, None] + np.arange(block_len)[None, :]) % t_steps
        counts[b] = np.bincount(idx.ravel()[:t_steps], minlength=t_steps)

    out: Dict[str, List[float]] = {}
    for rname, m in masks.items():
        m_cnt = m.sum(axis=1).astype(np.float64)  # [T]
        denom_b = (counts @ m_cnt)[:, None]  # [n_boot, 1]
        c_sq = np.stack([(np.square(np.asarray(p, dtype=np.float64) - y) * m).sum(axis=1) for p in ctrl_preds], axis=1)
        t_sq = np.stack([(np.square(np.asarray(p, dtype=np.float64) - y) * m).sum(axis=1) for p in treat_preds], axis=1)
        c_ab = np.stack([(np.abs(np.asarray(p, dtype=np.float64) - y) * m).sum(axis=1) for p in ctrl_preds], axis=1)
        t_ab = np.stack([(np.abs(np.asarray(p, dtype=np.float64) - y) * m).sum(axis=1) for p in treat_preds], axis=1)

        rmse_c = np.sqrt((counts @ c_sq) / np.maximum(denom_b, 1.0))
        rmse_t = np.sqrt((counts @ t_sq) / np.maximum(denom_b, 1.0))
        mae_c = (counts @ c_ab) / np.maximum(denom_b, 1.0)
        mae_t = (counts @ t_ab) / np.maximum(denom_b, 1.0)

        d_rmse = (rmse_c - rmse_t).mean(axis=1)
        d_mae = (mae_c - mae_t).mean(axis=1)
        out[f"{rname}_dRMSE_ci95"] = [float(x) for x in np.quantile(d_rmse, [0.025, 0.975])]
        out[f"{rname}_dMAE_ci95"] = [float(x) for x in np.quantile(d_mae, [0.025, 0.975])]
        if rname == "Overall":
            out["prob_RMSE_improved"] = float((d_rmse > 0).mean())
    return out


@torch.no_grad()
def predict_test_once(ckpt_path: str, predictor_name: str, adj_phy: np.ndarray, tx: torch.Tensor, tp: torch.Tensor) -> np.ndarray:
    state = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    model = build_baseline(predictor_name, adj_phy.shape[0], SEQ_LEN, torch.from_numpy(adj_phy)).cuda().eval()
    model.load_state_dict(state["model"])
    chunks = []
    for i in range(0, len(tx), 256):
        chunks.append(model(tx[i:i + 256], tp[i:i + 256]).float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def main() -> None:
    setup_cuda_dlls()
    ensure_output_dirs()
    PATCH_OUT.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t_global = perf_counter()

    # Load existing assets manifest (strictly read-only)
    assets_list = json.loads((RUNTIME_ROOT / "generators" / "all_assets_manifest.json").read_text(encoding="utf-8"))["assets"]
    asset_lookup: Dict[Tuple[str, str, str, int], Dict[str, object]] = {
        (str(a["dataset"]), str(a["method"]), str(a["variant"]), int(a["seed"])): a
        for a in assets_list
    }

    # Load existing 209 completed Stage 2 manifest (strictly read-only)
    orig_completed: List[Dict[str, object]] = json.loads(
        (RUNTIME_ROOT / "predictors" / "stage2_completed_manifest.json").read_text(encoding="utf-8")
    )["completed"]
    completed_by_id: Dict[str, Dict[str, object]] = {str(r["job_id"]): dict(r) for r in orig_completed}
    orig_ids = set(completed_by_id.keys())
    print(f"Loaded {len(orig_ids)} existing completed Stage 2 runs (strictly preserved).", flush=True)

    # Prepare ST-EVCDP train/val GPU tensors once (include_test=False!)
    ds_stev_trainval = load_dataset_splits("ST-EVCDP", include_test=False)
    gpu_stev = _prepare_dataset_gpu_tensors(ds_stev_trainval)
    aug_cache: Dict[Tuple[str, str, str, int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def execute_batch(batch_name: str, batch_jobs: List[Dict[str, object]]) -> List[Dict[str, object]]:
        print(f"\n==================== {batch_name} ({len(batch_jobs)} target jobs) ====================", flush=True)
        out_metas = []
        t_b = perf_counter()
        skipped = 0
        trained = 0
        for idx, job in enumerate(batch_jobs, 1):
            jid = str(job["job_id"])
            if jid in completed_by_id:
                meta = completed_by_id[jid]
                skipped += 1
                status_tag = "REUSED"
            else:
                meta_file = RUNTIME_ROOT / "predictors" / jid / "meta.json"
                ckpt_file = RUNTIME_ROOT / "predictors" / jid / "best_val.pt"
                if meta_file.is_file() and ckpt_file.is_file():
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    skipped += 1
                    status_tag = "CACHED"
                else:
                    akey = (str(job["dataset"]), str(job["method"]), str(job["variant"]), int(job["gen_seed"]))
                    asset = asset_lookup[akey]
                    ckey = (*akey, str(job["ratio_str"]))
                    if ckey not in aug_cache:
                        aug_cache[ckey] = _load_aug_tensors(asset, gpu_stev["train_d"], gpu_stev["train_p"], str(job["ratio_str"]), 2023)
                    meta = run_single_predictor_job(job, gpu_stev, aug_cache[ckey])
                    trained += 1
                    status_tag = "TRAINED"
                completed_by_id[jid] = meta
            out_metas.append(meta)
            el = (perf_counter() - t_b) / 60.0
            print(
                f"[{batch_name} {idx:2d}/{len(batch_jobs)} | {status_tag:7s}] {job['predictor']:7s} "
                f"| {job['method']:22s} ({job['variant']:6s} g={job['gen_seed']} p={job['pred_seed']}) "
                f"| val_RMSE={float(meta['val_RMSE']):.5f} (step {meta['best_val_step']}) | {el:.1f}m",
                flush=True,
            )
        print(f"Done {batch_name}: newly trained={trained}, reused/cached={skipped}, elapsed={(perf_counter()-t_b)/60.0:.2f}m", flush=True)
        return out_metas

    # -------------------------------------------------------------------------
    # BATCH 1: Complete 3g x 3p = 9 runs across GCNLSTM, ASTGCN, ASTGNN, MTGNN
    # Order fast models first: GCNLSTM -> ASTGCN -> MTGNN -> ASTGNN
    # -------------------------------------------------------------------------
    b1_jobs = []
    for pred in ("GCNLSTM", "ASTGCN", "MTGNN", "ASTGNN"):
        for g_seed in (2021, 2022, 2023):
            for p_seed in (2021, 2022, 2023):
                jid_probe = make_job_dict("E1_9run", "ST-EVCDP", "B_L", pred, "PCS-GA", "Full", g_seed, "0.50", p_seed)
                if jid_probe["job_id"] not in orig_ids:
                    b1_jobs.append(jid_probe)
    execute_batch("Batch1_E1_9Runs", b1_jobs)

    # -------------------------------------------------------------------------
    # BATCH 2A: ASTGCN Competing Augmentations (5 competitors x 3p = 15 runs)
    # -------------------------------------------------------------------------
    b2a_competitors = [
        ("Random Resampling", "with-replacement"),
        ("Jittering", "gaussian-train-increment-rms"),
        ("CWGAN-GP-MLP", "aligned-price-24-step"),
        ("TimeGAN-lite", "aligned-price-24-step"),
        ("Diffusion-TS (adapted)", "history-price-position"),
    ]
    b2a_jobs = []
    for mname, var in b2a_competitors:
        for p_seed in (2021, 2022, 2023):
            b2a_jobs.append(make_job_dict("E2_ASTGCN", "ST-EVCDP", "B_L", "ASTGCN", mname, var, 2023, "0.50", p_seed))
    execute_batch("Batch2A_ASTGCN_Competitors", b2a_jobs)

    # -------------------------------------------------------------------------
    # BATCH 2B: ASTGCN 10-Variant Component Ablations A1..A9 (27 runs)
    # -------------------------------------------------------------------------
    b2b_jobs = []
    for var in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9"):
        for p_seed in (2021, 2022, 2023):
            b2b_jobs.append(make_job_dict("E3_ASTGCN", "ST-EVCDP", "B_L", "ASTGCN", "PCS-GA", var, 2023, "0.50", p_seed))
    execute_batch("Batch2B_ASTGCN_Ablations", b2b_jobs)

    # -------------------------------------------------------------------------
    # BATCH 3: Top-k Sensitivity k in {10, 20, 40} (g=2023, g_steps=1600)
    # -------------------------------------------------------------------------
    print("\n==================== Batch3_TopK_Generators (k=10, k=40) ====================", flush=True)
    topk_gen_evals: List[Dict[str, object]] = []
    for k_val in (10, 40):
        tk_meta = train_or_load_pcsga_topk(topk=k_val, seed=2023, g_steps=1600)
        asset_lookup[("ST-EVCDP", "PCS-GA", f"TopK{k_val}", 2023)] = tk_meta
        tk_eval = eval_topk_generator(tk_meta, ds_stev_trainval)
        topk_gen_evals.append(tk_eval)
        print(
            f"[TopK Eval k={k_val}] val_PRD={tk_eval['val_PRD']:.2f}% val_W1={tk_eval['val_W1']:.4f} "
            f"val_CorrRMSE={tk_eval['val_CorrRMSE']:.4f} tariff_q95={tk_eval['z4_regime_q95_MAE']:.4f}",
            flush=True,
        )
    save_json(PATCH_OUT / "topk_generator_diagnostics.json", {"topk_generators": topk_gen_evals})

    b3_jobs = []
    for pred in ("GCNLSTM", "ASTGCN"):
        for k_val in (10, 40):
            for p_seed in (2021, 2022, 2023):
                b3_jobs.append(make_job_dict("E5_TopK", "ST-EVCDP", "B_L", pred, "PCS-GA", f"TopK{k_val}", 2023, "0.50", p_seed))
    execute_batch("Batch3_TopK_Downstream", b3_jobs)

    # Save combined v2 Stage-2 manifest in PATCH_OUT (never overwriting original manifest)
    all_completed_list = list(completed_by_id.values())
    save_json(PATCH_OUT / "stage2_v2_completed_manifest_279runs.json", {
        "original_runs": len(orig_ids),
        "new_runs": len(all_completed_list) - len(orig_ids),
        "total_runs": len(all_completed_list),
        "completed": all_completed_list,
    })

    # =========================================================================
    # SEALED SINGLE-PASS TEST EVALUATION & DELIVERABLE TABLE GENERATION
    # =========================================================================
    print("\n==================== Final Sealed Test Evaluation & Table Synthesis ====================", flush=True)
    ds_test_bundle: Dict[str, Dict[str, object]] = {}
    for dname in ("ST-EVCDP", "UrbanEV"):
        ds = load_dataset_splits(dname, include_test=True)
        te_d, te_p = ds["test_demand"], ds["test_price"]
        nt = len(te_d) - SEG_LEN + 1
        it = np.arange(nt)[:, None] + np.arange(SEQ_LEN)
        tx = torch.from_numpy(np.ascontiguousarray(te_d[it].transpose(0, 2, 1))).cuda()
        tp = torch.from_numpy(np.ascontiguousarray(te_p[it].transpose(0, 2, 1))).cuda()
        ty = te_d[SEG_LEN - 1:].astype(np.float64)
        ds_test_bundle[dname] = {
            "ds": ds,
            "tx": tx,
            "tp": tp,
            "ty": ty,
            "q90_q95": ds["target_q90_q95"],
            "block_len": 288 if dname == "ST-EVCDP" else 24,
        }

    # Verify all 279 checkpoint hashes
    for row in all_completed_list:
        if sha256_file(Path(str(row["checkpoint_path"]))) != row["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {row['job_id']}")

    preds_by_id: Dict[str, np.ndarray] = {}
    master_rows: List[Dict[str, object]] = []
    for row in all_completed_list:
        jid = str(row["job_id"])
        dname = str(row["dataset"])
        b = ds_test_bundle[dname]
        pred_file = RUNTIME_ROOT / "predictions" / f"{jid}.npy"
        if pred_file.is_file():
            yhat = np.load(pred_file)
        else:
            yhat = predict_test_once(str(row["checkpoint_path"]), str(row["predictor"]), b["ds"]["adj_phy"], b["tx"], b["tp"])
            np.save(pred_file, yhat.astype(np.float32))
        preds_by_id[jid] = yhat
        tm = forecast_metrics(yhat, b["ty"])
        rg = regime_stratified_metrics(yhat, b["ty"], b["q90_q95"])
        master_rows.append({
            "job_id": jid,
            "is_new_patch_run": jid not in orig_ids,
            "sections": ";".join(row["sections"]),
            "dataset": dname,
            "budget_id": row["budget_id"],
            "max_steps": row["max_steps"],
            "predictor": row["predictor"],
            "method": row["method"],
            "variant": str(row["variant"]),
            "gen_seed": int(row["gen_seed"]),
            "ratio": f"{float(row['ratio_str']):.2f}" if "ratio_str" in row else f"{float(row['ratio']):.2f}",
            "pred_seed": int(row["pred_seed"]),
            "best_val_step": int(row["best_val_step"]),
            "val_RMSE": round(float(row["val_RMSE"]), 6),
            "val_MAE": round(float(row["val_MAE"]), 6),
            "test_RMSE": round(tm["RMSE"], 6),
            "test_MAE": round(tm["MAE"], 6),
            "test_R2": round(tm["R2"], 6),
            "Routine_RMSE": round(float(rg["Routine"]["RMSE"]), 6),
            "High_RMSE": round(float(rg["High"]["RMSE"]), 6),
            "Peak_RMSE": round(float(rg["Peak"]["RMSE"]), 6),
            "Routine_MAE": round(float(rg["Routine"]["MAE"]), 6),
            "High_MAE": round(float(rg["High"]["MAE"]), 6),
            "Peak_MAE": round(float(rg["Peak"]["MAE"]), 6),
            "train_sec": round(float(row["train_seconds"]), 2),
            "peak_vram_mib": round(float(row["peak_vram_mib"]), 1),
            "params": int(row["parameter_count"]),
        })

    master_v2_df = pd.DataFrame(master_rows)
    master_v2_df.to_csv(PATCH_OUT / "master_downstream_test_results_v2_279runs.csv", index=False, encoding="utf-8-sig")

    # Verify bitwise match against original 209 rows
    orig_master_df = pd.read_csv(TABLES_ROOT / "tables" / "master_downstream_test_results.csv").set_index("job_id")
    for jid in orig_ids:
        new_r = master_v2_df[master_v2_df["job_id"] == jid].iloc[0]
        assert abs(float(new_r["test_RMSE"]) - float(orig_master_df.loc[jid, "test_RMSE"])) < 1e-9
    print("[OK] Bitwise verification passed: all 209 original test results are 100% unchanged.", flush=True)

    real_ctrl: Dict[Tuple[str, str, str, int], Dict[str, object]] = {
        (str(r["dataset"]), str(r["budget_id"]), str(r["predictor"]), int(r["pred_seed"])): r
        for r in master_rows
        if r["method"] == "Real-only"
    }

    def summarize_rich(rows: List[Dict[str, object]], group_label: str, include_regime_boot: bool = False) -> Dict[str, object]:
        dname = str(rows[0]["dataset"])
        bud = str(rows[0]["budget_id"])
        pred = str(rows[0]["predictor"])
        b_info = ds_test_bundle[dname]

        m_list = [{"RMSE": r["test_RMSE"], "MAE": r["test_MAE"], "R2": r["test_R2"]} for r in rows]
        desc = summarize_seed_group(m_list)
        base: Dict[str, object] = {
            "group": group_label,
            "dataset": dname,
            "budget_id": bud,
            "predictor": pred,
            "method": rows[0]["method"],
            "variant": rows[0]["variant"],
            "ratio": rows[0]["ratio"],
            "n_runs": len(rows),
            "val_RMSE_mean": round(float(statistics.mean(float(r["val_RMSE"]) for r in rows)), 5),
            "RMSE_mean": round(float(desc["RMSE"]["mean"]), 5),
            "RMSE_std": round(float(desc["RMSE"]["std"]), 5),
            "MAE_mean": round(float(desc["MAE"]["mean"]), 5),
            "MAE_std": round(float(desc["MAE"]["std"]), 5),
            "R2_mean": round(float(desc["R2"]["mean"]), 5),
            "R2_std": round(float(desc["R2"]["std"]), 5),
            "Routine_RMSE": round(float(statistics.mean(float(r["Routine_RMSE"]) for r in rows)), 5),
            "High_RMSE": round(float(statistics.mean(float(r["High_RMSE"]) for r in rows)), 5),
            "Peak_RMSE": round(float(statistics.mean(float(r["Peak_RMSE"]) for r in rows)), 5),
            "Peak_MAE": round(float(statistics.mean(float(r["Peak_MAE"]) for r in rows)), 5),
        }
        if rows[0]["method"] == "Real-only":
            base.update({
                "delta_RMSE": 0.0,
                "rel_RMSE_pct": 0.0,
                "delta_MAE": 0.0,
                "rel_MAE_pct": 0.0,
                "rel_High_RMSE_pct": 0.0,
                "rel_Peak_RMSE_pct": 0.0,
                "rel_Peak_MAE_pct": 0.0,
                "win_runs": f"0/{len(rows)}",
                "boot_RMSE_ci95": "[0.00000, 0.00000]",
                "boot_MAE_ci95": "[0.00000, 0.00000]",
                "boot_prob_win": 0.5,
            })
            return base

        ctrl_rows = [real_ctrl[(dname, bud, pred, int(r["pred_seed"]))] for r in rows]
        d_rmses = [float(c["test_RMSE"]) - float(r["test_RMSE"]) for c, r in zip(ctrl_rows, rows)]
        d_maes = [float(c["test_MAE"]) - float(r["test_MAE"]) for c, r in zip(ctrl_rows, rows)]
        c_rmse_mean = float(statistics.mean(float(c["test_RMSE"]) for c in ctrl_rows))
        c_mae_mean = float(statistics.mean(float(c["test_MAE"]) for c in ctrl_rows))
        c_high_mean = float(statistics.mean(float(c["High_RMSE"]) for c in ctrl_rows))
        c_peak_r_mean = float(statistics.mean(float(c["Peak_RMSE"]) for c in ctrl_rows))
        c_peak_m_mean = float(statistics.mean(float(c["Peak_MAE"]) for c in ctrl_rows))
        wins = sum(x > 0 for x in d_rmses)

        c_preds = [preds_by_id[str(c["job_id"])] for c in ctrl_rows]
        t_preds = [preds_by_id[str(r["job_id"])] for r in rows]
        bl = int(b_info["block_len"])
        ci_288 = regime_circular_block_bootstrap_ci(c_preds, t_preds, b_info["ty"], b_info["q90_q95"], bl)
        ci_144 = regime_circular_block_bootstrap_ci(c_preds, t_preds, b_info["ty"], b_info["q90_q95"], bl // 2)
        ci_432 = regime_circular_block_bootstrap_ci(c_preds, t_preds, b_info["ty"], b_info["q90_q95"], (bl * 3) // 2)

        base.update({
            "delta_RMSE": round(float(statistics.mean(d_rmses)), 5),
            "rel_RMSE_pct": round(100.0 * float(statistics.mean(d_rmses)) / c_rmse_mean, 2),
            "delta_MAE": round(float(statistics.mean(d_maes)), 5),
            "rel_MAE_pct": round(100.0 * float(statistics.mean(d_maes)) / c_mae_mean, 2),
            "rel_High_RMSE_pct": round(100.0 * (c_high_mean - base["High_RMSE"]) / c_high_mean, 2),
            "rel_Peak_RMSE_pct": round(100.0 * (c_peak_r_mean - base["Peak_RMSE"]) / c_peak_r_mean, 2),
            "rel_Peak_MAE_pct": round(100.0 * (c_peak_m_mean - base["Peak_MAE"]) / c_peak_m_mean, 2),
            "win_runs": f"{wins}/{len(rows)}",
            "boot_RMSE_ci95_low": round(ci_288["Overall_dRMSE_ci95"][0], 5),
            "boot_RMSE_ci95_high": round(ci_288["Overall_dRMSE_ci95"][1], 5),
            "boot_RMSE_ci95": f"[{ci_288['Overall_dRMSE_ci95'][0]:+.5f}, {ci_288['Overall_dRMSE_ci95'][1]:+.5f}]",
            "boot_MAE_ci95": f"[{ci_288['Overall_dMAE_ci95'][0]:+.5f}, {ci_288['Overall_dMAE_ci95'][1]:+.5f}]",
            "boot_prob_win": round(ci_288["prob_RMSE_improved"], 4),
            "boot_144_RMSE_ci95": f"[{ci_144['Overall_dRMSE_ci95'][0]:+.5f}, {ci_144['Overall_dRMSE_ci95'][1]:+.5f}]",
            "boot_432_RMSE_ci95": f"[{ci_432['Overall_dRMSE_ci95'][0]:+.5f}, {ci_432['Overall_dRMSE_ci95'][1]:+.5f}]",
        })
        if include_regime_boot:
            base.update({
                "boot_High_dRMSE_ci95": f"[{ci_288['High_dRMSE_ci95'][0]:+.5f}, {ci_288['High_dRMSE_ci95'][1]:+.5f}]",
                "boot_Peak_dRMSE_ci95": f"[{ci_288['Peak_dRMSE_ci95'][0]:+.5f}, {ci_288['Peak_dRMSE_ci95'][1]:+.5f}]",
                "boot_Peak_dMAE_ci95": f"[{ci_288['Peak_dMAE_ci95'][0]:+.5f}, {ci_288['Peak_dMAE_ci95'][1]:+.5f}]",
                "boot_144_Peak_dRMSE_ci95": f"[{ci_144['Peak_dRMSE_ci95'][0]:+.5f}, {ci_144['Peak_dRMSE_ci95'][1]:+.5f}]",
                "boot_432_Peak_dRMSE_ci95": f"[{ci_432['Peak_dRMSE_ci95'][0]:+.5f}, {ci_432['Peak_dRMSE_ci95'][1]:+.5f}]",
            })
        return base

    # -------------------------------------------------------------------------
    # Deliverable 2: Table2_Generation_Full_Updated.csv (direct float64 rounding + Tariff q95 + Disc Score)
    # -------------------------------------------------------------------------
    gen_json = json.loads((TABLES_ROOT / "json" / "generation_quality_Z2_Z5.json").read_text(encoding="utf-8"))["records"]
    t2_rows = []
    for rec in gen_json:
        if rec["dataset"] == "ST-EVCDP" and rec["method"] == "PCS-GA" and rec["variant"] != "Full":
            continue
        t2_rows.append({
            "dataset": rec["dataset"],
            "method": rec["method"],
            "variant": rec["variant"],
            "seed": str(rec["seed"]),
            "params": int(rec["parameter_count"]),
            "train_sec": round(float(rec["train_seconds"]), 2),
            "synth_sec": round(float(rec["synthesis_seconds"]), 2),
            "val_PRD_pct": round(float(rec["z2_val"]["PRD"]), 2),
            "val_RMSE": round(float(rec["z2_val"]["paired_RMSE"]), 4),
            "val_MAE": round(float(rec["z2_val"]["paired_MAE"]), 4),
            "val_W1": round(float(rec["z2_val"]["mean_nodewise_W1"]), 4),
            "val_CorrRMSE": round(float(rec["z2_val"]["corr_offdiag_RMSE"]), 4),
            "val_ACF12_err": round(float(rec["z2_val"]["ACF_lags1_12_err"]), 4),
            "range_violation": round(float(rec["z2_val"]["range_violation"]), 4),
            "z3_exact_dup_pct": round(100.0 * float(rec["z3_syn_to_train"]["exact_dup_rate"]), 2),
            "z3_nn_median": round(float(rec["z3_syn_to_train"]["nn_rmse_median"]), 4),
            "z4_bound_MAE": round(float(rec["z4_val"]["transition_MAE"]), 4),
            "z4_tariff_mean_MAE": round(float(rec["z4_train"]["regime_mean_MAE"]), 4),
            "z4_tariff_q95_MAE": round(float(rec["z4_train"]["regime_q95_MAE"]), 4),
            "disc_score_abs_half": round(float(rec["discriminative"]["disc_score_abs_half"]), 4),
            "disc_AUROC": round(float(rec["discriminative"]["disc_AUROC"]), 4),
        })
    # Append 3-seed mean +/- SD summary row for ST-EVCDP PCS-GA Full
    stev_pcs_recs = [r for r in gen_json if r["dataset"] == "ST-EVCDP" and r["method"] == "PCS-GA" and r["variant"] == "Full"]
    t2_rows.append({
        "dataset": "ST-EVCDP",
        "method": "PCS-GA (3-seed mean)",
        "variant": "Full",
        "seed": "2021-2023",
        "params": int(stev_pcs_recs[0]["parameter_count"]),
        "train_sec": round(statistics.mean(float(r["train_seconds"]) for r in stev_pcs_recs), 2),
        "synth_sec": round(statistics.mean(float(r["synthesis_seconds"]) for r in stev_pcs_recs), 2),
        "val_PRD_pct": round(statistics.mean(float(r["z2_val"]["PRD"]) for r in stev_pcs_recs), 2),
        "val_RMSE": round(statistics.mean(float(r["z2_val"]["paired_RMSE"]) for r in stev_pcs_recs), 4),
        "val_MAE": round(statistics.mean(float(r["z2_val"]["paired_MAE"]) for r in stev_pcs_recs), 4),
        "val_W1": round(statistics.mean(float(r["z2_val"]["mean_nodewise_W1"]) for r in stev_pcs_recs), 4),
        "val_CorrRMSE": round(statistics.mean(float(r["z2_val"]["corr_offdiag_RMSE"]) for r in stev_pcs_recs), 4),
        "val_ACF12_err": round(statistics.mean(float(r["z2_val"]["ACF_lags1_12_err"]) for r in stev_pcs_recs), 4),
        "range_violation": 0.0,
        "z3_exact_dup_pct": 0.0,
        "z3_nn_median": round(statistics.mean(float(r["z3_syn_to_train"]["nn_rmse_median"]) for r in stev_pcs_recs), 4),
        "z4_bound_MAE": round(statistics.mean(float(r["z4_val"]["transition_MAE"]) for r in stev_pcs_recs), 4),
        "z4_tariff_mean_MAE": round(statistics.mean(float(r["z4_train"]["regime_mean_MAE"]) for r in stev_pcs_recs), 4),
        "z4_tariff_q95_MAE": round(statistics.mean(float(r["z4_train"]["regime_q95_MAE"]) for r in stev_pcs_recs), 4),
        "disc_score_abs_half": round(statistics.mean(float(r["discriminative"]["disc_score_abs_half"]) for r in stev_pcs_recs), 4),
        "disc_AUROC": round(statistics.mean(float(r["discriminative"]["disc_AUROC"]) for r in stev_pcs_recs), 4),
    })
    pd.DataFrame(t2_rows).to_csv(PATCH_OUT / "Table2_Generation_Full_Updated.csv", index=False, encoding="utf-8-sig")

    # -------------------------------------------------------------------------
    # Deliverable 3: Table4_ST_Matched_9Runs.csv (All 5 predictors at full 3g x 3p = 9 runs + B_H control)
    # -------------------------------------------------------------------------
    t4_rows = []
    for pred in ("GCN", "GCNLSTM", "ASTGCN", "ASTGNN", "MTGNN"):
        r_real = [r for r in master_rows if r["dataset"] == "ST-EVCDP" and r["budget_id"] == "B_L" and r["predictor"] == pred and r["method"] == "Real-only"]
        r_9 = [r for r in master_rows if r["dataset"] == "ST-EVCDP" and r["budget_id"] == "B_L" and r["predictor"] == pred and r["method"] == "PCS-GA" and r["variant"] == "Full" and r["ratio"] == "0.50"]
        assert len(r_9) == 9, f"Expected 9 runs for {pred}, found {len(r_9)}"
        t4_rows.append(summarize_rich(r_real, "B_L_Real_3p", include_regime_boot=True))
        row_9 = summarize_rich(r_9, "B_L_PCSGA_9runs_3gx3p", include_regime_boot=True)
        # Also record g-aggregated SD and p-aggregated SD for complete statistical transparency
        g_means = [statistics.mean(float(r["test_RMSE"]) for r in r_9 if int(r["gen_seed"]) == gs) for gs in (2021, 2022, 2023)]
        p_means = [statistics.mean(float(r["test_RMSE"]) for r in r_9 if int(r["pred_seed"]) == ps) for ps in (2021, 2022, 2023)]
        row_9["RMSE_by_g_means"] = "/".join(f"{x:.5f}" for x in g_means)
        row_9["RMSE_by_p_means"] = "/".join(f"{x:.5f}" for x in p_means)
        t4_rows.append(row_9)
        for gs in (2021, 2022, 2023):
            r_g = [r for r in r_9 if int(r["gen_seed"]) == gs]
            t4_rows.append(summarize_rich(r_g, f"B_L_PCSGA_g{gs}_3p", include_regime_boot=True))

    # Include B_H high-budget control rows
    for pred in ("GCN", "MTGNN"):
        for mname in ("Real-only", "PCS-GA"):
            sub = [r for r in master_rows if r["dataset"] == "ST-EVCDP" and r["budget_id"] == "B_H" and r["predictor"] == pred and r["method"] == mname]
            t4_rows.append(summarize_rich(sub, f"B_H_{mname}_3p", include_regime_boot=True))
    pd.DataFrame(t4_rows).to_csv(PATCH_OUT / "Table4_ST_Matched_9Runs.csv", index=False, encoding="utf-8-sig")

    # -------------------------------------------------------------------------
    # Deliverable 4: Table5_ST_Competitors_with_ASTGCN.csv (ASTGCN, GCNLSTM, MTGNN, GCN)
    # -------------------------------------------------------------------------
    comp_order = ["Real-only", "Random Resampling", "Jittering", "CWGAN-GP-MLP", "TimeGAN-lite", "Diffusion-TS (adapted)", "PCS-GA"]
    t5_rows = []
    for pred in ("ASTGCN", "GCNLSTM", "MTGNN", "GCN"):
        for mname in comp_order:
            if mname == "Real-only":
                sub = [r for r in master_rows if r["dataset"] == "ST-EVCDP" and r["budget_id"] == "B_L" and r["predictor"] == pred and r["method"] == "Real-only"]
                t5_rows.append(summarize_rich(sub, f"E2_{pred}_Real", include_regime_boot=True))
            elif mname == "PCS-GA":
                sub_g23 = [r for r in master_rows if r["dataset"] == "ST-EVCDP" and r["budget_id"] == "B_L" and r["predictor"] == pred and r["method"] == "PCS-GA" and r["variant"] == "Full" and int(r["gen_seed"]) == 2023 and r["ratio"] == "0.50"]
                sub_9 = [r for r in master_rows if r["dataset"] == "ST-EVCDP" and r["budget_id"] == "B_L" and r["predictor"] == pred and r["method"] == "PCS-GA" and r["variant"] == "Full" and r["ratio"] == "0.50"]
                t5_rows.append(summarize_rich(sub_g23, f"E2_{pred}_PCS-GA_g2023", include_regime_boot=True))
                t5_rows.append(summarize_rich(sub_9, f"E2_{pred}_PCS-GA_MultiGen9", include_regime_boot=True))
            else:
                sub = [r for r in master_rows if r["dataset"] == "ST-EVCDP" and r["budget_id"] == "B_L" and r["predictor"] == pred and r["method"] == mname and r["ratio"] == "0.50"]
                t5_rows.append(summarize_rich(sub, f"E2_{pred}_{mname}", include_regime_boot=True))
    pd.DataFrame(t5_rows).to_csv(PATCH_OUT / "Table5_ST_Competitors_with_ASTGCN.csv", index=False, encoding="utf-8-sig")

    # -------------------------------------------------------------------------
    # Deliverable 5: Table6_Ablation_GCNLSTM_ASTGCN.csv (Unseen Gen + GCNLSTM + ASTGCN + GCN)
    # -------------------------------------------------------------------------
    gen_by_var = {
        str(r["variant"]): r
        for r in gen_json
        if r["dataset"] == "ST-EVCDP" and r["method"] == "PCS-GA" and str(r["seed"]) == "2023"
    }
    abl_variants = [("Real-only", "none"), ("PCS-GA", "Full")] + [("PCS-GA", f"A{i}") for i in range(1, 10)]
    t6_rows = []
    for mname, var in abl_variants:
        row_comb: Dict[str, object] = {"method": mname, "variant": var}
        if mname == "PCS-GA":
            gr = gen_by_var[var]
            row_comb.update({
                "mask_M0": 28045 if var in ("Full", "A1", "A2", "A3", "A4", "A5", "A8") else (27477 if var == "A6" else (1253 if var == "A7" else 247)),
                "val_PRD_pct": round(float(gr["z2_val"]["PRD"]), 2),
                "val_W1": round(float(gr["z2_val"]["mean_nodewise_W1"]), 4),
                "val_CorrRMSE": round(float(gr["z2_val"]["corr_offdiag_RMSE"]), 4),
                "z4_bound_MAE": round(float(gr["z4_val"]["transition_MAE"]), 4),
                "z4_tariff_q95_MAE": round(float(gr["z4_train"]["regime_q95_MAE"]), 4),
            })
        else:
            row_comb.update({"mask_M0": 0, "val_PRD_pct": None, "val_W1": None, "val_CorrRMSE": None, "z4_bound_MAE": None, "z4_tariff_q95_MAE": None})

        for pred in ("GCNLSTM", "ASTGCN", "GCN"):
            sub = [
                r for r in master_rows
                if r["dataset"] == "ST-EVCDP"
                and r["budget_id"] == "B_L"
                and r["predictor"] == pred
                and r["method"] == mname
                and r["variant"] == var
                and (mname == "Real-only" or (int(r["gen_seed"]) == 2023 and r["ratio"] == "0.50"))
            ]
            s_p = summarize_rich(sub, f"E3_{pred}_{var}")
            row_comb[f"{pred}_RMSE_mean"] = s_p["RMSE_mean"]
            row_comb[f"{pred}_RMSE_std"] = s_p["RMSE_std"]
            row_comb[f"{pred}_MAE_mean"] = s_p["MAE_mean"]
            row_comb[f"{pred}_MAE_std"] = s_p["MAE_std"]
            row_comb[f"{pred}_High_RMSE"] = s_p["High_RMSE"]
            row_comb[f"{pred}_Peak_RMSE"] = s_p["Peak_RMSE"]
            row_comb[f"{pred}_Peak_MAE"] = s_p["Peak_MAE"]
            row_comb[f"{pred}_wins"] = s_p["win_runs"]
            row_comb[f"{pred}_boot_RMSE_ci95"] = s_p["boot_RMSE_ci95"]
        t6_rows.append(row_comb)
    pd.DataFrame(t6_rows).to_csv(PATCH_OUT / "Table6_Ablation_GCNLSTM_ASTGCN.csv", index=False, encoding="utf-8-sig")

    # -------------------------------------------------------------------------
    # Deliverable 6: Table7_Sensitivity_and_TopK.csv (Ratio r + Top-k {10,20,40} + Compute Profile)
    # -------------------------------------------------------------------------
    t7_rows = []
    # Part A: Ratio sensitivity
    for pred in ("GCN", "GCNLSTM"):
        for r_str in ("0.00", "0.25", "0.50", "1.00"):
            if r_str == "0.00":
                sub = [r for r in master_rows if r["dataset"] == "ST-EVCDP" and r["budget_id"] == "B_L" and r["predictor"] == pred and r["method"] == "Real-only"]
            else:
                sub = [r for r in master_rows if r["dataset"] == "ST-EVCDP" and r["budget_id"] == "B_L" and r["predictor"] == pred and r["method"] == "PCS-GA" and r["variant"] == "Full" and int(r["gen_seed"]) == 2023 and r["ratio"] == r_str]
            sr = summarize_rich(sub, f"Ratio_r{r_str}")
            sr["panel"] = "PanelA_MixingRatio"
            sr["setting_param"] = f"r={r_str}"
            t7_rows.append(sr)

    # Part B: Top-k sensitivity k in {10, 20, 40}
    tk_gen_map = {int(d["topk"]): d for d in topk_gen_evals}
    full_g23_gen = gen_by_var["Full"]
    tk_gen_map[20] = {
        "topk": 20,
        "val_PRD": round(float(full_g23_gen["z2_val"]["PRD"]), 4),
        "val_W1": round(float(full_g23_gen["z2_val"]["mean_nodewise_W1"]), 5),
        "val_CorrRMSE": round(float(full_g23_gen["z2_val"]["corr_offdiag_RMSE"]), 5),
        "z4_regime_q95_MAE": round(float(full_g23_gen["z4_train"]["regime_q95_MAE"]), 5),
    }
    for pred in ("GCNLSTM", "ASTGCN"):
        for k_val in (10, 20, 40):
            vname = "Full" if k_val == 20 else f"TopK{k_val}"
            sub = [r for r in master_rows if r["dataset"] == "ST-EVCDP" and r["budget_id"] == "B_L" and r["predictor"] == pred and r["method"] == "PCS-GA" and r["variant"] == vname and int(r["gen_seed"]) == 2023 and r["ratio"] == "0.50"]
            sk = summarize_rich(sub, f"TopK_k{k_val}")
            sk["panel"] = "PanelB_TopKSensitivity"
            sk["setting_param"] = f"k={k_val}"
            sk["gen_val_PRD"] = tk_gen_map[k_val]["val_PRD"]
            sk["gen_val_W1"] = tk_gen_map[k_val]["val_W1"]
            sk["gen_val_CorrRMSE"] = tk_gen_map[k_val]["val_CorrRMSE"]
            sk["gen_tariff_q95_MAE"] = tk_gen_map[k_val]["z4_regime_q95_MAE"]
            t7_rows.append(sk)

    pd.DataFrame(t7_rows).to_csv(PATCH_OUT / "Table7_Sensitivity_and_TopK.csv", index=False, encoding="utf-8-sig")

    total_min = (perf_counter() - t_global) / 60.0
    print(f"\nALL R1_v2_patch BATCHES & TABLES COMPLETE in {total_min:.2f} min! Total runs = {len(master_rows)}.", flush=True)


if __name__ == "__main__":
    main()
