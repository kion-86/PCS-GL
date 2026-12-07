# -*- coding: utf-8 -*-
"""Stage 2 orchestrator: train all deduplicated matched-budget downstream predictors (val-only selection, test untouched)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_CODE = Path(__file__).resolve().parents[1]
if str(REPO_CODE) not in sys.path:
    sys.path.insert(0, str(REPO_CODE))

from pcsga_forecast_baselines_optimized_v6 import build_baseline
from pragmatic_r1.common import (
    BUDGETS,
    RUNTIME_ROOT,
    SEG_LEN,
    SEQ_LEN,
    ensure_output_dirs,
    load_dataset_splits,
    save_json,
    setup_cuda_dlls,
    sha256_file,
)
from pragmatic_r1.metrics_and_stats import forecast_metrics


RATIO_BATCH_AUG = {
    "0.00": 0,
    "0.25": 8,
    "0.50": 16,
    "0.75": 24,
    "1.00": 32,
}


def build_experiment_queue() -> List[Dict[str, object]]:
    """Construct deduplicated downstream predictor queue covering E1, E1-H, E2, E3, E4, E5."""
    jobs_by_id: Dict[str, Dict[str, object]] = {}

    def add_job(
        section: str,
        dataset: str,
        budget_id: str,
        predictor: str,
        method: str,
        variant: str,
        gen_seed: int,
        ratio_str: str,
        pred_seed: int,
    ) -> None:
        if method == "Real-only":
            aug_id = "Real-only"
            ratio_str = "0.00"
            gen_seed = 0
            variant = "none"
        else:
            aug_id = f"{method}_{variant}_g{gen_seed}"
        raw_id = f"{dataset}__{budget_id}__{predictor}__{aug_id}__r{ratio_str}__p{pred_seed}"
        job_id = raw_id.replace(" ", "_").replace("(", "").replace(")", "").replace(":", "_")
        if job_id not in jobs_by_id:
            jobs_by_id[job_id] = {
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
        else:
            if section not in jobs_by_id[job_id]["sections"]:
                jobs_by_id[job_id]["sections"].append(section)

    # E1: ST-EVCDP matched B_L across all 5 predictors
    # Full 3g x 3p factorial on GCN; g=2023 x 3p + independent (2021,2021),(2022,2022) on GCNLSTM, ASTGCN, ASTGNN, MTGNN
    for p_seed in (2021, 2022, 2023):
        add_job("E1", "ST-EVCDP", "B_L", "GCN", "Real-only", "none", 0, "0.00", p_seed)
        for g_seed in (2021, 2022, 2023):
            add_job("E1", "ST-EVCDP", "B_L", "GCN", "PCS-GA", "Full", g_seed, "0.50", p_seed)

    for pred in ("GCNLSTM", "ASTGCN", "ASTGNN", "MTGNN"):
        for p_seed in (2021, 2022, 2023):
            add_job("E1", "ST-EVCDP", "B_L", pred, "Real-only", "none", 0, "0.00", p_seed)
            add_job("E1", "ST-EVCDP", "B_L", pred, "PCS-GA", "Full", 2023, "0.50", p_seed)
        add_job("E1", "ST-EVCDP", "B_L", pred, "PCS-GA", "Full", 2021, "0.50", 2021)
        add_job("E1", "ST-EVCDP", "B_L", pred, "PCS-GA", "Full", 2022, "0.50", 2022)

    # E1-H: High-budget 18,900-step control on GCN and MTGNN
    for pred in ("GCN", "MTGNN"):
        for p_seed in (2021, 2022, 2023):
            add_job("E1-H", "ST-EVCDP", "B_H", pred, "Real-only", "none", 0, "0.00", p_seed)
            add_job("E1-H", "ST-EVCDP", "B_H", pred, "PCS-GA", "Full", 2023, "0.50", p_seed)

    # E2: Competing augmentations on ST-EVCDP (GCN, GCNLSTM, MTGNN x 3 seeds)
    e2_methods = [
        ("Real-only", "none"),
        ("Random Resampling", "with-replacement"),
        ("Jittering", "gaussian-train-increment-rms"),
        ("CWGAN-GP-MLP", "aligned-price-24-step"),
        ("TimeGAN-lite", "aligned-price-24-step"),
        ("Diffusion-TS (adapted)", "history-price-position"),
        ("PCS-GA", "Full"),
    ]
    for pred in ("GCN", "GCNLSTM", "MTGNN"):
        for mname, var in e2_methods:
            for p_seed in (2021, 2022, 2023):
                add_job("E2", "ST-EVCDP", "B_L", pred, mname, var, 2023, "0.50", p_seed)

    # E3: 10-Variant Fine-grained Ablations A0(Full) + A1..A9 + Real-only on GCN & GCNLSTM
    for pred in ("GCN", "GCNLSTM"):
        for p_seed in (2021, 2022, 2023):
            add_job("E3", "ST-EVCDP", "B_L", pred, "Real-only", "none", 0, "0.00", p_seed)
            add_job("E3", "ST-EVCDP", "B_L", pred, "PCS-GA", "Full", 2023, "0.50", p_seed)
            for var in ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9"):
                add_job("E3", "ST-EVCDP", "B_L", pred, "PCS-GA", var, 2023, "0.50", p_seed)

    # E4: Cross-dataset UrbanEV (GCN & GCNLSTM x 3 seeds across all 7 methods)
    e4_methods = [
        ("Real-only", "none"),
        ("Random Duplication", "with-replacement"),
        ("Jittering", "gaussian-train-increment-rms"),
        ("CWGAN-GP-MLP", "aligned-price-24-step"),
        ("TimeGAN-lite", "aligned-price-24-step"),
        ("Diffusion-TS (adapted)", "history-price-position"),
        ("PCS-GA", "Full"),
    ]
    for pred in ("GCN", "GCNLSTM"):
        for mname, var in e4_methods:
            for p_seed in (2021, 2022, 2023):
                add_job("E4", "UrbanEV", "B_L", pred, mname, var, 2020, "0.50", p_seed)

    # E5: Ratio sensitivity on ST-EVCDP (GCN & GCNLSTM x 3 seeds across 0%, 25%, 50%, 100%)
    for pred in ("GCN", "GCNLSTM"):
        for p_seed in (2021, 2022, 2023):
            add_job("E5", "ST-EVCDP", "B_L", pred, "Real-only", "none", 0, "0.00", p_seed)
            for r_str in ("0.25", "0.50", "1.00"):
                add_job("E5", "ST-EVCDP", "B_L", pred, "PCS-GA", "Full", 2023, r_str, p_seed)

    # Order fast jobs first while grouping by dataset to maximize GPU cache reuse
    ordered = sorted(
        jobs_by_id.values(),
        key=lambda j: (
            0 if j["dataset"] == "UrbanEV" else 1,
            {"GCN": 0, "GCNLSTM": 1, "ASTGCN": 2, "MTGNN": 3, "ASTGNN": 4}[str(j["predictor"])],
            int(j["max_steps"]),
            str(j["job_id"]),
        ),
    )
    return ordered


def _prepare_dataset_gpu_tensors(ds: Dict[str, object]) -> Dict[str, object]:
    tr_d, tr_p = ds["train_demand"], ds["train_price"]
    va_d, va_p = ds["val_demand"], ds["val_price"]

    nr = len(tr_d) - SEG_LEN + 1
    ir = np.arange(nr)[:, None] + np.arange(SEQ_LEN)
    real_t = (
        torch.from_numpy(np.ascontiguousarray(tr_d[ir].transpose(0, 2, 1))).cuda(),
        torch.from_numpy(np.ascontiguousarray(tr_p[ir].transpose(0, 2, 1))).cuda(),
        torch.from_numpy(np.ascontiguousarray(tr_d[SEG_LEN - 1:])).cuda(),
    )

    nv = len(va_d) - SEG_LEN + 1
    iv = np.arange(nv)[:, None] + np.arange(SEQ_LEN)
    val_t = (
        torch.from_numpy(np.ascontiguousarray(va_d[iv].transpose(0, 2, 1))).cuda(),
        torch.from_numpy(np.ascontiguousarray(va_p[iv].transpose(0, 2, 1))).cuda(),
        va_d[SEG_LEN - 1:].astype(np.float64),
    )
    return {"real_t": real_t, "val_t": val_t, "adj_phy": ds["adj_phy"], "train_d": tr_d, "train_p": tr_p}


def _load_aug_tensors(
    asset: Dict[str, object],
    tr_d: np.ndarray,
    tr_p: np.ndarray,
    ratio_str: str,
    subset_seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    starts = np.load(asset["starts_path"])
    m_total = len(starts)
    ratio = float(ratio_str)
    if ratio < 1.0:
        use_m = int(round(m_total * ratio))
        sel = np.sort(np.random.Generator(np.random.PCG64(subset_seed)).choice(m_total, size=use_m, replace=False))
    else:
        sel = np.arange(m_total, dtype=np.int64)

    s_sel = starts[sel]
    idx_h = s_sel[:, None] + np.arange(SEQ_LEN)
    xp = torch.from_numpy(np.ascontiguousarray(tr_p[idx_h].transpose(0, 2, 1))).cuda()

    if asset["generated_path"] == "NA":
        xd = torch.from_numpy(np.ascontiguousarray(tr_d[idx_h].transpose(0, 2, 1))).cuda()
        yd = torch.from_numpy(np.ascontiguousarray(tr_d[s_sel + SEG_LEN - 1])).cuda()
    else:
        arr = np.load(asset["generated_path"], mmap_mode="r")
        sub = np.clip(np.array(arr[sel], dtype=np.float32, copy=True), 0.0, 1.0)
        xd = torch.from_numpy(np.ascontiguousarray(sub[:, :, :SEQ_LEN])).cuda()
        yd = torch.from_numpy(np.ascontiguousarray(sub[:, :, SEG_LEN - 1])).cuda()
    return xd, xp, yd


@torch.no_grad()
def _eval_val(model: torch.nn.Module, val_t: Tuple[torch.Tensor, torch.Tensor, np.ndarray], use_fp16: bool) -> Dict[str, float]:
    model.eval()
    vx, vp, vy = val_t
    chunks = []
    for i in range(0, len(vx), 256):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
            chunks.append(model(vx[i:i + 256], vp[i:i + 256]).float().cpu().numpy())
    pred = np.concatenate(chunks, axis=0)
    return forecast_metrics(pred, vy)


def run_single_predictor_job(
    job: Dict[str, object],
    gpu_ds: Dict[str, object],
    aug_t: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Dict[str, object]:
    out_dir = RUNTIME_ROOT / "predictors" / str(job["job_id"])
    meta_file = out_dir / "meta.json"
    ckpt_file = out_dir / "best_val.pt"
    if meta_file.is_file() and ckpt_file.is_file():
        return json.loads(meta_file.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    mname = str(job["predictor"])
    p_seed = int(job["pred_seed"])
    max_steps = int(job["max_steps"])
    ratio_str = str(job["ratio_str"])
    b_aug = RATIO_BATCH_AUG[ratio_str] if aug_t is not None else 0
    b_real = 64 - b_aug
    mixed_cutoff = int(0.75 * max_steps)
    eval_every = 250 if job["dataset"] == "ST-EVCDP" else 200
    eval_start = int(0.45 * max_steps)

    xr, pr, yr = gpu_ds["real_t"]
    val_t = gpu_ds["val_t"]
    adj_phy = gpu_ds["adj_phy"]
    n_real = len(xr)
    use_fp16 = mname != "GCN"

    torch.manual_seed(p_seed)
    torch.cuda.manual_seed_all(p_seed)
    model = build_baseline(mname, adj_phy.shape[0], SEQ_LEN, torch.from_numpy(adj_phy)).cuda()
    param_count = sum(p.numel() for p in model.parameters())
    try:
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5, fused=True)
    except Exception:
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    g_real = torch.Generator(device="cuda").manual_seed(p_seed)
    g_aug = torch.Generator(device="cuda").manual_seed(p_seed + 10007)
    perm_r = torch.randperm(n_real, generator=g_real, device="cuda")
    cur_r = 0
    if aug_t is not None and b_aug > 0:
        xa, pa, ya = aug_t
        n_aug = len(xa)
        perm_a = torch.randperm(n_aug, generator=g_aug, device="cuda")
        cur_a = 0

    best_val_metrics: Optional[Dict[str, float]] = None
    best_step = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    real_exposures = 0
    aug_exposures = 0

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()

    for step in range(1, max_steps + 1):
        model.train()
        if aug_t is None or b_aug == 0 or step > mixed_cutoff:
            if cur_r + 64 > n_real:
                perm_r = torch.randperm(n_real, generator=g_real, device="cuda")
                cur_r = 0
            br = perm_r[cur_r:cur_r + 64]
            cur_r += 64
            real_exposures += 64
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                pred = model(xr[br], pr[br])
                loss = F.mse_loss(pred.float(), yr[br])
        else:
            if cur_r + b_real > n_real:
                perm_r = torch.randperm(n_real, generator=g_real, device="cuda")
                cur_r = 0
            if cur_a + b_aug > n_aug:
                perm_a = torch.randperm(n_aug, generator=g_aug, device="cuda")
                cur_a = 0
            br = perm_r[cur_r:cur_r + b_real]
            ba = perm_a[cur_a:cur_a + b_aug]
            cur_r += b_real
            cur_a += b_aug
            real_exposures += b_real
            aug_exposures += b_aug

            xb = torch.cat([xr[br], xa[ba]], dim=0)
            pb = torch.cat([pr[br], pa[ba]], dim=0)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                out = model(xb, pb).float()
                lr_mse = F.mse_loss(out[:b_real], yr[br])
                la_mse = F.mse_loss(out[b_real:], ya[ba])
                loss = (b_real * lr_mse + b_aug * la_mse) / 64.0

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, foreach=True)
        scaler.step(opt)
        scaler.update()

        if (step >= eval_start and step % eval_every == 0) or step == max_steps:
            vm = _eval_val(model, val_t, use_fp16)
            if best_val_metrics is None or vm["RMSE"] < best_val_metrics["RMSE"]:
                best_val_metrics = vm
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    torch.cuda.synchronize()
    train_sec = perf_counter() - t0
    peak_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    assert best_state is not None and best_val_metrics is not None

    torch.save({"model": best_state, "best_step": best_step, "val_metrics": best_val_metrics}, ckpt_file)
    meta = {
        **job,
        "parameter_count": int(param_count),
        "best_val_step": best_step,
        "val_RMSE": best_val_metrics["RMSE"],
        "val_MAE": best_val_metrics["MAE"],
        "val_R2": best_val_metrics["R2"],
        "real_exposures": real_exposures,
        "aug_exposures": aug_exposures,
        "train_seconds": train_sec,
        "peak_vram_mib": peak_mib,
        "checkpoint_path": str(ckpt_file),
        "checkpoint_sha256": sha256_file(ckpt_file),
    }
    save_json(meta_file, meta)
    return meta


def main() -> None:
    setup_cuda_dlls()
    ensure_output_dirs()
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    manifest_path = RUNTIME_ROOT / "generators" / "all_assets_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Run run_stage1_generators.py before run_stage2_predictors.py")
    assets = json.loads(manifest_path.read_text(encoding="utf-8"))["assets"]
    asset_lookup = {
        (str(a["dataset"]), str(a["method"]), str(a["variant"]), int(a["seed"])): a
        for a in assets
    }

    queue = build_experiment_queue()
    save_json(RUNTIME_ROOT / "predictors" / "stage2_queue.json", {"total_jobs": len(queue), "jobs": queue})
    print(f"Stage 2 deduplicated queue initialized: {len(queue)} unique predictor jobs.", flush=True)

    gpu_datasets: Dict[str, Dict[str, object]] = {}
    aug_cache: Dict[Tuple[str, str, str, int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    results: List[Dict[str, object]] = []
    t0 = perf_counter()

    for idx, job in enumerate(queue, start=1):
        dname = str(job["dataset"])
        if dname not in gpu_datasets:
            ds = load_dataset_splits(dname, include_test=False)
            gpu_datasets[dname] = _prepare_dataset_gpu_tensors(ds)

        gds = gpu_datasets[dname]
        if job["method"] == "Real-only":
            aug_t = None
        else:
            akey = (dname, str(job["method"]), str(job["variant"]), int(job["gen_seed"]))
            asset = asset_lookup[akey]
            ckey = (*akey, str(job["ratio_str"]))
            if ckey not in aug_cache:
                subset_seed = 2020 if dname == "UrbanEV" else 2023
                aug_cache[ckey] = _load_aug_tensors(asset, gds["train_d"], gds["train_p"], str(job["ratio_str"]), subset_seed)
            aug_t = aug_cache[ckey]

        meta = run_single_predictor_job(job, gds, aug_t)
        results.append(meta)
        elapsed_m = (perf_counter() - t0) / 60.0
        print(
            f"[{idx:3d}/{len(queue)}] {dname:8s} | {str(job['budget_id']):3s} | {str(job['predictor']):7s} "
            f"| {str(job['method']):22s} ({str(job['variant']):8s} g={job['gen_seed']} r={job['ratio_str']}) "
            f"| s={job['pred_seed']} | val_RMSE={meta['val_RMSE']:.5f} (step {meta['best_val_step']}) | {elapsed_m:.1f}m",
            flush=True,
        )

    save_json(RUNTIME_ROOT / "predictors" / "stage2_completed_manifest.json", {"completed": results})
    print(f"Stage 2 complete: all {len(results)} jobs verified on validation split.", flush=True)


if __name__ == "__main__":
    main()
