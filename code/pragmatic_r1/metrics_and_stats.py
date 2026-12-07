# -*- coding: utf-8 -*-
"""Forecasting metrics, Z1 regime stratification, block bootstrap CIs, and Z2-Z4 generation diagnostics."""

from __future__ import annotations

import statistics
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


def forecast_metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    err = p - y
    ss_res = float(np.square(err).sum())
    ss_tot = float(np.square(y - y.mean()).sum())
    rmse = float(np.sqrt(ss_res / err.size))
    mae = float(np.abs(err).mean())
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def regime_stratified_metrics(
    pred: np.ndarray,
    truth: np.ndarray,
    q90_q95: Tuple[float, float],
) -> Dict[str, Dict[str, Optional[float]]]:
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    sq = np.square(p - y)
    ab = np.abs(p - y)
    q90, q95 = q90_q95
    masks = {
        "Routine": y <= q90,
        "High": (y > q90) & (y <= q95),
        "Peak": y > q95,
    }
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for name, m in masks.items():
        cnt = int(m.sum())
        if cnt == 0:
            out[name] = {"count": 0, "RMSE": None, "MAE": None}
        else:
            out[name] = {
                "count": cnt,
                "RMSE": float(np.sqrt(sq[m].mean())),
                "MAE": float(ab[m].mean()),
            }
    return out


def circular_block_bootstrap_ci(
    ctrl_preds: Sequence[np.ndarray],
    treat_preds: Sequence[np.ndarray],
    truth: np.ndarray,
    block_len: int,
    n_boot: int = 1000,
    seed: int = 2023,
) -> Dict[str, List[float]]:
    """Paired circular moving-block bootstrap 95% CI for (control - treatment) RMSE and MAE."""
    y = np.asarray(truth, dtype=np.float64)
    t_steps, n_nodes = y.shape
    denom = float(t_steps * n_nodes)

    c_sq = np.stack([np.square(np.asarray(p, dtype=np.float64) - y).sum(axis=1) for p in ctrl_preds], axis=1)
    t_sq = np.stack([np.square(np.asarray(p, dtype=np.float64) - y).sum(axis=1) for p in treat_preds], axis=1)
    c_ab = np.stack([np.abs(np.asarray(p, dtype=np.float64) - y).sum(axis=1) for p in ctrl_preds], axis=1)
    t_ab = np.stack([np.abs(np.asarray(p, dtype=np.float64) - y).sum(axis=1) for p in treat_preds], axis=1)

    rng = np.random.Generator(np.random.PCG64(seed))
    n_blocks = (t_steps + block_len - 1) // block_len
    weights = np.zeros((n_boot, t_steps), dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, t_steps, size=n_blocks)
        idx = (starts[:, None] + np.arange(block_len)[None, :]) % t_steps
        weights[b] = np.bincount(idx.ravel()[:t_steps], minlength=t_steps) / denom

    rmse_c = np.sqrt(weights @ c_sq)
    rmse_t = np.sqrt(weights @ t_sq)
    mae_c = weights @ c_ab
    mae_t = weights @ t_ab

    d_rmse = (rmse_c - rmse_t).mean(axis=1)
    d_mae = (mae_c - mae_t).mean(axis=1)
    return {
        "delta_RMSE_ci95": [float(x) for x in np.quantile(d_rmse, [0.025, 0.975])],
        "delta_MAE_ci95": [float(x) for x in np.quantile(d_mae, [0.025, 0.975])],
        "prob_RMSE_improved": float((d_rmse > 0).mean()),
    }


def summarize_seed_group(metrics_list: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, Optional[float]]]:
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for k in ("RMSE", "MAE", "R2"):
        vals = [float(m[k]) for m in metrics_list]
        out[k] = {
            "mean": float(statistics.mean(vals)),
            "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
            "n": len(vals),
        }
    return out


# ---------------------------------------------------------------------------
# Generation quality diagnostics: Z2 (fidelity/distribution), Z3 (novelty), Z4 (regime/boundary)
# ---------------------------------------------------------------------------
def _nodewise_w1(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(np.sort(a, axis=0) - np.sort(b, axis=0)).mean(axis=0)


def _corr_matrix(x: np.ndarray) -> np.ndarray:
    z = x - x.mean(axis=0, keepdims=True)
    z = z / np.linalg.norm(z, axis=0, keepdims=True).clip(min=1e-12)
    return z.T @ z


def _acf_lag(x: np.ndarray, lag: int) -> np.ndarray:
    y = x.astype(np.float64) - x.mean(axis=-1, keepdims=True)
    num = (y[..., :-lag] * y[..., lag:]).sum(axis=-1)
    den = np.square(y).sum(axis=-1).clip(min=1e-12)
    return num / den


def compute_z2_fidelity(real_seg: np.ndarray, syn_seg: np.ndarray, raw_outside: float = 0.0) -> Dict[str, float]:
    """Compute paired and distributional fidelity metrics on [M, N, S] arrays."""
    r = np.asarray(real_seg, dtype=np.float64)
    s = np.asarray(syn_seg, dtype=np.float64)
    ra = r.transpose(0, 2, 1).reshape(-1, r.shape[1])
    sa = s.transpose(0, 2, 1).reshape(-1, s.shape[1])
    res = ra - sa
    energy = float(np.square(ra).sum())
    rmse = float(np.sqrt(np.square(res).mean()))
    mae = float(np.abs(res).mean())
    prd = float(100.0 * np.sqrt(np.square(res).sum() / max(energy, 1e-12)))
    rav, sav = ra.ravel(), sa.ravel()
    corr = float(np.corrcoef(rav, sav)[0, 1]) if rav.std() > 1e-12 and sav.std() > 1e-12 else 0.0

    w1_nodes = _nodewise_w1(ra, sa)
    tri = np.triu_indices(ra.shape[1], 1)
    corr_rmse = float(np.sqrt(np.square((_corr_matrix(ra) - _corr_matrix(sa))[tri]).mean()))
    acf1 = float(np.abs(_acf_lag(r, 1) - _acf_lag(s, 1)).mean())
    acf12 = float(np.mean([np.abs(_acf_lag(r, k) - _acf_lag(s, k)).mean() for k in range(1, 13)]))

    return {
        "PRD": prd,
        "paired_RMSE": rmse,
        "paired_MAE": mae,
        "paired_Corr": corr,
        "mean_nodewise_W1": float(w1_nodes.mean()),
        "corr_offdiag_RMSE": corr_rmse,
        "ACF_lag1_err": acf1,
        "ACF_lags1_12_err": acf12,
        "range_violation": float(raw_outside),
    }


def compute_z3_novelty(train_series: np.ndarray, query_seg: np.ndarray, seg_len: int = 24) -> Dict[str, object]:
    """Nearest-neighbor distance from query [M, N, S] windows to all sliding training windows."""
    ref_win = np.lib.stride_tricks.sliding_window_view(train_series, seg_len, axis=0)  # [M_ref, N, S]
    q = np.asarray(query_seg, dtype=np.float64).reshape(len(query_seg), -1)
    q_norm = np.square(q).sum(axis=1)
    best_d2 = np.full(len(q), np.inf, dtype=np.float64)
    best_idx = np.zeros(len(q), dtype=np.int64)

    for left in range(0, len(ref_win), 256):
        chunk = ref_win[left:left + 256].reshape(-1, q.shape[1]).astype(np.float64)
        d2 = np.square(chunk).sum(axis=1)[None, :] + q_norm[:, None] - 2.0 * (q @ chunk.T)
        loc = d2.argmin(axis=1)
        val = d2[np.arange(len(q)), loc]
        imp = val < best_d2
        best_d2[imp] = val[imp]
        best_idx[imp] = left + loc[imp]

    dist = np.sqrt(np.maximum(best_d2, 0.0) / q.shape[1])
    exact = np.mean([np.array_equal(query_seg[i], ref_win[best_idx[i]]) for i in range(len(query_seg))])
    qs = [float(x) for x in np.quantile(dist, [0.0, 0.05, 0.50, 0.95, 1.0])]
    return {
        "exact_dup_rate": float(exact),
        "near_dup_rate_1e4": float((dist <= 1e-4).mean()),
        "nn_rmse_min": qs[0],
        "nn_rmse_p05": qs[1],
        "nn_rmse_median": qs[2],
        "nn_rmse_p95": qs[3],
        "nn_rmse_max": qs[4],
    }


def compute_z4_boundary_and_regime(
    real_seg: np.ndarray,
    syn_seg: np.ndarray,
    preceding_step: np.ndarray,
    price_seg: np.ndarray,
    price_terciles: Tuple[float, float],
) -> Dict[str, object]:
    """Boundary step-0 transition error and TOU price-tier demand consistency."""
    r = np.asarray(real_seg, dtype=np.float64)
    s = np.asarray(syn_seg, dtype=np.float64)
    prev = np.asarray(preceding_step, dtype=np.float64)
    p = np.asarray(price_seg, dtype=np.float64)

    dr0 = r[:, :, 0] - prev
    ds0 = s[:, :, 0] - prev
    trans_mae = float(np.abs(dr0 - ds0).mean())
    trans_w1 = float(_nodewise_w1(dr0, ds0).mean())

    q1, q2 = price_terciles
    masks = [
        ("Valley", p <= q1),
        ("Flat", (p > q1) & (p <= q2)),
        ("Peak", p > q2),
    ]
    tiers: Dict[str, Dict[str, Optional[float]]] = {}
    mean_errs: List[float] = []
    q95_errs: List[float] = []
    for name, m in masks:
        cnt = int(m.sum())
        if cnt < 10:
            tiers[name] = {"count": cnt, "real_mean": None, "syn_mean": None, "mean_abs_err": None, "q95_abs_err": None}
            continue
        rm, sm = float(r[m].mean()), float(s[m].mean())
        rq, sq = float(np.quantile(r[m], 0.95)), float(np.quantile(s[m], 0.95))
        me, qe = abs(rm - sm), abs(rq - sq)
        mean_errs.append(me)
        q95_errs.append(qe)
        tiers[name] = {
            "count": cnt,
            "real_mean": rm,
            "syn_mean": sm,
            "mean_abs_err": me,
            "real_q95": rq,
            "syn_q95": sq,
            "q95_abs_err": qe,
        }
    return {
        "transition_MAE": trans_mae,
        "transition_W1": trans_w1,
        "regime_mean_MAE": float(np.mean(mean_errs)) if mean_errs else 0.0,
        "regime_q95_MAE": float(np.mean(q95_errs)) if q95_errs else 0.0,
        "tiers": tiers,
    }


class _GRUDiscriminator(nn.Module):
    def __init__(self, n_nodes: int, hidden: int = 16):
        super().__init__()
        self.gru = nn.GRU(n_nodes, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


def compute_discriminative_score(
    train_real: np.ndarray,
    train_syn: np.ndarray,
    eval_real: np.ndarray,
    eval_syn: np.ndarray,
    seed: int = 2023,
    device: str = "cuda",
) -> Dict[str, float]:
    """Post-hoc GRU classifier trained on train windows, evaluated on unseen val windows."""
    torch.manual_seed(seed)
    if torch.cuda.is_available() and device == "cuda":
        torch.cuda.manual_seed_all(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    x_tr = torch.from_numpy(np.concatenate([train_real, train_syn], axis=0).transpose(0, 2, 1)).float().to(dev)
    y_tr = torch.cat([torch.zeros(len(train_real)), torch.ones(len(train_syn))]).float().to(dev)

    clf = _GRUDiscriminator(train_real.shape[1], hidden=16).to(dev)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    gen = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(10):
        perm = torch.randperm(len(x_tr), generator=gen, device=dev)
        for idx in perm.split(16):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(clf(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()

    clf.eval()
    with torch.no_grad():
        x_ev = torch.from_numpy(np.concatenate([eval_real, eval_syn], axis=0).transpose(0, 2, 1)).float().to(dev)
        logits = clf(x_ev).cpu().numpy()
    s_real = logits[:len(eval_real)]
    s_syn = logits[len(eval_real):]
    pair = s_syn[:, None] - s_real[None, :]
    auroc = float((pair > 0).mean() + 0.5 * (pair == 0).mean())
    acc = float(0.5 * ((s_real < 0).mean() + (s_syn >= 0).mean()))
    return {
        "disc_score_abs_half": float(abs(acc - 0.5)),
        "disc_balanced_acc": acc,
        "disc_AUROC": auroc,
    }
