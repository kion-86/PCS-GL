# -*- coding: utf-8 -*-
"""Stage 3 orchestrator: single-pass sealed 20% test evaluation, paired block bootstrap CIs, Z1 regimes, and all summary CSVs."""

from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

REPO_CODE = Path(__file__).resolve().parents[1]
if str(REPO_CODE) not in sys.path:
    sys.path.insert(0, str(REPO_CODE))

from pcsga_forecast_baselines_optimized_v6 import build_baseline
from pragmatic_r1.common import (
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
    forecast_metrics,
    regime_stratified_metrics,
    summarize_seed_group,
)


@torch.no_grad()
def _predict_test_set(
    ckpt_path: str,
    predictor_name: str,
    adj_phy: np.ndarray,
    test_x: torch.Tensor,
    test_p: torch.Tensor,
) -> np.ndarray:
    state = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    model = build_baseline(predictor_name, adj_phy.shape[0], SEQ_LEN, torch.from_numpy(adj_phy)).cuda().eval()
    model.load_state_dict(state["model"])
    chunks = []
    for i in range(0, len(test_x), 256):
        chunks.append(model(test_x[i:i + 256], test_p[i:i + 256]).float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def main() -> None:
    setup_cuda_dlls()
    ensure_output_dirs()

    stage2_manifest = RUNTIME_ROOT / "predictors" / "stage2_completed_manifest.json"
    if not stage2_manifest.is_file():
        raise FileNotFoundError("Stage 2 must complete before sealed test evaluation!")
    completed: List[Dict[str, object]] = json.loads(stage2_manifest.read_text(encoding="utf-8"))["completed"]

    # Load test splits strictly once here
    ds_bundle: Dict[str, Dict[str, object]] = {}
    for dname in ("ST-EVCDP", "UrbanEV"):
        ds = load_dataset_splits(dname, include_test=True)
        te_d, te_p = ds["test_demand"], ds["test_price"]
        nt = len(te_d) - SEG_LEN + 1
        it = np.arange(nt)[:, None] + np.arange(SEQ_LEN)
        tx = torch.from_numpy(np.ascontiguousarray(te_d[it].transpose(0, 2, 1))).cuda()
        tp = torch.from_numpy(np.ascontiguousarray(te_p[it].transpose(0, 2, 1))).cuda()
        ty = te_d[SEG_LEN - 1:].astype(np.float64)
        ds_bundle[dname] = {
            "ds": ds,
            "tx": tx,
            "tp": tp,
            "ty": ty,
            "q90_q95": ds["target_q90_q95"],
            "block_len": 288 if dname == "ST-EVCDP" else 24,
        }

    # Verify all checkpoints before evaluating any test sample
    for row in completed:
        if sha256_file(Path(str(row["checkpoint_path"]))) != row["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch prior to sealed evaluation: {row['job_id']}")

    preds_by_id: Dict[str, np.ndarray] = {}
    master_rows: List[Dict[str, object]] = []
    regimes_by_id: Dict[str, Dict[str, Dict[str, float]]] = {}

    for row in completed:
        jid = str(row["job_id"])
        dname = str(row["dataset"])
        b = ds_bundle[dname]
        pred_file = RUNTIME_ROOT / "predictions" / f"{jid}.npy"
        if pred_file.is_file():
            yhat = np.load(pred_file)
        else:
            yhat = _predict_test_set(str(row["checkpoint_path"]), str(row["predictor"]), b["ds"]["adj_phy"], b["tx"], b["tp"])
            np.save(pred_file, yhat.astype(np.float32))
        preds_by_id[jid] = yhat
        tm = forecast_metrics(yhat, b["ty"])
        rg = regime_stratified_metrics(yhat, b["ty"], b["q90_q95"])
        regimes_by_id[jid] = rg

        rec = {
            "job_id": jid,
            "sections": ";".join(row["sections"]),
            "dataset": dname,
            "budget_id": row["budget_id"],
            "max_steps": row["max_steps"],
            "predictor": row["predictor"],
            "method": row["method"],
            "variant": row["variant"],
            "gen_seed": row["gen_seed"],
            "ratio": row["ratio_str"],
            "pred_seed": row["pred_seed"],
            "best_val_step": row["best_val_step"],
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
        }
        master_rows.append(rec)

    master_df = pd.DataFrame(master_rows)
    master_df.to_csv(TABLES_ROOT / "tables" / "master_downstream_test_results.csv", index=False, encoding="utf-8-sig")

    # Map Real-only controls by (dataset, budget_id, predictor, pred_seed)
    real_ctrl: Dict[Tuple[str, str, str, int], Dict[str, object]] = {}
    for r in master_rows:
        if r["method"] == "Real-only":
            real_ctrl[(str(r["dataset"]), str(r["budget_id"]), str(r["predictor"]), int(r["pred_seed"]))] = r

    def summarize_group_with_ci(
        rows: List[Dict[str, object]],
        group_label: str,
    ) -> Dict[str, object]:
        dname = str(rows[0]["dataset"])
        bud = str(rows[0]["budget_id"])
        pred = str(rows[0]["predictor"])
        b_info = ds_bundle[dname]

        m_list = [{"RMSE": r["test_RMSE"], "MAE": r["test_MAE"], "R2": r["test_R2"]} for r in rows]
        desc = summarize_seed_group(m_list)
        val_rmse_mean = float(statistics.mean(float(r["val_RMSE"]) for r in rows))

        base = {
            "group": group_label,
            "dataset": dname,
            "budget_id": bud,
            "predictor": pred,
            "method": rows[0]["method"],
            "variant": rows[0]["variant"],
            "ratio": rows[0]["ratio"],
            "n_runs": len(rows),
            "val_RMSE_mean": round(val_rmse_mean, 5),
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
                "win_runs": f"0/{len(rows)}",
                "boot_RMSE_ci95_low": 0.0,
                "boot_RMSE_ci95_high": 0.0,
                "boot_prob_win": 0.5,
            })
            return base

        ctrl_rows = [real_ctrl[(dname, bud, pred, int(r["pred_seed"]))] for r in rows]
        d_rmses = [float(c["test_RMSE"]) - float(r["test_RMSE"]) for c, r in zip(ctrl_rows, rows)]
        d_maes = [float(c["test_MAE"]) - float(r["test_MAE"]) for c, r in zip(ctrl_rows, rows)]
        c_rmse_mean = float(statistics.mean(float(c["test_RMSE"]) for c in ctrl_rows))
        c_mae_mean = float(statistics.mean(float(c["test_MAE"]) for c in ctrl_rows))
        wins = sum(x > 0 for x in d_rmses)

        c_preds = [preds_by_id[str(c["job_id"])] for c in ctrl_rows]
        t_preds = [preds_by_id[str(r["job_id"])] for r in rows]
        ci_main = circular_block_bootstrap_ci(c_preds, t_preds, b_info["ty"], b_info["block_len"])
        ci_half = circular_block_bootstrap_ci(c_preds, t_preds, b_info["ty"], b_info["block_len"] // 2)
        ci_1p5 = circular_block_bootstrap_ci(c_preds, t_preds, b_info["ty"], (b_info["block_len"] * 3) // 2)

        base.update({
            "delta_RMSE": round(float(statistics.mean(d_rmses)), 5),
            "rel_RMSE_pct": round(100.0 * float(statistics.mean(d_rmses)) / c_rmse_mean, 2),
            "delta_MAE": round(float(statistics.mean(d_maes)), 5),
            "rel_MAE_pct": round(100.0 * float(statistics.mean(d_maes)) / c_mae_mean, 2),
            "win_runs": f"{wins}/{len(rows)}",
            "boot_RMSE_ci95_low": round(ci_main["delta_RMSE_ci95"][0], 5),
            "boot_RMSE_ci95_high": round(ci_main["delta_RMSE_ci95"][1], 5),
            "boot_MAE_ci95_low": round(ci_main["delta_MAE_ci95"][0], 5),
            "boot_MAE_ci95_high": round(ci_main["delta_MAE_ci95"][1], 5),
            "boot_prob_win": round(ci_main["prob_RMSE_improved"], 4),
            "boot_half_ci95": f"[{ci_half['delta_RMSE_ci95'][0]:.5f}, {ci_half['delta_RMSE_ci95'][1]:.5f}]",
            "boot_1p5_ci95": f"[{ci_1p5['delta_RMSE_ci95'][0]:.5f}, {ci_1p5['delta_RMSE_ci95'][1]:.5f}]",
        })
        return base

    # Build section-specific tables
    # E1: ST-EVCDP B_L across all 5 predictors (both g=2023 x 3p AND all multi-gen runs)
    e1_rows = []
    for pred in ("GCN", "GCNLSTM", "ASTGCN", "ASTGNN", "MTGNN"):
        r_real = [r for r in master_rows if r["dataset"] == "ST-EVCDP" and r["budget_id"] == "B_L" and r["predictor"] == pred and r["method"] == "Real-only"]
        r_g2023 = [r for r in master_rows if r["dataset"] == "ST-EVCDP" and r["budget_id"] == "B_L" and r["predictor"] == pred and r["method"] == "PCS-GA" and r["variant"] == "Full" and int(r["gen_seed"]) == 2023 and r["ratio"] == "0.50"]
        r_multig = [r for r in master_rows if r["dataset"] == "ST-EVCDP" and r["budget_id"] == "B_L" and r["predictor"] == pred and r["method"] == "PCS-GA" and r["variant"] == "Full" and r["ratio"] == "0.50"]
        e1_rows.append(summarize_group_with_ci(r_real, "E1_Real"))
        e1_rows.append(summarize_group_with_ci(r_g2023, "E1_PCSGA_g2023"))
        e1_rows.append(summarize_group_with_ci(r_multig, "E1_PCSGA_MultiGen"))
    pd.DataFrame(e1_rows).to_csv(TABLES_ROOT / "tables" / "E1_matched_budget_main.csv", index=False, encoding="utf-8-sig")

    # E1-H: High-budget 18,900-step control
    e1h_rows = []
    for pred in ("GCN", "MTGNN"):
        for mname in ("Real-only", "PCS-GA"):
            sub = [r for r in master_rows if "E1-H" in str(r["sections"]).split(";") and r["predictor"] == pred and r["method"] == mname]
            e1h_rows.append(summarize_group_with_ci(sub, f"E1H_{mname}"))
    pd.DataFrame(e1h_rows).to_csv(TABLES_ROOT / "tables" / "E1H_high_budget_control.csv", index=False, encoding="utf-8-sig")

    # E2: Competing augmentations on ST-EVCDP
    e2_order = ["Real-only", "Random Resampling", "Jittering", "CWGAN-GP-MLP", "TimeGAN-lite", "Diffusion-TS (adapted)", "PCS-GA"]
    e2_rows = []
    for pred in ("GCN", "GCNLSTM", "MTGNN"):
        for mname in e2_order:
            sub = [r for r in master_rows if "E2" in str(r["sections"]).split(";") and r["predictor"] == pred and r["method"] == mname]
            if mname == "PCS-GA":
                sub = [r for r in sub if r["variant"] == "Full" and int(r["gen_seed"]) == 2023 and r["ratio"] == "0.50"]
            e2_rows.append(summarize_group_with_ci(sub, f"E2_{mname}"))
    pd.DataFrame(e2_rows).to_csv(TABLES_ROOT / "tables" / "E2_competing_augmentations.csv", index=False, encoding="utf-8-sig")

    # E3: Component ablations A0..A9 + Real-only + 2x2 Price Factorial Decomposition
    e3_rows = []
    e3_variants = [("Real-only", "none"), ("PCS-GA", "Full")] + [("PCS-GA", f"A{i}") for i in range(1, 10)]
    for pred in ("GCN", "GCNLSTM"):
        for mname, var in e3_variants:
            sub = [r for r in master_rows if "E3" in str(r["sections"]).split(";") and r["predictor"] == pred and r["method"] == mname and r["variant"] == var and (mname == "Real-only" or (int(r["gen_seed"]) == 2023 and r["ratio"] == "0.50"))]
            e3_rows.append(summarize_group_with_ci(sub, f"E3_{mname}_{var}"))
    pd.DataFrame(e3_rows).to_csv(TABLES_ROOT / "tables" / "E3_component_ablations.csv", index=False, encoding="utf-8-sig")

    # E4: UrbanEV cross-dataset evaluation
    e4_order = ["Real-only", "Random Duplication", "Jittering", "CWGAN-GP-MLP", "TimeGAN-lite", "Diffusion-TS (adapted)", "PCS-GA"]
    e4_rows = []
    for pred in ("GCN", "GCNLSTM"):
        for mname in e4_order:
            sub = [r for r in master_rows if "E4" in str(r["sections"]).split(";") and r["predictor"] == pred and r["method"] == mname]
            e4_rows.append(summarize_group_with_ci(sub, f"E4_{mname}"))
    pd.DataFrame(e4_rows).to_csv(TABLES_ROOT / "tables" / "E4_urbanev_cross_dataset.csv", index=False, encoding="utf-8-sig")

    # E5: Ratio sensitivity
    e5_rows = []
    for pred in ("GCN", "GCNLSTM"):
        for r_str in ("0.00", "0.25", "0.50", "1.00"):
            if r_str == "0.00":
                sub = [r for r in master_rows if "E5" in str(r["sections"]).split(";") and r["predictor"] == pred and r["method"] == "Real-only"]
            else:
                sub = [r for r in master_rows if "E5" in str(r["sections"]).split(";") and r["predictor"] == pred and r["method"] == "PCS-GA" and r["variant"] == "Full" and int(r["gen_seed"]) == 2023 and r["ratio"] == r_str]
            e5_rows.append(summarize_group_with_ci(sub, f"E5_r{r_str}"))
    pd.DataFrame(e5_rows).to_csv(TABLES_ROOT / "tables" / "E5_ratio_sensitivity.csv", index=False, encoding="utf-8-sig")

    # Save complete structured summary JSON
    summary_payload = {
        "thresholds_q90_q95": {k: list(v["q90_q95"]) for k, v in ds_bundle.items()},
        "E1": e1_rows,
        "E1_H": e1h_rows,
        "E2": e2_rows,
        "E3": e3_rows,
        "E4": e4_rows,
        "E5": e5_rows,
    }
    save_json(TABLES_ROOT / "json" / "all_downstream_tables.json", summary_payload)
    print(f"Stage 3 complete! All publication tables saved under {TABLES_ROOT / 'tables'}", flush=True)


if __name__ == "__main__":
    main()
