# -*- coding: utf-8 -*-
"""Standalone script to generate the 3-panel Figure 4 (fig04.pdf) for PCS-GL (Expert Systems R1).
Only the two PCS-GA annotations in panel (b) are updated per the v4 revision alignment:
  1) Blue arrow  -> 'Best Gen.\\n(1.42% lower, 3/3)'
  2) Orange arrow -> 'Lowest Aug. RMSE\\n(on par w/ Real)'
All layout, data points, error bars, axes, colors, and panels (a) & (c) remain unchanged.
"""

from __future__ import annotations

import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_fig04() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.size": 8.5,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.5,
        "legend.fontsize": 7.4,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.95), dpi=300)
    fig.subplots_adjust(wspace=0.29, left=0.055, right=0.988, top=0.84, bottom=0.21)

    # -------------------------------------------------------------------------
    # Panel (a): Unseen Spatial-Correlation Fidelity (UNCHANGED)
    # -------------------------------------------------------------------------
    ax = axes[0]
    models_a = ["CWGAN-GP", "TimeGAN-lite", "Diffusion-TS", "PCS-GA"]
    corr_stev = [0.3152, 0.4591, 0.2946, 0.0712]
    corr_urb = [0.3082, 0.4693, 0.3451, 0.1768]
    x = np.arange(len(models_a))
    w = 0.35
    b1 = ax.bar(
        x - w / 2, corr_stev, width=w, color="#4C78A8",
        edgecolor="black", linewidth=0.5, label="ST-EVCDP (Val CorrRMSE)"
    )
    b2 = ax.bar(
        x + w / 2, corr_urb, width=w, color="#F58518",
        edgecolor="black", linewidth=0.5, label="UrbanEV (Val CorrRMSE)"
    )
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.010, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(models_a, rotation=15, ha="right")
    ax.set_ylabel("Out-of-Sample CorrRMSE $\\downarrow$")
    ax.set_ylim(0, 0.56)
    ax.set_title("(a) Unseen Spatial-Correlation Fidelity", fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # -------------------------------------------------------------------------
    # Panel (b): UrbanEV Matched-Budget Forecasting (ONLY 2 annotations updated)
    # -------------------------------------------------------------------------
    ax = axes[1]
    methods_b = ["Real-only", "Rand. Dup.", "CWGAN-GP", "TimeGAN", "Diffusion-TS", "PCS-GA"]
    gcn_rmse = [12.466, 12.411, 12.429, 12.353, 12.356, 12.289]
    gcn_sd = [0.014, 0.104, 0.056, 0.127, 0.142, 0.052]
    gl_rmse = [11.465, 11.639, 11.621, 11.576, 11.516, 11.503]
    gl_sd = [0.201, 0.204, 0.383, 0.028, 0.123, 0.019]
    xb = np.arange(len(methods_b))
    ax.errorbar(
        xb - 0.07, gcn_rmse, yerr=gcn_sd, fmt="o-", color="#2B5C8F",
        capsize=3, linewidth=1.3, markersize=5, label="GCN (4,800 steps)"
    )
    ax.errorbar(
        xb + 0.07, gl_rmse, yerr=gl_sd, fmt="s--", color="#D95F02",
        capsize=3, linewidth=1.3, markersize=5, label="GCNLSTM (4,800 steps)"
    )
    ax.annotate(
        "Best Gen.\n(1.42% lower, 3/3)",
        xy=(5 - 0.07, 12.289),
        xytext=(3.95, 11.98),
        ha="center",
        arrowprops=dict(arrowstyle="->", lw=0.8, color="#2B5C8F"),
        fontsize=7.2,
        color="#2B5C8F",
        fontweight="bold",
    )
    ax.annotate(
        "Lowest Aug. RMSE\n(on par w/ Real)",
        xy=(5 + 0.07, 11.503),
        xytext=(3.85, 11.12),
        ha="center",
        arrowprops=dict(arrowstyle="->", lw=0.8, color="#D95F02"),
        fontsize=7.2,
        color="#D95F02",
        fontweight="bold",
    )
    ax.set_xticks(xb)
    ax.set_xticklabels(methods_b, rotation=18, ha="right")
    ax.set_ylabel("Test RMSE ($\\times 10^{-2}$) $\\downarrow$")
    ax.set_ylim(10.95, 12.75)
    ax.set_title("(b) UrbanEV Matched-Budget Forecasting", fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="center left", frameon=True, framealpha=0.92)

    # -------------------------------------------------------------------------
    # Panel (c): Regime-Stratified Tail Forecasting Gains (UNCHANGED)
    # -------------------------------------------------------------------------
    ax = axes[2]
    groups_c = ["ASTGCN (9 runs)\n(ST-EVCDP $B_L$)", "MTGNN (3 runs)\n(ST-EVCDP $B_H$)", "GCN (3 runs)\n(UrbanEV $B_L$)"]
    rout_imp = [-1.09, -3.62, +1.83]
    high_imp = [+5.73, +2.84, +0.31]
    peak_rmse_imp = [+4.15, +3.52, +0.59]
    peak_mae_imp = [+9.83, +5.71, +0.55]
    xc = np.arange(len(groups_c))
    wc = 0.19
    r1 = ax.bar(xc - 1.5 * wc, rout_imp, width=wc, color="#9ECAE1", edgecolor="black", linewidth=0.5, label="Routine RMSE ($\\leq q_{90}$)")
    r2 = ax.bar(xc - 0.5 * wc, high_imp, width=wc, color="#4292C6", edgecolor="black", linewidth=0.5, label="High RMSE ($q_{90}$–$q_{95}$)")
    r3 = ax.bar(xc + 0.5 * wc, peak_rmse_imp, width=wc, color="#2171B5", edgecolor="black", linewidth=0.5, label="Peak RMSE ($> q_{95}$)")
    r4 = ax.bar(xc + 1.5 * wc, peak_mae_imp, width=wc, color="#084594", edgecolor="black", linewidth=0.5, label="Peak MAE ($> q_{95}$)")
    ax.axhline(0.0, color="black", linewidth=0.8)
    for bi, bars in enumerate([r1, r2, r3, r4]):
        for gi, bar in enumerate(bars):
            v = bar.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.25 if v >= 0 else -0.32
            if gi == 2 and bi in (1, 3):
                off += 0.58
            ax.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.1f}%", ha="center", va=va, fontsize=6.2)
    ax.set_xticks(xc)
    ax.set_xticklabels(groups_c)
    ax.set_ylabel("Relative Error Reduction vs. Real-Only (%) $\\uparrow$")
    ax.set_ylim(-5.2, 12.2)
    ax.set_title("(c) Regime-Stratified Tail Forecasting Gains", fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    fig_dir = repo_root / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = fig_dir / "fig04.pdf"
    png_path = fig_dir / "fig04_preview.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=180)
    plt.close(fig)
    print(f"Saved {pdf_path} ({pdf_path.stat().st_size} bytes) and {png_path} ({png_path.stat().st_size} bytes)")


if __name__ == "__main__":
    generate_fig04()
