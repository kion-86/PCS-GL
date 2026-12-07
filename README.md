# PCS-GL: Price-Conditioned and Structure-Aware Generative Learning for Regional EV Charging Demand Forecasting

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![中文说明](https://img.shields.io/badge/Docs-中文说明-success.svg)](README_ZH.md)

Official open-source implementation and 279-run benchmark ledger for **PCS-GL** (*Price-Conditioned and Structure-Aware Generative Learning*), a leak-free two-stage generative augmentation framework for regional electric vehicle (EV) charging demand forecasting under dynamic Time-of-Use (TOU) electricity pricing.

> **Paper**: *Price-Conditioned and Structure-Aware Generative Learning for Regional Electric Vehicle Charging Demand Forecasting*  
> **Authors**: Yi Yu, Yanqiang Tu, Yuzheng Yan, Hongxu Yuan, Wei Ke, and Wuman Luo\* (*Macao Polytechnic University*)

---

## Overview

Regional EV charging demand exhibits pronounced spatial heterogeneity, sharp price-driven regime transitions, and chronic scarcity of high-load tail events (`> q90` and `> q95`). **PCS-GL** decouples synthetic scenario generation from downstream spatiotemporal forecasting under a **strict chronological 70% / 10% / 20% zero-leakage protocol**:

1. **Stage I — Conditional Structure-Aware Generative Augmentation (`PCS-GA`)**:
   - Fitted **exclusively on the 70% training prefix** (`ST-EVCDP`: 6,048 5-min steps across 247 zones; `UrbanEV`: 3,040 hourly steps across 275 zones).
   - Jointly conditions 24-step trajectories ($L=12$ history + $H=12$ horizon) on preceding demand states and aligned 24-step TOU tariff sequences.
   - Fuses **road-network physical adjacency**, **POI functional similarity**, and a **sparse adaptive dependency graph** ($k_1 = k_2 = 20$) regularized by a candidate-masked graph dependency encoder ($E_\phi$), dual global/volatility WGAN-GP critics, and a TOU price-regime fidelity loss.
2. **Stage II — Predictor-Agnostic Matched-Budget Forecasting**:
   - Evaluates **five heterogeneous spatiotemporal forecasters** (`GCN`, `GCNLSTM`, `ASTGCN`, `ASTGNN`, `MTGNN`) against **six augmentation baselines** (`Real-only`, `Random Resampling/Duplication`, `Jittering`, `CWGAN-GP-MLP`, `TimeGAN-lite`, and adapted `Diffusion-TS`) under **strictly matched optimizer update budgets** ($B_L = 9{,}500$ and $B_H = 18{,}900$ steps on `ST-EVCDP`; $B_L = 4{,}800$ steps on `UrbanEV`).
   - Checkpoints are selected strictly on the 10% chronological validation split; the sealed 20% test split is evaluated in a single pass with 1,000-draw paired circular moving-block bootstrap 95% confidence intervals.

<p align="center">
  <img src="results/figures/fig04_preview.png" alt="PCS-GL Key Empirical Findings (Figure 4)" width="96%">
</p>

---

## Key Empirical Highlights (279 Deduplicated Downstream Runs)

- **Compact, High-Fidelity Unseen Generation (`Table 2`)**: With only **0.23M parameters** ($8.8\times$–$14.9\times$ smaller than `Diffusion-TS` and `CWGAN-GP-MLP`) and **$40\times$ faster synthesis** than diffusion (`2.84 s` vs. `113.61 s` on `ST-EVCDP`), `PCS-GA` achieves **0.00% physical range violation**, **0.00% training memorization**, and reduces unseen validation spatial-correlation error (`CorrRMSE`) by **75.8% on `ST-EVCDP`** (`0.0712` vs. `0.2946`) and **42.6% on `UrbanEV`** (`0.1768` vs. `0.3082`).
- **Consistent Multi-Seed & Tail-Regime Gains on Spatiotemporal Attention Forecasters (`Table 4`)**: Across the unified `3 generator seeds × 3 predictor seeds = 9 runs` factorial on `ST-EVCDP`, `PCS-GA` improves `ASTGCN` in **8/9 runs** (`RMSE`: `6.07 -> 6.02 × 10^-2`, 95% block-bootstrap CI `[+0.036, +0.063] × 10^-2`), driven by substantial tail-regime error reductions of **5.73% in High-load RMSE (`q90–q95`)**, **4.15% in Peak RMSE (`> q95`)**, and **9.83% in Peak MAE (`> q95`)**.
- **Cross-Dataset Generalization (`Table 3`)**: On the coarser 1-hour `UrbanEV` benchmark ($B_L = 4{,}800$ steps), `PCS-GA` achieves the lowest test RMSE (`12.29 ± 0.05 × 10^-2`, `3/3` seed wins, `-1.42%` vs. `Real-only`) on `GCN` and the lowest error among all six augmentation methods on `GCNLSTM` (`11.50 ± 0.02 × 10^-2`, $10\times$ lower seed SD than `Real-only`).

---

## Repository Structure

To keep this repository lightweight (`< 1 MB`), large raw datasets and intermediate `.npy` / `.pt` artifacts are excluded via `.gitignore`, while **all source code, SHA-256 data contracts, and complete 279-run CSV result tables** are included:

```text
PCS-GL/
├── README.md                              # English documentation (this file)
├── README_ZH.md                           # Chinese documentation
├── LICENSE                                # MIT License
├── requirements.txt                       # Python package dependencies
├── configs/
│   └── frozen_input_sha256.json           # SHA-256 checksums & split specs for ST-EVCDP & UrbanEV
├── docs/
│   ├── DATA_PREPARATION.md                # Public dataset download links & directory layout
│   └── EXPERIMENT_PROTOCOL.md             # Zero-leakage protocol, matched budgets, A0-A9 ablations
├── code/
│   ├── models/pcs_ga.py                   # Core PCS-GA generator, critics, graph mixer & losses
│   ├── pcsga_forecast_baselines_optimized_v6.py  # GCN, GCNLSTM, ASTGCN, ASTGNN, MTGNN forecasters
│   ├── GAN_baselines_STEVCDP.py           # Conditional WGAN-GP & TimeGAN-lite architectures
│   ├── scripts/
│   │   ├── run_s2_gan24_probe.py          # 24-step price-conditioned GAN baseline wrappers
│   │   ├── run_s1_diffusion_probe.py      # Conditional projection adapter for Diffusion-TS
│   │   ├── run_s1_development_generator.py # Window builder & DDIM sampling wrapper
│   │   └── generate_fig04.py              # Standalone script to reproduce Figure 4 (fig04.pdf)
│   └── pragmatic_r1/
│       ├── common.py                      # Chronological 70/10/20 loader & SHA-256 verifier
│       ├── pcsga_clean.py                 # Leak-free PCS-GA trainer (Full + A1-A9 ablations)
│       ├── urban_baselines.py             # Non-generative & GAN baseline materializers
│       ├── metrics_and_stats.py           # Z1-Z4 metrics & circular moving-block bootstrap CIs
│       ├── run_stage1_generators.py       # Stage 1: train generators & export Z2-Z5 diagnostics
│       ├── run_stage2_predictors.py       # Stage 2: matched-budget forecaster training (val-only)
│       ├── run_stage3_eval_and_tables.py  # Stage 3: single-pass sealed 20% test evaluation
│       └── run_r1_v2_patch.py             # Incremental runner: 9-run factorial, ASTGCN E2/E3, Top-k
└── results/
    ├── Summary_All_Updated_Tables_R1_v2.md        # Markdown digest of all publication tables
    ├── Table2_Generation_Full_Updated.csv         # Table 2: Z2-Z5 unseen generation quality
    ├── Table3_UrbanEV_Cross_Dataset.csv           # Table 3: UrbanEV matched-budget benchmark
    ├── Table4_ST_Matched_9Runs.csv                # Table 4: Unified 3g x 3p = 9 runs + B_H control
    ├── Table5_ST_Competitors_with_ASTGCN.csv      # Table 5: Competing augmentations on ST-EVCDP
    ├── Table6_Ablation_GCNLSTM_ASTGCN.csv         # Table 6: 10-variant ablations (A0-A9)
    ├── Table6_Factorial_and_Graph_Contrasts.csv   # 2x2 price conditioning factorial contrasts
    ├── Table7_Sensitivity_and_TopK.csv            # Table 7: Ratio r, Top-k (10/20/40) & compute profile
    ├── master_downstream_test_results_v2_279runs.csv  # Per-run ledger of all 279 downstream runs
    └── figures/
        ├── fig04.pdf                              # Vector PDF of Figure 4
        └── fig04_preview.png                      # Raster preview of Figure 4
```

---

## Quickstart

### 1. Environment Setup

```bash
git clone https://github.com/kion-86/PCS-GL.git
cd PCS-GL
pip install -r requirements.txt
```

*(Tested with Python 3.9–3.11 and PyTorch 2.5.1+cu118 on an NVIDIA GeForce RTX 3070 8 GiB GPU.)*

### 2. Prepare Public Datasets (`ST-EVCDP` & `UrbanEV`)

Download the public Shenzhen EV charging benchmarks and place the four standardized files (`demand.npy`, `price.csv`, `adj.csv`, `adj_poi.csv`) under `data/ST-EVCDP/` and `data/UrbanEV/`:

- **ST-EVCDP** (247 zones, 8,640 5-min steps): [IntelligentSystemsLab/ST-EVCDP](https://github.com/IntelligentSystemsLab/ST-EVCDP)
- **UrbanEV** (275 zones, 4,344 1-hour steps): [IntelligentSystemsLab/UrbanEV](https://github.com/IntelligentSystemsLab/UrbanEV)

See [`docs/DATA_PREPARATION.md`](docs/DATA_PREPARATION.md) for exact tensor shapes, normalization conventions, and SHA-256 verification.  
*(Optional)* To include the adapted `Diffusion-TS` baseline in Stage 1, clone [`Y-debug-sys/Diffusion-TS`](https://github.com/Y-debug-sys/Diffusion-TS) (`commit 566307e6`) into `external/Diffusion-TS` or set `DIFFUSION_TS_ROOT`.

### 3. Reproduce Experiments End-to-End

Run from the repository root (or set `PCSGL_DATA_ROOT` / `PCSGL_RUNTIME_ROOT` to custom directories):

```bash
# Stage 1: Train PCS-GA (Full + A1-A9 ablations) & baselines on 70% train split; compute Z2-Z5 metrics
python code/pragmatic_r1/run_stage1_generators.py

# Stage 2: Train matched-budget downstream predictors (validation-only model selection, test untouched)
python code/pragmatic_r1/run_stage2_predictors.py

# Stage 3: Single-pass sealed 20% test evaluation + 1,000-draw circular block-bootstrap CIs
python code/pragmatic_r1/run_stage3_eval_and_tables.py

# Incremental Suite: Complete 3g x 3p = 9 runs across all 5 predictors, ASTGCN E2/E3, and Top-k sensitivity
python code/pragmatic_r1/run_r1_v2_patch.py
```

### 4. Regenerate Figure 4 Without Dataset Download

```bash
python code/scripts/generate_fig04.py
```

---

## Citation

If you find **PCS-GL** or our benchmark protocol helpful in your research, please cite:

```bibtex
@article{yu2026pcsgl,
  title   = {Price-Conditioned and Structure-Aware Generative Learning for Regional Electric Vehicle Charging Demand Forecasting},
  author  = {Yu, Yi and Tu, Yanqiang and Yan, Yuzheng and Yuan, Hongxu and Ke, Wei and Luo, Wuman},
  journal = {Expert Systems},
  year    = {2026},
  note    = {Revised manuscript (R1)}
}
```

---

## License & Contact

This project is released under the [MIT License](LICENSE).  
For questions regarding the code or experimental protocol, please open a GitHub Issue or contact the corresponding author (**Prof. Wuman Luo**, `luowuman@mpu.edu.mo`).
