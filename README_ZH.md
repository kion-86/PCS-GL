# PCS-GL：面向区域电动汽车充电需求预测的价格条件与结构感知生成学习框架

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![English README](https://img.shields.io/badge/Docs-English-informational.svg)](README.md)

本仓库为论文 ***Price-Conditioned and Structure-Aware Generative Learning for Regional Electric Vehicle Charging Demand Forecasting***（**PCS-GL** 两阶段框架及 **PCS-GA** 条件结构感知生成器）的官方轻量级开源代码库与 **279 次下游预测运行完整结果台账**。

---

## 1. 框架核心特点

针对区域级电动汽车（EV）充电需求在动态分时电价（TOU）激励下的**空间耦合异质性**与**高峰负荷样本稀缺性（`> q90` / `> q95`）**，本项目在严格的**时间顺序 `70% / 10% / 20%` 零信息泄漏（Zero-Leakage）协议**下构建两阶段增强学习流水线：

1. **第一阶段：价格条件与多先验结构感知生成（`PCS-GA`）**
   - 仅在 **70% 历史训练前缀**上拟合生成器、分位数阈值与电价标准化统计量，杜绝任何验证/测试集未来信息泄漏。
   - 融合**路网物理邻接图**、**POI 功能相似图**与**自适应稀疏依赖图**（默认 $k_1 = k_2 = 20$），结合候选掩码约束的图依赖编码器 $E_\phi$、全局/局部波动双判别器与分时电价区间保真损失。
   - 参数量仅 **0.23M**，在未见验证窗口上实现 **0% 物理越界率**、**0% 训练样本记忆复刻率**，并将空间相关性误差（`Val CorrRMSE`）在 `ST-EVCDP` 与 `UrbanEV` 上分别降低 **75.8%** 与 **42.6%**。
2. **第二阶段：等优化步数预算（Matched-Budget）多预测器增强评估**
   - 覆盖 `GCN`、`GCNLSTM`、`ASTGCN`、`ASTGNN`、`MTGNN` 五类异构时空预测器，以及 6 类竞争增强方法（`Real-only`、`Random Resampling/Duplication`、`Jittering`、`CWGAN-GP-MLP`、`TimeGAN-lite`、`Diffusion-TS (adapted)`）。
   - 锁定完全一致的梯度更新步数（`ST-EVCDP` 主预算 $B_L = 9{,}500$ 步、高预算控制 $B_H = 18{,}900$ 步；`UrbanEV` $B_L = 4{,}800$ 步），仅依据 10% 验证集选模，并在密封的 20% 测试集上执行单次评估与 1,000 次配对循环移动块自助法（Circular Moving-Block Bootstrap）置信区间检验。

---

## 2. 目录说明（轻量化设计 `< 1 MB`）

为避免仓库体积膨胀，`.gitignore` 已自动排除大型原始数据集与运行期权重/特征数组（`.npy` / `.pt`），同时完整保留全部核心源码、SHA-256 数据校验契约及论文全部汇总表：

- `code/models/pcs_ga.py`：`PCS-GA` 生成器、双判别器、软先验图混合器与结构/电价损失函数核心实现。
- `code/pcsga_forecast_baselines_optimized_v6.py`：五种下游时空预测模型实现。
- `code/pragmatic_r1/`：三阶段零泄漏复现实验主干脚本（`run_stage1_generators.py`、`run_stage2_predictors.py`、`run_stage3_eval_and_tables.py`）与增量验证脚本（`run_r1_v2_patch.py`）。
- `code/scripts/generate_fig04.py`：一键复现论文核心综合对比图 `fig04.pdf`（无需下载数据集即可直接运行）。
- `results/`：论文 `Table 2` 至 `Table 7` 对应的全部 CSV 原始统计表、279 次下游实验逐次记录表 `master_downstream_test_results_v2_279runs.csv` 及汇总说明。
- `docs/`：[`DATA_PREPARATION.md`](docs/DATA_PREPARATION.md)（公开数据集下载与目录规范）与 [`EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md)（实验协议与消融矩阵说明）。

---

## 3. 快速运行指南

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 按 docs/DATA_PREPARATION.md 将公开数据集放置于 data/ST-EVCDP/ 与 data/UrbanEV/ 后依次执行：
python code/pragmatic_r1/run_stage1_generators.py
python code/pragmatic_r1/run_stage2_predictors.py
python code/pragmatic_r1/run_stage3_eval_and_tables.py
python code/pragmatic_r1/run_r1_v2_patch.py

# 3. 独立复现论文 Figure 4
python code/scripts/generate_fig04.py
```

---

## 4. 开源许可

本项目采用 [MIT License](LICENSE) 开源协议发布。
