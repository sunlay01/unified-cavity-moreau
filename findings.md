# Verified Findings Ledger

## Prior Verified Structural Invariants (Retained Core)
- **A1 双原型凝聚与 A4 Cover 容量分裂边界**：真实 5 种子收敛 ReLU MLP 在 $\kappa_\xi \le 0.08$ 稳健呈现双原型凝聚（`PR <= 1.06`，如 B1 `cal_k0.08_pr_pos`: `1.009` vs `1.043`）；小维数过容量区（`d_xi=50, n=1000`）出现多方向分裂（`PR = 7.45–12.55`），证伪简单线性 $d_\xi/n$ 判据并确立 Cover 容量边界。
- **高记忆区微观序参量闭合**：凝聚态 L2 系数 `2*mu_l2` 与分段凸近端解在 $\kappa_\xi \in [0.08, 0.80]$ 对 `nu_conf`（`k=0.08`: `0.763` vs `0.744`；`k=0.25`: `1.403` vs `1.355`；`k=0.8`: `2.200` vs `2.136`）及 `ratio_us_uc`（误差 `<3.5%`）稳健闭合。
- **真实 5 种子 Patch-CNN 感受野门控增益定律（A5）**：真实训练 `width=128` Disjoint 与 Merged Patch-CNN（彻底剔除高斯 MC 自采样后）前向预测精准命中 `mean_gain`：Disjoint（`1.011` vs `1.004`；`gs=1.8`: `1.109` vs `1.119`，误差 `<0.9%`），Merged（`1.177` vs `1.185`；`gs=1.4`: `1.387` vs `1.405`；`gs=1.6`: `1.284` vs `1.302`，误差 `0.7%–1.4%`）。

## Outer Loop Epoch 00 (Dual-Branch B0 & B1 / Round 01) — Arbiter-Verified Assets & Anomalies

### 1. Newly Verified Mechanisms (Passed Critic + Occam Cross-Audit)
- **A3 比例极限标度不变性在收敛 `float32` 宽网络下确证成立**：B0 触发 `ROOT_ASSUMPTION_FALSIFIED:A3` 经核查系 `width=16 + fp16` 欠宽量化失真所致；B1 在 `float32` 充分收敛下 `hold_k0.08_tr_q`（`0.0765` vs `0.0750`，误差 `2.0%`）与 `hold_gammas1.8_k0.04_ood`（`0.5447` vs `0.5913`）均命中，证实 A3 本身未破。
- **近零边际与冲突组跃迁的半空间捕获机制（定性+主区定量突破）**：引入横向顺应度调和自反应 `v_self` 后，一举消除了前轮过渡/记忆区 `+0.09~+0.24` 的系统性 OOD 高估（`cal_k0.08_ood_acc`: `0.5300` vs `0.5523`；`hold_k0.05_ood`: `0.6682` vs `0.7105`），并首次闭合 `k=0.25` 源域冲突组精度跃迁（`0.9885` vs `0.9962`）。但因未同步更新近端雅可比 `J` 且忽略有限宽度涨落，`w=32, k=0.12` 仍偏低 `9.2%`（`0.8614` vs `0.9490`）。
- **充分收敛后 V-REx LEACE 对比度呈单调缩尺衰减（推翻前轮 `0.1825` 平台假象）**：前轮 `n=2000` 反升至 `0.1825` 实为 280 步欠收敛残差；充分收敛后 `k=0.08` 实测 `leace_u_ratio` 随样本量单调下降：`n=500` 为 `0.2440`、`n=1000` 为 `0.1450`、`n=2000` 降至 `0.09131`，逼近全协方差屏蔽修正下的 $1/\sqrt{n}$ 标度律。
- **低记忆区（$\kappa_\xi \le 0.002$）链式比值闭合与刚性峡谷非微扰残差**：2 倍链式修正闭合了 `k=0`（`0.2102` vs `0.2283`）与 `k=0.002`（`0.3951` vs `0.4087`）的 `ratio_us_uc`；但 `k=0.002, lam=50` 的 `du_tr`（`-0.0655` vs `-0.0952`）与 `ds_tr`（`0.1222` vs `0.1435`）在双分支均 MISS，揭示刚性 V-REx 峡谷中多模横向对称破缺超出单模秩-1 Hessian 微扰。
- **真实 3 种子 ResNet-18 CIFAR–MNIST 的 BBP 余弦收敛与早停基线交叉边界**：
  1. 空腔估计方向余弦 `cos(d_hat, d_true)` 在 `N_val=80..2000`（V-REx 与 IRMv1）实测与 BBP 预测误差 `<= 0.022`；
  2. B0 真实运行 `within_y` LEACE 头擦除证实斜投影残余保留率 `shortcut_retention_ratio`（`N_val=320/640/1000` 预测 `0.353/0.293/0.275` vs 实测 `0.356/0.290/0.273`，误差 `<1%`）；
  3. **关键基线对照（NO-GO 边界信号）**：公平采用同口径 `within_y` LEACE 时，零额外数据早停基线 `warm_100 + within_y LEACE` 达 **`55.3%` OOD**，显著高于过参数化记忆态 `step=500` 配合 `N_val=640` 空腔数据的 `52.9%`（直至更大 `N_val` 才逼近反超）。

### 2. Remaining Hard Gaps to Close in Next Epoch
- **冷启动求解速度未达 `<1s`**：独立子进程冷启动全量 `predict()` 实测 B0 为 **`1.965s`**（77 项）、B1 为 **`1.676s`**（82 项），均超 `<1s` 硬红线。
- **ResNet-18 零泄漏前向化**：必须剥离注入 `case` 的测试集 `paired_view` 与全池特权常数，全部谱矩仅许由源域/空腔特征自举或由 RMT 结构定律零参数给出，并显式纳入公平同口径 `warm_100 + within_y LEACE` 基线。
