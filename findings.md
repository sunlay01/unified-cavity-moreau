# Verified Findings Ledger

## Epoch 00 (Branch 0 / Round 01) — Verified Core Assets & Anomalies
- **A1 双原型凝聚与 Cover 容量边界**：`round_01/empirical_raw.json` 中 $\kappa_\xi=0.01$ 时 `PR(+/-)=(1.022, 1.124)`、$\kappa_\xi=0.08$ 时 `(1.045, 1.030)`，呈现双原型凝聚；小维数过容量区（`d_xi=50, n=1000`）`PR(+/-)=(11.606, 12.545)` 证伪线性 $d_\xi/n$ 判据并证实 Cover 容量分裂边界（A4）。
- **A3 比例极限二维空腔 Moreau 标度不变性**：$\beta_\xi=1/3, \kappa_\xi=0.08$ 从 $n=500 \to 1000$，`Tr(Q_proto)=0.059 -> 0.074`，`nu_conf=0.713 -> 0.731`。

## Epoch 01 (Branch 0 / Round 01) — Arbiter-Verified Core Assets & Open Gaps

### 1. Confirmed Structural Invariants & Verified Fixes (Retained)
- **A1/A3 微观核心继续稳健成立**：`empirical_raw.json` 显示 `A1` 在 $\kappa_\xi\le 0.08$ 保持 `max_PR=1.072 <= 1.30`；`A3` 在 $\beta_\xi=1/3,\kappa_\xi=0.08$ 跨 $n=500,1000,2000$ 得 `Tr(Q)=0.0715, 0.0651, 0.0726`（相对展宽 `11.6%`）。
- **高记忆区微观序参量精准闭合**：`predictions_locked.json` 对 `cal_k0.08_nu_conf`（`0.7605` vs `0.7480`，误差 `1.7%`）、`cal_k0.25_nu_conf`（`1.419` vs `1.372`，`3.4%`）、`cal_k0.8_nu_conf`（`2.197` vs `2.182`，`0.6%`）及 `du_tr`（`k=0.08`: `-0.3016` vs `-0.3093`；`k=0.25`: `-0.3920` vs `-0.4003`；`k=0.8`: `-0.3575` vs `-0.3591`）均保持 `0.4%–3.4%` 精度。
- **真实训练 Patch-CNN 门控前向闭合**：`run_experiments.py` 真实训练 `width=128` 双块/合并网络（非 Oracle 分支）与理论高度吻合：`cal_gate_disjoint_mean_gain`（`1.0114` vs `0.9991`，误差 `1.2%`）、`fresh_hold_gate_disjoint_gain`（`1.109` vs `1.093`，误差 `1.5%`）、`hold_patchcnn_merged_gain`（`1.1773` vs `1.1775`，误差 `0.01%`）。
- **已核验局部数学修复**：`solver.py` 修复了 `_prox_2d_exact_scalar` 在 `q<0` 的边界/分段凸分支，且推导确认凝聚态 L2 正则系数为 `2*mu_l2`（对应 $\mu_{L_2}(\|W_+\|^2+\|W_-\|^2)$）；61 项锁定预测对实测均值相对误差为 `0.1655`（在未超时前显著优于常数基线）。
- **LEACE 训练态 vs 空腔态分离定性成立**：V-REx `k=0.08` 经验对比度比值压降至 `0.1729–0.1825`，远低于 ERM 的 `0.7396`（`cal_leace_erm_u_ratio` 预测 `0.8708`）。

### 2. Confirmed Discrepancies, Bottlenecks & Open Gaps (Must Resolve in Epoch 02)
- **核心 OOD 精度跨区系统高估（+0.092 至 +0.240）**：11/17 个 OOD 测点出现同向正偏差，涵盖过渡/记忆/ERM 工况（如 `cal_k0.08_ood_acc`: `0.5287` vs `0.3254`, `+0.2033`；`hold_k0.05_ood`: `0.6709` vs `0.4615`, `+0.2094`；`hold_gammas1.8_k0.04_ood`: `0.5613` vs `0.3214`, `+0.2400`；`fresh_hold_erm_k0.15_ood`: `0.3562` vs `0.2441`, `+0.1121`）。`k=0.08` 处 $\gamma_c w_c=0.9114$ 与 $\gamma_s w_s=0.8950$ 紧贴零边际，理论微偏即引发 OOD 精度剧烈翻转。
- **低记忆区 (`k=0.002`) 序参量失准**：`du_tr`（`-0.0677` vs `-0.1614`，误差 `58.0%`）与 `ratio_us_uc`（`0.3880` vs `0.7163`，误差 `45.8%`）均表明实测捷径残留显著高于理论。
- **LEACE `1/sqrt(n)` 缩尺反常**：`hold_vrex_k0.08_leace_u_ratio`（$n=1000$: `0.1729` vs 预测 `0.1879`）升至 $n=2000$（`hold_vrex_k0.08_n2000_leace_u_ratio`: `0.1825` vs 预测 `0.1338`），未随 $1/\sqrt{n}$ 下降，提示存在有限步长优化残差或非零 $U_{\text{pop}}^{\text{tr}}$ 下界。
- **性能与端到端基线缺口**：纯 Python 289/441 节点嵌套求根致 `cal_k0.08` 单次求解达 `5.502s`（Gate 重算 24 项超时返 `nan`）；`run_experiments.py` 仅跑 1–2 个种子且仅 280 步 Adam（前 30 步 `lam=0`），且仍缺 `input_bundle/audit_resnet18_cifarmnist.py` 真实端到端 ResNet-18 闭环验证。
