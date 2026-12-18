# Unified MLP & CNN Neuron-Level Cavity Moreau Theory

> **课题主线**：从两层 ReLU 网络的微观神经元凝聚与比例极限二维空腔 Moreau 鞍点出发，统一刻画 **欠记忆区（MLP 低有效噪声记忆）** 与 **过参数化插值记忆区 + 空间感受野门控（Patch-CNN / ResNet）** 下跨环境不变性惩罚（如 V-REx）的相变机制，并解释为何记忆相下训练态线性擦除失效而未记忆空腔池（Cavity-LEACE）可恢复不变方向。

[OOD-CNN 研究进展与实验代码](experiments/ood_cnn/README.md) · 空腔消融、单轨迹删一场、复现审计与特征耦合问题

---

## 目录结构

```text
.
├── findings.md                  # 经外环三审法庭核验通过的硬核实锤资产账本
├── graveyard.md                 # 已被证伪的假说、Bug 与最小致死反例墓地（防重犯）
├── literature_map.md            # 先验文献边界（Cover, Sagawa, Rosenfeld, Cho & Saul, Papyan, Belrose, BBP）
├── src/                         # 当前主力工作代码与最新理论推导（后续直接在此迭代）
│   ├── theory_current.md        # 最新无拟合二维空腔 Moreau + 双块门控 + 非中心 χ4 理论推导（A1–A6）
│   ├── theory_e1_r00.md         # Epoch 01 / Round 00 理论版本对照
│   ├── solver_fast_9x9.py       # 零超时快速求解器（在 5-seed 充分收敛实验上命中 19/21 留出测点）
│   ├── solver_exact_21x21.py    # 含 21×21 高阶积分、非中心 χ4 基底与双块门控求解器（待 NumPy 向量化）
│   ├── exp_converged_5seed.py   # 1000 步充分训练 5-seed ReLU MLP + 真实训练 Patch-CNN 实验脚本
│   ├── exp_scaling_n2000.py     # 含 n=500..2000 跨尺度标度与 LEACE 缩尺探针脚本
│   └── audit_resnet18_cifarmnist.py  # 真实 ResNet-18 CIFAR–MNIST 特征审计脚本
├── discovery_runs/              # 双环探索引擎完整历史轨迹（Epoch 00 & Epoch 01 各轮锁定预测、实测 JSON 与门禁报告）
│   ├── epoch_00/
│   └── epoch_01/
└── baseline_v0/                 # 早期 v0 探索稿、初始代理脚本与首轮纯审查法庭档案
    ├── submission_v0.md
    ├── scripts_and_results/
    └── tribunal_audit_v0/
```

---

## 当前进展快照

### 1. 已实锤闭环的核心结论（详见 [`findings.md`](findings.md)）
1. **双原型神经元凝聚（`A1`）与 Cover 容量分裂边界（`A4`）**：
   - 在真实训练两层均衡读出 ReLU 网络权重矩阵上实测正/负子群参与比（`PR`）：当 $d_\xi > n/2$ 且 $\kappa_\xi \le 0.08$ 时，神经元严格凝聚为双原型 $W_\pm$（`max PR = 1.072 <= 1.30`），精确修正凝聚态 $L_2$ 系数为 $2\mu_{L_2}$；而在过容量低维区（$d_\xi=50, n=1000$），神经元发生多模分裂（`PR = 11.61, 12.55`），证伪朴素线性 Wishart $d_\xi/n$ 判据。
2. **比例极限二维空腔 Moreau 自洽方程与高记忆序参量闭合（`A3`）**：
   - 修复负对偶权重 $q_e < 0$ 分段凸拐点求解后，固定 $\beta_\xi = n/d_\xi = 1/3, \kappa_\xi = 0.08$ 跨 $n=500 \to 1000 \to 2000$ 测得空腔迹 `Tr(Q) = 0.0715, 0.0651, 0.0726`（标度不变性展宽 `11.6%`）；
   - 高记忆区（$\kappa_\xi \in \{0.08, 0.25, 0.80\}$）微观序参量 `nu_conf` 与 `du_tr` 零拟合预测误差落在 **`0.4%–3.4%`**；
   - 在 1000 步充分训练、5 随机种子平均的 [`discovery_runs/epoch_01/branch_0/round_00/gate_summary.md`](discovery_runs/epoch_01/branch_0/round_00/gate_summary.md) 中，零自由参数模型命中 **`19/21`** 个留出盲测点（如 `cal_k0.08_ood_acc`: `52.88%` vs `53.14%`；`fresh_hold_lam25_k0.06_ood`: `88.00%` vs `87.55%`）。
3. **真实训练 Patch-CNN 的感受野门控积分闭合（`A5`）**：
   - 在真实训练的 `width=128` 分离块（`Disjoint Conv+GAP`）与合并感受野（`Merged RF`）Patch-CNN 上，跨块交互恒零与高斯门控平均增益闭式积分误差仅 **`0.01%–1.5%`**。
4. **训练态记忆抵消 vs 空腔态对比度比（`A6` 前半部分）**：
   - 推导出无拟合非中心 $\chi_4$ 一阶矩基底，实证记忆相 V-REx 训练态类条件环境对比度被压至 `0.173–0.183`（远低于 ERM 的 `0.740–0.877`）。

### 2. 待攻坚的三大核心任务（详见 [`discovery_runs/epoch_01/arbiter_verdict.md`](discovery_runs/epoch_01/arbiter_verdict.md)）
1. **求解器向量化与近零边际对决（`Hypothesis A` vs `Hypothesis B`）**：
   - 将 `src/solver_exact_21x21.py` 全面 NumPy 向量化（全量 65 测点 `< 1s`）；
   - 在充分收敛（$\ge 1000$ 步，$\ge 5$ 种子）统一协议下对决两条竞争假说：
     - **Hypothesis A**：`Round 01` 的 OOD 偏低（280 步欠收敛）与 $n=2000$ LEACE 平台是否完全由优化未收敛与有限样本 $\hat{R}_0-\hat{R}_1$ 方差偏置解释；
     - **Hypothesis B**：近零决策边际（$\gamma_c w_c \approx \gamma_s w_s$）处是否必须计入有限宽度神经元方向色散（`PR > 1.04`）与非零总体残余对比度 $U_{\text{pop}}^{\text{tr}} > 0$。
2. **低记忆极限（$\kappa_\xi \le 0.002$）有限样本抽样涨落修正**：
   - 纳入 $O(1/\sqrt{n})$ 经验协方差涨落底噪，闭合 $\kappa_\xi \to 0$ 区的捷径残留量级。
3. **真实 ResNet-18 CIFAR–MNIST 端到端闭环（剔除全部高斯 MC 伪验证）**：
   - 彻底移除旧实验脚本中的 3 个高斯自采样条目，直接对接三组种子真实 ResNet-18 CIFAR–MNIST 特征池（叠加 `warm100 + LEACE` 等零额外数据强基线对照），实测检验空腔样本量 $N_{\text{val}}$ 的 BBP 余弦收敛律与斜投影条件数漏泄定律。
