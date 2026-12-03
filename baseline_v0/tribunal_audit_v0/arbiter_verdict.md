# 终审裁决书（Presiding Arbiter Verdict）

- **最终裁决**：**BLOCK — 路由指令 `REJECT_BACK_TO_INNER`（退回内环限期重修）**
- **依据文档**：[submission_under_audit.md](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/input_bundle/submission_under_audit.md)、[literature_map.md](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/literature_map.md) 及 `input_bundle/` 全部 5 个 `.py` / 5 个 `.json`。

---

## 一、三审分歧的二元采信裁决（禁止和稀泥）

| 分歧议题 | 蓝方 (`advocate`) 观点 | 红方 (`critic`) / 剃刀 (`occam_razor`) 观点 | **终审二元裁决与原始证据** |
|---|---|---|---|
| **1. 总评等级** | `WARN`（保留 3 不变量+4 核+2 反常） | `BLOCK`（硬伤、缺数据、撞车、未赢基线） | **采信红方与剃刀：`BLOCK` (`REJECT_BACK_TO_INNER`)**。存在 3000 倍量纲矛盾、未实现的鞍点核、4 组无 JSON 支撑数据及 falsified 推论，绝不可带病出环。 |
| **2. 定理 3 与 `LocalPatch` 48.51%** | 视为“反常即发现”（`s_het=0` 却仅 `48.51%`） | 剃刀直指其直接证伪“局部 RF 可线性擦除”推论，且 L74 $\mathcal{R}_{\text{gate}}$ 未算 | **采信剃刀：推论证伪入坟，仅留一阶均值积分**。`verify_step2` 中 `z_grid` 未用、`th_R_gate` 缺失；`LocalPatch_ConvGAP` 因权重共享致 `ood_oracle_oblique=0.4851 < MergedRF 0.6779`。 |
| **3. 定理 4 空腔恢复 vs 额外数据与早停基线** | 4000 未记忆池救回 `60.60%` 为硬核不变量 | 属额外数据且 `warm100+LEACE(0.1)` 零额外样本即达 `56.97%`；`71.7%/51.8%` 无 JSON | **采信剃刀对基线与数据审计的否决；保留空腔机制本身（加前置条件）**。`N=4000` 达 `60.03%/60.60%`（`cos=0.9997`）属实，但仅在 $N_{\text{val}} \ge 640$ 胜过 `warm100+leace_0.1` (`56.97%`)；无 JSON 支撑的 `60.7%/61.0%/71.7%/71.2%/51.8%/72.9%` 全部剔除。 |
| **4. $\alpha_{\text{cap}}=0.512$ 与经典理论包装** | 视为经验容量发现 | Cover 界 / Sagawa2020 / Rosenfeld2021 / Neural Collapse 撞车且未入代码 | **采信红方与剃刀：全部降格为已知引理**。`capacity_sweep` 中 $m=32$ 触发 `100%` 实测属实，但理论推导与代码均未引入 $m$，且 $\alpha_{\text{cap}}=1/2$ 为 Cover/BSS 经典界。 |

---

## 二、逐项原始数据与代码核验汇总

1. **量纲与理论–代码失配**：
   - 正文 L23/L92 写 $\kappa_\xi=\sigma_\xi^2 d_\xi/n$，代码（[verify_step1_onsager_bifurcation.py](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/input_bundle/verify_step1_onsager_bifurcation.py) L5、[verify_step1b_exact_crossover.py](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/input_bundle/verify_step1b_exact_crossover.py) L4/222）用 $\sigma_\xi^2/n$，相差 `3000x`。
   - L64 KKT 错把 $\kappa_\xi\|\alpha\|_2^2$ 放进 $\sum_{i=1}^m$；L65 宣称 $\kappa_\xi > 0.2541$ 才出 $m_s^*>0$，数值核验在 $\kappa_{\text{eff}}=0.10$ 已给出 $u_s=0.4412 > u_c=0.4032$。
   - `solve_unified_saddle_point` 缺 `width` 与自洽高斯门控，$\kappa_\xi=0.08$ 时理论 OOD `84.29%` vs 实测 `50.83%`；`step1` 的 `contam_pred` 因分母抵消爆至 `1.72e11`。
2. **数据一致性与文献硬伤**：
   - `verify_step3_results.json` 验证 `N=4000` (`reg_rmt=0.0894`)：IRMv1 `60.03%` (`flip=23.53%`)，V-REx `60.60%` (`flip=21.93%`)，均值为 `22.73%`（正文误写 `22.5%`）。
   - 正文 `60.7%/61.0%` (`reg=0.1`)、`71.7%/71.2%/8.5%` (`d_true` oblique)、`51.8%` (`/tmp` log)、`72.9%`、`cos=0.55` 均无 bundle JSON 支撑；`D.2.txt` 无“脚注 4”。
3. **经核实的真实核心资产（写入 [findings.md](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/findings.md)）**：
   - 仅保留两条未撞车真增量：**（1）同一 Onsager 记忆场同时致盲训练期不变性罚项与训练集后验 LEACE，且在 ResNet-18 `warm100` 已学出 Core `70.43%` 的前提下直接反驳 FeAT Prop 4.3（续训致 `contam` 升至 `2.87–4.82`、Oracle LEACE 跌至 `42.53%–44.17%`），而无记忆空腔池可恢复方向（`cos=0.9997`）；（2）秩 1 谱坍缩下 $\Sigma^{-1}\hat{d}$ 病态放大 $1.4^\circ$ 偏角导致与核心上限之间存在 $\sim 10$pp 鸿沟。**

---

## 三、打回内环限期重修指令（`next_hypotheses` 清单）

1. **统一量纲与重写含 $m$ 自洽鞍点**：正文统一 $\kappa_\xi = \sigma_\xi^2/n$，删去 L64 多余 $m$ 与 L65 假阈值；在理论与 `step1b` 求解器中显式引入宽度 $m$ 与自洽高斯门控开启率（消除 $\kappa_\xi=0.08$ 的 `84.3% vs 50.8%` 失配，修复 `step1` `contam_pred` 分母 bug）。
2. **修正定理 3 与清理定理 4**：补写 L74 $\mathcal{R}_{\text{gate}}$ 解析方差或将定理 3 降格为仅陈述合并感受野均值交互，撤回“局部 RF 必可线性擦除”推论；剥离 BBP 叙事，把定理 4 锚定在样本均值收敛 + $\Sigma^{-1}\hat{d}$ 微扰放大，并**持久化复现** `reg=0.1`、`d_true` 斜投影及冻结 $\Sigma$ 换 $\hat{d}_{\text{pop}}$（原 `51.8%`）实验至 bundle JSON。
3. **重整文献定位与补全强基线对照**：补引 Sagawa (2020)、Rosenfeld (2021)/BIRM、Cover/BSS、Cho & Saul (2009)、Papyan (2020)、Belrose (2023) 并将对应推论降格为已知引理；删去 `D.2.txt` 脚注 4 误引；正文必须正面回应 `warm 100 + leace_0.1` (`56.97%`, 零额外样本) 强基线。
