# Verified Findings Ledger

> 经三审交叉质证与 `input_bundle/` 原始 `.py`/`.json` 逐项核验后，仅保留以下**有持久化 JSON 支撑、非已知定理重命名**的实锤资产与反常发现（其余已移入 `graveyard.md`）。

## 1. 硬核不变量与反驳 FeAT Prop 4.3 的实证资产
1. **ResNet-18 上“核心已学出但 IRMv1/V-REx 仍失败”（直接反驳 FeAT Prop 4.3）**
   - 来源：[resnet18_cifarmnist_audit.json](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/input_bundle/resnet18_cifarmnist_audit.json)（3 seeds 均值）。
   - `warm` `step=100` 已学出核心特征：`core_acc=70.43%`，`core_contam_ratio=0.3772`，`ood_norm=33.77%`。
   - 续训至 `step=500` 后，核心精度未丢（`irmv1 native`: `70.90%`；`vrex native`: `70.63%`），但 `core_contam_ratio` 飙升至 `2.8710`（`irmv1 native`）、`4.1776`（`irmv1 uniform`）、`3.6996`（`vrex native`）、`4.8190`（`vrex uniform`），`ood_norm` 卡在 `39.73%–40.73%`；连 `oracle_digit_leace` 也被拉低至 `42.53%–44.17%`（远低于 `warm 100` 的 `55.13%`）。
2. **同一 Onsager 记忆场 $\nu_{i,a}$ 同步致盲训练期罚项与训练集 LEACE**
   - 来源：[verify_step1b_results.json](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/input_bundle/verify_step1b_results.json)（`saddle_point_sweep`，$\kappa_\xi=\sigma_\xi^2/n$）。
   - 当 $\kappa_\xi$ 从 `0.000` 增至 `0.800`：$\nu_{\text{conf}}$ 从 `0.00` 升至 `+2.0975`，`src_conf_acc` 从 `83.25%` 升至 `100.00%`，V-REx `ood_acc` 从 `84.36%`（$\kappa_\xi=0.002$ 为 `85.27%`）跌至 `37.06%`，训练集 `ood_leace` 同步从 `85.27%`（`0.002`）跌至 `38.23%`（`0.800`）。
3. **无记忆空腔池可恢复擦除方向，但仍受谱条件数 $\sim 10$pp 缺口制约（须标注外部池与强基线条件）**
   - 来源：[verify_step3_results.json](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/input_bundle/verify_step3_results.json)。
   - 在冻结 `step=500` ResNet-18 上使用 $N_{\text{val}}=4000$ 未记忆同分布池（`reg_rmt=0.0894`）：$\cos(\hat{d}, d_{\text{true}})$ 达 `0.9996`（IRMv1）/ `0.9997`（V-REx），`pr_noise` 仅 `1.42–1.44`（无高维噪声淹没）；OOD 从 `40.30% / 39.73%` 升至 `60.03% / 60.60%`（改判率降至 `23.53% / 21.93%`）。
   - **强基线对照约束**：`warm 100 + leace_0.1` 零额外样本即达 `56.97%`（`flip=28.70%`），胜过 `step 500` 下 $N_{\text{val}} \le 320$（`54.40% / 54.77%`）；仅 $N_{\text{val}} \ge 640$（`58.93%` on IRMv1）起超越该零额外样本基线。

## 2. 经核实的局部解析与反常发现（供下轮补证）
1. **ReLU 神经元宽度 $m$ 主导插值阈值（推翻线性 $d_\xi/n=1$）**
   - 来源：[verify_step1_results.json](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/input_bundle/verify_step1_results.json) 与 [verify_step1b_results.json](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/input_bundle/verify_step1b_results.json)。
   - `sweep_A` 中 $d_\xi=50$（$\delta_\xi=0.05$）在 $m=512$ 下仍 `src_conf=100%`；`capacity_sweep`（$n=2000, d_\xi=32$）实测 $m=4$（$\alpha_{\text{cap}}=0.064$）`src_conf=69.06%`，至 $m=32$（$\alpha_{\text{cap}}=0.512$）达 `100.00%`。
2. **合并感受野的均值门控交互与跨块交互构成**
   - 来源：[verify_step2_results.json](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/input_bundle/verify_step2_results.json)。
   - `MergedRF_Layer` 上闭式一维高斯积分对一阶均值项吻合：`emp_mean_gain=3.2037` vs `th=3.2031`，`emp_yc_interaction=+0.1062` vs `th=+0.1047`。
   - 跨块总交互 `var_xbot_interaction=0.3056`（占 `E[dz^2]` 的 `2.77%`），但一阶 `yc` 符号差仅解释极小部分，主体来自样本噪声 $\xi_{\text{bot}}$ 门控异质性。
3. **有效研究缺口（Next-Loop Focus）**
   - 若补齐：**正确量纲 $\kappa_\xi=\sigma_\xi^2/n$**、**显式含宽度 $m$ 与自洽高斯门控核的鞍点方程**（修复 $\kappa_\xi=0.08$ 的 `84.29% vs 50.83%` 失配）、**$\mathcal{R}_{\text{gate}}$ 方差解析式**，以及**`d_true` 消融与 `warm 100` 对比的持久化 JSON**，则可形成以“记忆场同时致盲训练罚项与训练侧擦除 + 空腔可恢复性 + 谱坍缩下的 $\Sigma^{-1}\hat{d}$ 鸿沟”为核心的坚实贡献。
