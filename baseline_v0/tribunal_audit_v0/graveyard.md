# Falsified Hypotheses Graveyard

> 记录本次终审裁决证伪、代码/公式 Bug、无持久化 JSON 支撑数据、文献误引及已知现象黑话包装，严禁后续轮次复发或原样投稿。

## 1. 致命数学、量纲与代码实现错误
1. **$\kappa_\xi$ 量纲 3000 倍矛盾**：`submission_under_audit.md` L23 定义 $\kappa_\xi := \sigma_\xi^2 d_{\text{eff}}/n$、L92 写 $\kappa_\xi = \sigma_\xi^2 d_\xi/n$，但 L19（$\xi \sim \mathcal{N}(0, \frac{\sigma_\xi^2}{d_\xi}I)$）、L113 及 `verify_step1`/`verify_step1b` 均按 $\kappa_\xi = \sigma_\xi^2/n$ 运行（相差 $d_\xi=3000$ 倍）。
2. **定理 2 KKT 变分式（L64）多乘 $m$ 与硬阈值（L65）被证伪**：
   - L64 将 $\kappa_\xi \|\alpha\|_2^2$ 错置于 $\sum_{i=1}^m$ 内，使其范数代价被宽度 $m$ 放大；
   - L65 声称仅当 $\kappa_\xi > \frac{1-\bar{p}}{\bar{p}}\gamma_s^2 = 0.2541$ 才保留 $m_s^*>0$，但 KKT 数值求解显示 $\kappa_{\text{eff}}=0.10 < 0.2541$ 时仍有 $u_s=0.4412 > u_c=0.4032 > 0$，不存在该硬分岔阈值。
3. **`solve_unified_saddle_point` 缺项与中段失配**：[verify_step1b_exact_crossover.py](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/input_bundle/verify_step1b_exact_crossover.py) L22–96 未接收 `width` ($m$)，固定 `kc2=0.5*gamma_c**2` 与硬截断 `mp_factor=max(0.05, 1-n/d_xi)`；`capacity_sweep` 无任何理论预测。在 $\kappa_\xi=0.08$ 处 `ood_pred=84.29%` vs 实测 `50.83%`、`us/uc=0.446` vs `1.381`，`cancel_ratio` 全程偏差（$\kappa_\xi=0$: `0.00` vs `0.611`）。L175“含自洽高斯门控核的统一鞍点方程”纯属未实现宣称。
4. **`verify_step1` 线性 Wishart 阈值失效与 `contam_pred` 数值爆炸**：[verify_step1_onsager_bifurcation.py](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/input_bundle/verify_step1_onsager_bifurcation.py) L47–49 按 $d_\xi \le n$ 判别，在 `sweep_A`（$d_\xi=50..900$）预测 OOD `85.0%` 实测仅 `42.97%–45.52%`（`src_conf=100%`）；且 L110–111 分母 `du_train + ds_train` 近乎抵消，导致 `contam_pred` 爆至 `1.05e11–1.88e11`（实测仅 `5.31–11.69`）。
5. **定理 3 方差公式未实现且“局部 RF 可线性擦除”推论被证伪**：[verify_step2_gate_receptive_field.py](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/input_bundle/verify_step2_gate_receptive_field.py) L51–53 定义了未使用的 `z_grid, w_grid`，未算 L74 方差 $\mathcal{R}_{\text{gate}}$；`LocalPatch_ConvGAP` 虽 `s_het_xbot_ratio=0.0`，但因权重共享其 Oracle 斜投影仅 `48.51%`，反低于 `MergedRF_Layer` 的 `67.79%`，直接否决“分离感受野即保证线性擦除成功”的推论。
6. **定理 4 公式非 BBP 相变**：[verify_step3_bbp_resnet18_sweep.py](file:///Users/sunlay/.gemini/antigravity/scratch/dual-loop-research/projects/pre_claude_audit_only/input_bundle/verify_step3_bbp_resnet18_sweep.py) L167 `cos_th` 为初等样本均值方差公式，未用 $\tau > \sqrt{\beta}$ 阈值，且 `PR_noise=1.42–1.44` 无谱淹没。

## 2. 无 bundle JSON 支撑或失真数值（禁止引用）
- L159 `N=4000` `reg=0.1` 达 `60.7% / 61.0%`（脚本仅跑 `reg_rmt=0.0894` 得 `60.03% / 60.60%`）；
- L160 真反事实斜投影 `71.7% / 71.2% / 8.5%`（JSON 中 `oracle_digit_leace` 实为 `42.57% / 43.17%`）；
- L165 `51.8%` 仅引用 `/tmp/unpersisted_ephemeral_logs/task-238.log`，bundle 内无脚本与 JSON；
- L200 `72.9%`（JSON `warm 100` `core_acc=70.43%`，全表最高 `71.53%`）及 L155 基线 `cos=0.55` 均无来源；
- L159 改判率误写 `22.5%`（JSON 均值 `(23.53%+21.93%)/2=22.73%`）；L155 误写 `54.5%`（JSON `leace_0.01` 均值 `54.12%`）。

## 3. 文献误引、撞车降格与黑话剥皮
- **文献误引**：L198 声称 FeAT `D.2.txt` “脚注 4”存在特定论述，核查原文件（46,081 字节）无此脚注。
- **直接撞车（须降格为引理）**：定理 2 推论 A 撞车 Sagawa et al. (ICML 2020)；零损失致盲 IRMv1/V-REx 撞车 Rosenfeld et al. (ICLR 2021) / BIRM (ICLR 2022)。
- **经典定理/已知现象包装**：$\alpha_{\text{cap}}=md_\xi/n=1/2$ 即 Cover (1965) / Barkai-Seung-Sompolinsky (1992) 容量界；`relu_gaussian_expectation` 即 Price 定理 / Cho & Saul (2009) Arc-Cosine 核；`top1_frac=95.44%`、`PR=1.098` 即 Papyan et al. (2020) Neural Collapse；$(\lambda_1/\lambda_\perp)\delta$ 为 Belrose et al. (2023) LEACE 下的初等 $\Sigma^{-1}$ 微扰界。
