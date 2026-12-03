# 预投稿先验文献、推导与数据一致性审计 (`literature_map.md`)

## 1. 文献引用核查与直接撞车 / 已知现象包装排查
- **FeAT (Chen et al., NeurIPS 2023, `arXiv:2304.11327v2`) 原文核对**：
  - 核对本地 `feat.txt`、`D.2.txt`、`D.4.txt`，稿件对核心假设的批评基本属实：Theorem 4.1/D.1、Prop 4.3/D.9、Cor 4.4 均设线性激活 $\psi(x)=x$；附录 `D.2.3` 诉诸 NTK 早期线性等价（Hu et al. [30]）；`D.4.txt` 中 Prop D.9 仅证明切换后单步 $t_1 \to t_1+1$ 符号（$\gamma_{j,r,1}(t_1+1)>\gamma_{j,r,1}(t_1)$ 且 $\gamma_{j,r,2}(t_1+1)<\gamma_{j,r,2}(t_1)$）。*核实瑕疵*：`D.2.txt` 中并无“脚注 4”文本。
- **漏引的重大直接撞车文献（需降格为已知引理，禁止包装为新定理）**：
  1. **Sagawa et al. (ICML 2020, *An Investigation of Why Overparameterization Exacerbates Spurious Correlations*)**：已在高维信号+噪声最小范数插值模型下证明“记忆少数冲突样本的范数代价小于放弃多数捷径信号”。定理 2 推论 A（$\kappa_\xi > \frac{1-\bar{p}}{\bar{p}}\gamma_s^2$ 时保留 $m_s^*>0$）是该机制在 V-REx 下的直接特例重述。
  2. **零损失致盲 IRMv1/V-REx**：Rosenfeld et al. (ICLR 2021)、Kamath et al. (ICML 2021)、Lin et al. (ICLR 2022, BIRM) 等早已指出过参数化插值使各环境经验风险 $R_e \to 0$，导致不动点处不变性罚项平凡归零。
- **已知现象 / 经典定理的新词包装**：
  - $\alpha_{\text{cap}} = \frac{md_\xi}{n} = \frac{1}{2}$ 实为 **Cover (1965) / Baum (1988) / Barkai-Seung-Sompolinsky (1992)** 经典委员会机/ReLU 存储容量界，非新发现，且稿件既无推导也未在代码中实现。
  - 隐藏层 $\lambda_1/\lambda_\perp \sim 100$、`top1_frac = 95.44%`（`PR = 1.098`）属 **Neural Collapse (Papyan et al., PNAS 2020)** 与隐式低秩偏置；定理 4 校准版声称的 $(\lambda_1/\lambda_\perp)\delta$ 放大量，是 **LEACE (Belrose et al., NeurIPS 2023)** 下病态协方差求逆 $\Sigma^{-1}\hat{d}$ 的初等矩阵微扰上界。
  - 定理 3 的 `relu_gaussian_expectation` 与局部 vs 全局感受野分解，属 **Price 定理 / Arc-Cosine 核 (Cho & Saul, NeurIPS 2009)** 标准一维高斯积分。

## 2. 推导、代码实现与原始 JSON 一致性核查
- **致命量纲矛盾**：`submission_under_audit.md` L23 定义 $\kappa_\xi := \sigma_\xi^2 d_{\text{eff}}/n$、L92 写 $\kappa_\xi = \sigma_\xi^2 d_\xi / n$，但 L113 与 `verify_step1_onsager_bifurcation.py` L5、`verify_step1b_exact_crossover.py` L4/L222 均按 $\kappa_\xi = \sigma_\xi^2 / n$ 运行（且按 L19 $\xi^{(a)}\sim\mathcal{N}(0, \frac{\sigma_\xi^2}{d_\xi}I_{d_\xi})$ 仅 $\sigma_\xi^2/n$ 量纲正确，L23/L92 多乘了 $d_\xi=3000$）。
- **定理 1–2 代码缺项与中段失配**：
  - `verify_step1_onsager_bifurcation.py` 按 $d_\xi \le n$ 判别，在 `sweep_A`（$d_\xi \le 900$）彻底失准（预测 OOD `85.0%` vs 实测 `43.0%–45.5%`）。
  - `verify_step1b_exact_crossover.py` L22–96 的 `solve_unified_saddle_point` **未接收宽度 `width` ($m$) 参数**，仍用固定系数 `0.5`（`kc2=0.5*gamma_c**2`）与人为截断 `mp_factor = max(0.05, 1.0 - n / d_xi)`；其 `capacity_sweep`（L237–250）完全没有理论预测值。
  - `saddle_point_sweep` 数值与 L117–123 表格一致，但中段失配显著：$\kappa_\xi=0.08$ 时理论 OOD `84.29%` vs 实测 `50.83%`、`us/uc` `0.45` vs `1.38`；且 `cancel_ratio` 全程偏差（$\kappa_\xi=0$: `0.00` vs `0.61`；$\kappa_\xi=0.08$: `0.61` vs `1.12`）。L175“含自洽高斯门控核的统一鞍点方程”在正文与代码中均尚未实现。
- **定理 3 代码缺失方差项**：`verify_step2_gate_receptive_field.py` L51–53 定义了未使用的 `z_grid, w_grid`，`exact_analytical_gate_interaction` 仅计算均值增益 `mean_gain`（`3.2031` vs `3.2037`）和一阶符号差 `yc_interaction`（`0.1047` vs `0.1062`），并未计算正文 L74 所写的方差 $\mathcal{R}_{\text{gate}}$；L143 的 `2.77% (+0.3056)` 纯为实测 `var_xbot_interaction`（`th=None`）。
- **定理 4 偏离 BBP 且存在无 JSON 支撑数值**：
  - `verify_step3_bbp_resnet18_sweep.py` L167 的 `cos_th` 实为样本均值误差初等公式 $\cos(\hat{d},d_{\text{true}}) \propto \sqrt{\|d_{\text{pop}}\|^2/(\|d_{\text{pop}}\|^2+\frac{4}{N_{\text{val}}}\text{tr}(\Sigma_{\text{noise}}))}$，未使用 BBP 阈值 $\tau>\sqrt{\beta}$；且 `PR_noise = 1.42–1.44` 表明未发生高维谱淹没。
  - **无 bundle 内 JSON 支撑的数据**：L159 `reg=0.1` 达 `60.7%`/`61.0%`（脚本仅跑 `reg_rmt=0.0894`）；L165 `51.8%` 仅引用 `/tmp/unpersisted_ephemeral_logs/task-238.log`；L160 真反事实斜投影 `71.7%/71.2%/8.5%` 不在 JSON 中（JSON `oracle_digit_leace` 实为 `42.57%/43.17%`）；L200 `72.9%` 不在 JSON 中（`warm 100` `core_acc=70.43%`，全表最高 `71.53%`）。
  - **轻微四舍五入出入**：L159 `N=4000` 换数字改判率均值应为 `(23.53%+21.93%)/2 = 22.73%`（误写 `22.5%`）；L155 训练集 `LEACE` 改判率 JSON 均值为 `54.12%`（IRMv1 `54.27%` / V-REx `53.97%`，正文写 `54.5%`）。L155 基线 `cos=0.55` 在 `audit_resnet18_cifarmnist.py` 中未直接输出。

## 3. 已知引理武器库 vs 真实可保留贡献（True Novel Gap）
- **可直接借用的成熟工具**：Cao & Gu (2022) 信号–噪声正交分解；Sagawa et al. (2020) 过参数化最小范数记忆权衡；Rosenfeld (2021) / BIRM (2022) 零损失致盲观察；Cover / Barkai-Seung-Sompolinsky (1992) 容量阈值；Cho & Saul (2009) 高斯 ReLU 积分；Papyan (2020) Neural Collapse；Belrose (2023) LEACE 算子。
- **真实可保留学术增量（未撞车、值得补全证明）**：
  1. **样本记忆反应场对训练集概念擦除的反号污染机制**：同一训练记忆场 $\nu_{i,a}$ 不仅致盲训练期不变性罚项，还使训练集表观类条件协方差满足 $\Delta_e u_{\text{train}} \approx -\Delta_e s_{\text{train}}$，从而令**训练侧后验概念擦除 (`LEACE`) 同样失明**（`42.2%`），而无记忆同分布空腔样本池可恢复方向至 `cos=0.9997`（OOD `60.6%`）。（这直接反驳了 FeAT Prop 4.3“只要核心特征已学出则不变性算法/重训有效”的乐观结论。）
  2. **秩 1 谱坍缩下的斜投影病态放大缺口**：解释为何在 ResNet-18（`top1_frac=95.4%`, `PR=1.10`）上即使未记忆样本池恢复 $\cos(\hat{d}, d_{\text{true}})=0.9997$（偏角仅 `1.4°`），斜投影 $\Sigma^{-1}\hat{d}$ 仍因高谱条件数放大正交微扰而与核心上限（`~71%`）存在 `~10 pp` 鸿沟。
  3. **待补全硬缺口**：必须修正 $\kappa_\xi$ 量纲，推导出真正含神经元数 $m$（体现 $\alpha_{\text{cap}}$）与自洽高斯门控开启率的鞍点方程，消除 $\kappa_\xi=0.08$ 中段失配；并补齐定理 3 方差解析式与定理 4 临时日志实验的持久化复现脚本。
