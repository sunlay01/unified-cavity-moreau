# 神经元门控双原型凝聚与二维空腔 Moreau 鞍点理论（零自由参数闭合）

## 1. 符号定义与微观模型
考虑 $n$ 个源域样本 $(X^{(a)}, y_a, e_a)$（$y_a \in \{\pm 1\}$，$e_a \in \{0,1\}$ 各半），输入分解为正交信号与 $d_\xi$ 维个体背景噪声：
$$X^{(a)} = (\gamma_c \tilde{y}_c^{(a)},\, \gamma_s s^{(a)},\, \xi^{(a)}), \quad \Pr(\tilde{y}_c = -y)=\eta_c,\;\; \Pr(s = y \mid e)=p_e,\;\; \xi^{(a)} \sim \mathcal{N}\!\left(0, \frac{\sigma_\xi^2}{d_\xi} I_{d_\xi}\right).$$
无量纲控制参量为**记忆磁化率** $\kappa_\xi := \sigma_\xi^2 / n$ 与**样本维数比** $\beta_\xi := n / d_\xi$。宽度为 $m$、固定平衡读出 $v_i = \pm 1/\sqrt{m}$ 的 ReLU 网络 $f(X) = \sum_{i=1}^m v_i \operatorname{relu}(w_i^\top X)$ 最小化 V-REx 目标：
$$\mathcal{J} = \frac{1}{2}(R_0 + R_1) + \lambda(R_0 - R_1)^2 + \frac{\mu_{L_2}}{2}\sum_{i=1}^m \|w_i\|_2^2, \qquad R_e = \mathbb{E}_{a|e}[\log(1 + e^{-y_a f(X^{(a)})})].$$

## 2. 剔除原初稿 Bug 与数学跳步
1. **补齐双原型 $L_2$ 因子 $2$**：若正负组各自凝聚为 $w_i = \frac{2}{\sqrt{m}} W_\pm$，则 $f(X) = \operatorname{relu}(W_+^\top X) - \operatorname{relu}(W_-^\top X)$，真实权重衰减为 $\mu_{L_2}(\|W_+\|_2^2 + \|W_-\|_2^2)$（比 `verify_step1b` 中 `0.5*uc^2/0.5` 多出精确因子 $2$，且允许 $W_+ \neq -W_-$ 非对称解）。
2. **去除 `0.5` 常数门控冻结与 `max(0.05, 1-n/d_xi)` 启发式截断**：真实冲突样本在 $\kappa_\xi=0.08$ 处呈现门控自洽半闭（$W_+^\top X_{\text{sig}} \approx 0$），必须用二维 Moreau 近端算子求解门控雅可比 $\mathbb{E}[\partial z^*/\partial z^{\text{cav}}]$，无需任何硬截断。
3. **修正 `verify_step1b` Train-LEACE 标签与 `verify_step3` 正交噪声迹**：`verify_step1b` 将未按 $y$ 变号的 `z_ind` 传给 LEACE，在对称极限下 $\hat{d} \perp v_{\text{head}}$；真实 `WithinY-LEACE` 须用类条件环境差。`verify_step3` 的 `cos_th` 用总迹 $\operatorname{Tr}(\Sigma_{\text{noise}})$ 高估了角度噪声，真角度扰动仅来自正交投影迹 $\operatorname{Tr}(P_{\perp d_{\text{pop}}} \Sigma_{\text{noise}})$。

## 3. 显式假设清单（A1–A6）与可证伪观测量
- **A1（双原型 ReLU 凝聚，根假设）**：当 $d_\xi > n/2$ 时，正/负读出组神经元分别凝聚为单个原型 $W_+, W_-$。*证伪观测量*：正负神经元权重参与比 $\text{PR}_+, \text{PR}_-$（实测 $\kappa \le 0.08$ 时 $\text{PR} \in [1.02, 1.10]$，而在 $d_\xi < n/2$ 或 $\kappa \ge 0.25$ 时增至 $1.4 \sim 10$）。
- **A2（V-REx Legendre-Fenchel 对偶）**：$\frac{1}{2}(R_0+R_1)+\lambda(R_0-R_1)^2$ 等价于权重 $q_0 = 1 + 4\lambda(R_0-R_1)$、$q_1 = 2 - q_0$ 的加权鞍点；当 $q_0 < 0$ 且曲率满足 $V^{-1}+q_0\nabla^2\ell \succ 0$ 时取局部驻点分支。*证伪观测量*：源域分环境经验风险差 $R_0 - R_1$ 与对偶权重符号。
- **A3（比例极限二维空腔 Moreau 约化，根假设）**：$n, d_\xi \to \infty$（$\beta_\xi, \kappa_\xi$ 固定）下，$(W_{+,\perp}^\top \xi^{(a)}, W_{-,\perp}^\top \xi^{(a)}) = z^{\text{cav}} + \nu^{(a)}$，其中 $z^{\text{cav}} \sim \mathcal{N}(0, Q)$，近端位移 $\nu^{(a)} = z^{(a)*} - z^{\text{cav}}$ 满足二维 Moreau 算子与自洽方程：
  $$z^{(a)*} = \arg\min_{z \in \mathbb{R}^2}\left\{q_{e_a}\ell\bigl(y_a[\operatorname{relu}(\mu_{+,a}+z_+)-\operatorname{relu}(\mu_{-,a}+z_-)]\bigr) + \frac{1}{2}(z-z^{\text{cav}})^\top V^{-1}(z-z^{\text{cav}})\right\},$$
  $$Q = \beta_\xi\,\mathbb{E}\bigl[\nu^{(a)}(\nu^{(a)})^\top\bigr], \qquad V = \frac{\kappa_\xi}{2\mu_{L_2}}\left((1-\beta_\xi)I_2 + \beta_\xi\,\mathbb{E}\!\left[\frac{\partial z^{(a)*}}{\partial z^{\text{cav}}}\right]\right).$$
  *证伪观测量*：测试集噪声方差 $\operatorname{Var}(z^{\text{te}}-z^{\text{te}}_{\text{sig}}) \leftrightarrow \operatorname{Tr}(Q)$ 及冲突样本 Onsager 反应场 $\nu_{\text{conf}}$。
- **A4（小维数 Cover 容量边界诚实声明）**：当 $d_\xi < n/2$ 且 $\alpha_{\text{cap}} = m d_\xi / n > 1/2$ 时，2 个原型无法插值，神经元必须在 $\xi$ 空间对称破缺分裂；本闭式模型严格适用于 $d_\xi > n/2$ 凝聚相，小 $d_\xi$ 多模分裂超出双原型闭合范围。*证伪观测量*：$d_\xi=50, n=1000$ 下 $\text{PR}_p=9.38$。
- **A5（跨块感受野高斯门控积分）**：局部卷积+GAP 跨块交互恒为 $0$；合并感受野层满足闭式高斯期望 $\mathbb{E}[\operatorname{relu}(\mu+\sigma Z)] = \mu\Phi(\mu/\sigma) + \sigma\phi(\mu/\sigma)$。*证伪观测量*：对偶核下捷径半差 $\Delta_s f$ 对 $\tilde{y}_c = \pm 1$ 的条件均值差。
- **A6（空腔角度收敛与秩 1 逆协方差病态放大）**：在无记忆空腔池 $N_{\text{val}}$ 上，$\cos^2(\hat{d}_{\text{cav}}, d_{\text{pop}}) = \frac{\|d_{\text{pop}}\|^2}{\|d_{\text{pop}}\|^2 + \frac{4}{N_{\text{val}}}\operatorname{Tr}(P_{\perp d_{\text{pop}}}\Sigma_{\text{noise}})}$；斜投影误差由谱各向异性放大因子 $(\lambda_1/\lambda_\perp)\sin\angle(\hat{d}, d_{\text{true}})$ 控制。*证伪观测量*：随 $N_{\text{val}}$ 变化的 $\cos(\hat{d}, d_{\text{true}})$ 与 OOD 精度。

## 4. 核心推导与边界特例自检
1. **极限一（$\kappa_\xi \to 0$，MLP 欠记忆相）**：$V \to 0,\, Q \to 0,\, \nu^{(a)} \to 0$，预激活退化为纯信号 $\mu_{\pm, a}$，V-REx 迫使 $R_0 \approx R_1$，在 $\eta_c = 0$ 时捷径归零（OOD $\to 100\%$），$\eta_c > 0$ 时收束到无记忆补偿极限（OOD $= 1 - \eta_c = 85\%$）。
2. **极限二（$\kappa_\xi / \mu_{L_2} \gg 1$，插值致盲相）**：$\beta_\xi < 2$ 下 Jacobian $\mathbb{E}[\partial z^*/\partial z^{\text{cav}}]$ 仅在激活通道衰减，$V \to \frac{\kappa_\xi}{2\mu_{L_2}}(1-\beta_\xi/2)I_2$，冲突样本被 Onsager 场 $\nu_{\text{conf}} > 0$ 吸收，致使 $R_0 \approx R_1 \to 0$，捷径比 $u_s/u_c$ 超过 $1$，OOD 跌破 $50\%$，同时训练集 $\Delta_e u_{\text{tr}} \approx -\Delta_e s_{\text{tr}}$ 污染线性擦除。
3. **局部不可行坦白**：当 $\kappa_\xi \ge 0.25$（$\kappa_\xi/\mu_{L_2} \ge 12.5$）时，实测宽网络 $\text{PR}_p$ 从 $1.08$ 升至 $1.43$（少量神经元分化专攻双冲突样本），使实测 `src_conf_acc`（$98.6\%$）与 OOD（$36.9\%$）高于严格双原型预测（$86.1\%$ 与 $27.2\%$），理论绝不添加经验修正以如实保留此有限宽分裂偏差。
