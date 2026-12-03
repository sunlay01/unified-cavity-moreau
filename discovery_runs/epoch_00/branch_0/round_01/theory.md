# 神经元门控双原型凝聚与二维空腔 Moreau 鞍点理论（R1 修正版）

## 1. 符号定义与微观模型
考虑 $n$ 个源域样本 $(X^{(a)}, y_a, e_a)$（$y_a \in \{\pm 1\}$，$e_a \in \{0,1\}$ 各半）：
$$X^{(a)} = (\gamma_c \tilde{y}_c^{(a)},\, \gamma_s s^{(a)},\, \xi^{(a)}), \quad \Pr(\tilde{y}_c = -y)=\eta_c,\;\; \Pr(s = y \mid e)=p_e,\;\; \xi^{(a)} \sim \mathcal{N}\!\left(0, \frac{\sigma_\xi^2}{d_\xi} I_{d_\xi}\right).$$
无量纲控制参量为 $\kappa_\xi := \sigma_\xi^2 / n$ 与 $\beta_\xi := n / d_\xi$。宽度为 $m$、固定平衡读出 $v_i = \pm 1/\sqrt{m}$ 的 ReLU 网络 $f(X) = \sum_{i=1}^m v_i \operatorname{relu}(w_i^\top X)$ 最小化 V-REx 目标：
$$\mathcal{J} = \frac{1}{2}(R_0 + R_1) + \lambda(R_0 - R_1)^2 + \frac{\mu_{L_2}}{2}\sum_{i=1}^m \|w_i\|_2^2, \qquad R_e = \mathbb{E}_{a|e}[\log(1 + e^{-y_a f(X^{(a)})})].$$

## 2. 对 `round_00` 与 `input_bundle/` 的精确纠偏
1. **修正 Moreau 拐点包络梯度（Envelope Theorem）**：`round_00` 使用硬指示 $\mathbf{1}\{\mu_\pm + z_\pm^* > 0\}$ 计算信号梯度，在 ReLU 拐点边界 $\mu_\pm + z_\pm^* = 0$ 处丢失亚梯度。设 $M_a(\mu) = \min_z \{q_{e_a}\ell(y_a f(\mu+z)) + \frac{1}{2}(z-z^{\text{cav}})^\top V^{-1}(z-z^{\text{cav}})\}$，由包络定理恒有精确光滑梯度：
   $$\nabla_{\mu} M_a(\mu) = -V^{-1}(z^{(a)*} - z^{\text{cav}}) = -V^{-1}\nu^{(a)}.$$
2. **修正负对偶权重与去除人为截断**：移除 `round_00` 中 `np.clip(q0, -12, 14)` 与 `qv < 0` 时丢弃损失项的错误分支；当 $q_e < 0$ 时仅保留满足局部二阶凸性 $V^{-1} + q_e \nabla^2 \ell \succ 0$ 的可行象限，$\kappa_\xi = 0$ 直接求解原问题极小值。
3. **消除 OOD 指示函数的高斯积分混叠**：`round_00` 用 9×9 离散节点直接求 $\mathbf{1}\{y f(z^{\text{cav}}) > 0\}$ 期望，在 $|\mu_\pm| \lesssim \sqrt{Q_{00}}$ 处产生巨大阶跃混叠；改用条件高斯解析 CDF 降维为光滑 1D 积分。
4. **去除初稿 `0.5` 冻结门控与硬截断**：继承对 `verify_step1b`（常数 `0.5` 门控与 `max(0.05, 1-n/d_xi)`）和 `verify_step3`（正交噪声迹 $\operatorname{Tr}(P_{\perp}\Sigma_{\text{noise}})$）的修正。

## 3. 显式假设清单（A1–A6）与可证伪观测量
- **A1（双原型 ReLU 凝聚，根假设）**：当 $d_\xi > n/2$ 且 $\kappa_\xi/\mu_{L_2}$ 未触发多模分裂时，正/负读出神经元分别凝聚为 $w_i = \frac{2}{\sqrt{m}} W_\pm$，L2 代价为 $\mu_{L_2}(\|W_+\|^2 + \|W_-\|^2)$。*证伪观测量*：权重参与比 $\text{PR}_+, \text{PR}_-$（$\kappa_\xi \le 0.08$ 时 $\text{PR} \le 1.23$）。
- **A2（V-REx Legendre-Fenchel 对偶）**：$\frac{1}{2}(R_0+R_1)+\lambda(R_0-R_1)^2$ 的稳态满足 $q_0 = 1 + 4\lambda(R_0-R_1)$、$q_1 = 2 - q_0$。*证伪观测量*：分环境经验风险差 $R_0 - R_1$。
- **A3（比例极限二维空腔 Moreau 约化，根假设）**：$n, d_\xi \to \infty$（$\beta_\xi, \kappa_\xi$ 固定）下，$(W_{+,\perp}^\top \xi^{(a)}, W_{-,\perp}^\top \xi^{(a)}) = z^{\text{cav}} + \nu^{(a)}$，$z^{\text{cav}} \sim \mathcal{N}(0, Q)$，由 2D Moreau 近端算子与自洽方程闭合：
  $$Q = \beta_\xi\,\mathbb{E}\bigl[\nu^{(a)}(\nu^{(a)})^\top\bigr], \qquad V = \frac{\kappa_\xi}{2\mu_{L_2}}\left((1-\beta_\xi)I_2 + \beta_\xi\,\mathbb{E}\!\left[\frac{\partial z^{(a)*}}{\partial z^{\text{cav}}}\right]\right).$$
  *证伪观测量*：跨 $n$ 标度不变的 $\operatorname{Tr}(Q)$ 及冲突组 Onsager 场 $\nu_{\text{conf}}$。
- **A4（小维数 Cover 容量边界）**：当 $d_\xi < n/2$ 且 $\alpha_{\text{cap}} = m d_\xi / n > 1/2$ 时，双原型无法插值而发生神经元多模分裂；闭式模型仅适用 $d_\xi > n/2$。*证伪观测量*：$d_\xi=50, n=1000$ 时 $\text{PR} > 2$。
- **A5（感受野高斯门控积分）**：分离卷积+GAP 跨块交互为 $0$；合并感受野层由 $\mathbb{E}[\operatorname{relu}(\mu+\sigma Z)] = \mu\Phi(\mu/\sigma) + \sigma\phi(\mu/\sigma)$ 闭合。*证伪观测量*：核心调制捷径交互项。
- **A6（空腔角度收敛与秩 1 逆协方差放大）**：无记忆空腔池上 $\cos^2(\hat{d}_{\text{cav}}, d_{\text{pop}}) = \frac{\|d_{\text{pop}}\|^2}{\|d_{\text{pop}}\|^2 + \frac{4}{N_{\text{val}}}\operatorname{Tr}(P_{\perp d_{\text{pop}}}\Sigma_{\text{noise}})}$，斜投影漏泄由 $(\lambda_1/\lambda_\perp)\sin\angle(\hat{d}, d_{\text{true}})$ 控制。*证伪观测量*：随 $N_{\text{val}}$ 变化的余弦与斜投影误差。

## 4. 边界特例自检与局部不可行声明
1. **$\kappa_\xi \to 0$（MLP 欠记忆极限）**：$V, Q, \nu \to 0$，V-REx 压低捷径至 $\eta_c=0$ 时 OOD $=100\%$，$\eta_c=0.15$ 时 OOD $=85\%$。注：`cancel_ratio` $= -\Delta_e u_{\text{tr}}/\Delta_e s_{\text{tr}}$ 在 $\kappa_\xi=0$ 极限理论值为 $0$，但有限样本下 $\Delta_e s_{\text{tr}} \approx 0.05$ 接近 $\tilde{y}_c$ 抽样涨落，实测呈 $0/0$ 病态比值涨落。
2. **高记忆比分裂区间（$\kappa_\xi/\mu_{L_2} \gg 1$，如 $\kappa_\xi=0.80$）**：实测 $\text{PR}_+,\text{PR}_-$ 升至 $1.31$–$1.38$（神经元在 $\xi$ 空间分裂分化），导致原型聚合迹 $\operatorname{Tr}(Q_{\text{proto}})=0.72$ 低于总正则能对应值 $0.88$、$\nu_{\text{conf}}$ 实测 $1.95$ 低于严格双原型预测 $2.26$，属 A1 局部失效边界。
3. **零边际敏感区（$\gamma_s=1.8, \kappa_\xi=0.04$）**：严格全局鞍点给出 $\gamma_c w_c - \gamma_s w_s \approx +0.03$（紧邻 $0$ 决策面），而有限宽多神经元 Adam 预热易滞留于略高能量 $\mathcal{J}$ 的高边际分支，造成跨种子/跨宽度 OOD 跳变，模型保留严格全局鞍点预测而不做经验拟合。
