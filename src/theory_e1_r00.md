# 统一欠记忆与过参数化插值的二维空腔 Moreau-V-REx 理论（B0.S0 重修）

## 1. 符号定义与目标函数
考察两层固定读出 ReLU 网络 $f(x)=\sum_{i=1}^m v_i\operatorname{ReLU}(w_i^\top x)$，读出权重均衡固定为 $v_i = \pm m^{-1/2}$（正负各半）。输入 $x = (\gamma_c y_c,\, \gamma_s s,\, \xi) \in \mathbb{R}^{2+d_\xi}$，其中标签 $y \in \{\pm 1\}$ 等概率，核心翻转率 $\eta_c = \mathbb{P}(y_c=-y)$，环境 $e\in\{0,1\}$ 中捷径对齐率 $\mathbb{P}(s=y\mid e)=p_e$，高维非结构噪声 $\xi \sim \mathcal{N}(0, \frac{\sigma_\xi^2}{d_\xi} I_{d_\xi})$。定义比例极限控制参量：
$$\beta_\xi = \frac{n}{d_\xi}, \qquad \kappa_\xi = \frac{\sigma_\xi^2}{n}, \qquad q_0 = 1 + 4\lambda(R_0 - R_1), \qquad q_1 = 2 - q_0.$$
V-REx 极小化经验风险与正则目标：
$$\mathcal{J}(W) = \frac{1}{2}(R_0 + R_1) + \lambda (R_0 - R_1)^2 + \frac{\mu_{L_2}}{2}\sum_{i=1}^m \|w_i\|_2^2, \qquad R_e = \mathbb{E}_{a|e}\bigl[\log(1 + e^{-y_a f(x^{(a)})})\bigr].$$

## 2. 对 Epoch 00 遗留缺陷的精确修复
1. **隔离环境纯标准库闭合**：去除对第三方库 `numpy` 的依赖，改以纯标准库实现 Gauss-Hermite 节点权值（牛顿求根）、2×2 本征分解与全理论求解，根除隔离沙箱导入失败导致的 `GateRecomputedPred=nan`。
2. **`_prox_2d_exact` 负对偶权重 `qv < 0` 全分支求解**：对 $q\ell(yf(z)) + \frac{1}{2}(z-z^{\text{cav}})^\top V^{-1}(z-z^{\text{cav}})$ 解除 `qv >= 0` 的人造门限，完整纳入原点拐角 $(-\mu_+,-\mu_-)$ 及两条坐标轴边界射线（$z_+=-\mu_+$、$z_-=-\mu_-$）；对一维子问题在 $q a \le -4$ 非凸区间按拐点 $\pm F_c$（$1+q a\sigma(1-\sigma)=0$）分段执行带括号二分牛顿求根，精确找到全部局部凸极小。
3. **阻尼对偶权重收敛与零边际分类一致化**：将固定大步长 `q0` 更新修正为小阻尼平滑更新以消除 `lam=50` 极限环振荡；在 OOD 与源域冲突精度积分中采用与二分类判别一致的 $(f>0)\equiv(y>0)$ 约定（双 ReLU 同关 $f=0$ 时按 $\hat{y}=-1$ 计入），消除 $\kappa_\xi \in [0.05,0.08]$ 过渡区约 $0.05\text{–}0.09$ 的系统低估。
4. **去除病态 `cancel_ratio` 并引入 Patch-CNN 与 LEACE 闭式预言**：剔除分母 `ds_tr -> 0` 引发 `0/0` 涨落的 `cancel_ratio`，拆分为 `du_tr` 与 `ds_tr`；由第一性原理将 `MergedReceptiveFieldNet` 映射为无惩罚 2D Moreau 鞍点计算 `mean_gain`/`yc_interaction`，并在 2-原型表示上给出训练集 vs 未记忆空腔池类条件环境对比度衰减比 `leace_u_ratio = ||U_train||_F / ||U_cavity||_F`。

## 3. 显式假设清单（A1–A6）与可证伪观测量
- **A1（双原型 ReLU 凝聚，根假设）**：当 $d_\xi > n/2$ 且 $\kappa_\xi/\mu_{L_2}$ 低于多模分裂阈值时，正/负读出神经元凝聚为 $w_i = \frac{2}{\sqrt{m}} W_\pm$，$L_2$ 代价化为 $\mu_{L_2}(\|W_+\|^2+\|W_-\|^2)$。*证伪观测量*：正负读出权重参与比 $\mathrm{PR}_+, \mathrm{PR}_-$（$\kappa_\xi \le 0.08$ 时实测 $\mathrm{PR} \le 1.13$）。
- **A2（V-REx Legendre-Fenchel 对偶）**：稳态满足 $q_0 = 1 + 4\lambda(R_0-R_1)$、$q_1 = 2 - q_0$；当 $q_e < 0$ 时取满足局部凸性 $V^{-1} + q_e\nabla^2\ell \succ 0$ 及边界拐点约束的全局极小分支。*证伪观测量*：经验风险差 $R_0 - R_1$。
- **A3（比例极限二维空腔 Moreau 约化，根假设）**：$n,d_\xi\to\infty$（$\beta_\xi,\kappa_\xi$ 固定）下，$(W_{+,\perp}^\top\xi^{(a)}, W_{-,\perp}^\top\xi^{(a)}) = z^{\text{cav}} + \nu^{(a)}$，$z^{\text{cav}}\sim\mathcal{N}(0,Q)$，由自洽方程与包络定理信号梯度 $-V^{-1}\nu^{(a)}$ 闭合：
  $$Q = \beta_\xi\,\mathbb{E}\bigl[\nu^{(a)}(\nu^{(a)})^\top\bigr], \qquad V = \frac{\kappa_\xi}{2\mu_{L_2}}\left((1-\beta_\xi)I_2 + \beta_\xi\,\mathbb{E}\!\left[\frac{\partial z^{(a)*}}{\partial z^{\text{cav}}}\right]\right).$$
  *证伪观测量*：跨 $n$ 标度不变的 $\operatorname{Tr}(Q)$ 与冲突组 Onsager 场 $\nu_{\text{conf}}$。
- **A4（小维数 Cover 容量边界）**：当 $d_\xi < n/2$ 且 $\alpha_{\text{cap}} = m d_\xi / n > 1/2$ 时，双原型无法插值而发生神经元多模分裂；闭式方程仅适用于 $d_\xi > n/2$。*证伪观测量*：$d_\xi=50, n=1000$ 时实测 $\mathrm{PR}_{+/-}=(11.61, 12.55) > 2$。
- **A5（感受野高斯门控积分）**：分离块 Conv+GAP 跨块交互严格为 $0$；合并感受野层由 2D Moreau 凝聚态及高斯 ReLU 积分 $\mathbb{E}[\operatorname{relu}(\mu+\sigma Z)] = \mu\Phi(\mu/\sigma)+\sigma\phi(\mu/\sigma)$ 闭合。*证伪观测量*：真实训练 `LocalPatchConvGAP` 与 `MergedReceptiveFieldNet` 的 `yc_interaction` 与 `mean_gain`。
- **A6（训练记忆 vs 空腔 LEACE 与 BBP 收敛）**：训练集上 Onsager 偏移 $\nu^{(a)}$ 压缩类条件环境对比度（`leace_u_ratio < 1`），导致训练态 LEACE 失效；未记忆空腔池 $N_{\text{val}}$ 恢复真实方向 $d_{\text{pop}}$，余弦对齐率遵循 $\cos(\hat{d}_{\text{cav}},d_{\text{true}}) = \cos_{\text{pop,true}}\sqrt{\|d_{\text{pop}}\|^2 / (\|d_{\text{pop}}\|^2 + \frac{4}{N_{\text{val}}}\operatorname{Tr}(P_\perp \Sigma_{\text{noise}}))}$，斜投影漏泄按 $(\lambda_1/\lambda_\perp)\sin\angle(\hat{d}, d_{\text{true}})$ 放大。*证伪观测量*：真实网络的 `train_leace` vs `cavity_leace` 对比度比与 OOD 精度。

## 4. 边界特例自检与局部不可行声明
1. **$\kappa_\xi \to 0$（MLP 欠记忆极限）**：$V, Q, \nu \to 0$，$\eta_c=0$ 时 $\mathrm{OOD}=100\%$，$\eta_c=0.15$ 时 $\mathrm{OOD}=85\%$，`du_tr = 0.0000`。
2. **高记忆分裂边界（$\kappa_\xi=0.80$）**：实测 $\mathrm{PR}_{+/-}$ 升至 $(1.191, 1.168)$（出现轻度多模分裂），属于 A1 严格单原型凝聚的边缘区间；理论不引入拟合修正，保留严格双原型预测并接受误差检验。
3. **零边际随机敏感区（$\gamma_s=1.8, \kappa_\xi=0.04$）**：鞍点满足 $\gamma_c w_c - \gamma_s w_s \approx 0$，有限样本与单种子优化极易引发跨种子 OOD 跳变，需通过 $\ge 5$ 个随机种子均值及标准差检验理论鞍点预言。
