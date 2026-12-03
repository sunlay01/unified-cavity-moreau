# 统一欠记忆与过参数化插值的二维空腔 Moreau-V-REx 理论（Epoch 01 / B0.S1 精修）

## 1. 符号定义与目标函数
考察两层固定均衡读出 ReLU 网络 $f(x)=\sum_{i=1}^m v_i\operatorname{ReLU}(w_i^\top x)$（$v_i=\pm m^{-1/2}$ 各半）。输入 $x=(\gamma_c y_c,\, \gamma_s s,\, \xi)\in\mathbb{R}^{2+d_\xi}$，其中 $y\in\{\pm 1\}$ 等概率，$\eta_c=\mathbb{P}(y_c=-y)$，$\mathbb{P}(s=y\mid e)=p_e$，$e\in\{0,1\}$ 各半，$\xi\sim\mathcal{N}(0,\frac{\sigma_\xi^2}{d_\xi}I_{d_\xi})$。比例极限参量为 $\beta_\xi=n/d_\xi$、$\kappa_\xi=\sigma_\xi^2/n$。V-REx 最小化：
$$\mathcal{J}(W)=\frac{1}{2}(R_0+R_1)+\lambda(R_0-R_1)^2+\frac{\mu_{L_2}}{2}\sum_{i=1}^m\|w_i\|_2^2,\qquad R_e=\mathbb{E}_{a|e}\bigl[\log(1+e^{-y_a f(x^{(a)})})\bigr].$$
由 Legendre-Fenchel 对偶得样本权重 $q_0=1+4\lambda(R_0-R_1)$、$q_1=2-q_0$。

## 2. 本轮理论精修（零自由参数）
1. **高阶二维空腔积分与零记忆精收敛**：固定点迭代采用 `17×17`、终值读出采用 `21×21` Gauss-Hermite 节点（OOD 精度采用 `41` 点条件高斯 CDF），消除 `9×9` 节点在零边际相变区（如 $\eta_c=0.25, \kappa_\xi=0.04$）的积分离散偏差；$\kappa_\xi=0$ 极限以 320 步自适应动量收敛至 `gtol < 1e-10`。
2. **训练态 vs 空腔态 LEACE 对比度有限样本 $\chi_4$ 基底**：V-REx 在记忆相（$\kappa_\xi\approx 0.08$）将总体训练类条件环境对比度 $\|U_{\text{pop}}^{\text{tr}}\|_F$ 压近于 $0$（如 $0.026\|U_{\text{pop}}^{\text{cav}}\|_F$），此时有限训练样本 $n$（每格 $n/4$）上的经验对比度向量 $\hat{U}_{\text{tr}}\in\mathbb{R}^4$ 由非中心 $\chi_4$ 一阶矩支配：
   $$\mathbb{E}\bigl[\|\hat{U}_{\text{tr}}\|_F\bigr] = \mathbb{E}_{Z\sim\mathcal{N}(0,I_4)}\!\left[\sqrt{\bigl(\|U_{\text{pop}}^{\text{tr}}\|_F+\sigma_{\text{tr}}Z_0\bigr)^2+\sigma_{\text{tr}}^2(Z_1^2+Z_2^2+Z_3^2)}\right], \quad \sigma_{\text{tr}}^2=\frac{1}{n}\sum_{y,e}\bigl(\operatorname{Var}(h_+^{\text{tr}}|y,e)+\operatorname{Var}(h_-^{\text{tr}}|y,e)\bigr),$$
   零自由参数统一解释 ERM（$\approx 0.87$）与 V-REx（$\approx 0.18$ 有限样本基底及 $1/\sqrt{n}$ 缩尺）。
3. **分离块 Patch-CNN (`Disjoint Conv+GAP`) 双块理论闭合**：对 $f(x_{\text{top}},x_{\text{bot}})=\frac{1}{2}\sum_i v_i(\operatorname{ReLU}(w_i^\top x_{\text{top}})+\operatorname{ReLU}(w_i^\top x_{\text{bot}}))$，双原型凝聚直接导出跨块交互严格为 $0$，且平均捷径增益由解耦双块高斯门控驻点给出，无需借助单块合并 `2d_moreau` 近似。

## 3. 显式假设清单（A1–A6）与可证伪观测量
- **A1（双原型 ReLU 凝聚，根假设）**：当 $d_\xi>n/2$ 且 $\kappa_\xi/\mu_{L_2}$ 未触发深层分裂时，正/负读出神经元分别凝聚为 $w_i=\frac{2}{\sqrt{m}}W_\pm$，$L_2$ 代价化为 $\mu_{L_2}(\|W_+\|^2+\|W_-\|^2)$。*证伪观测量*：权重参与比 $\mathrm{PR}_+,\mathrm{PR}_-$（$\kappa_\xi\le 0.08$ 时 $\mathrm{PR}\le 1.30$）。
- **A2（V-REx Legendre-Fenchel 对偶）**：稳态满足 $q_0=1+4\lambda(R_0-R_1)$、$q_1=2-q_0$；当 $q_e<0$ 时 `_prox_2d_exact_scalar` 遍历全部象限、四条坐标轴射线与原点拐角，并在 $q a\le -4$ 非凸区按拐点分段求全部局部凸极小。*证伪观测量*：经验风险差 $R_0-R_1$。
- **A3（比例极限二维空腔 Moreau 约化，根假设）**：$n,d_\xi\to\infty$（$\beta_\xi,\kappa_\xi$ 固定）下，$(W_{+,\perp}^\top\xi^{(a)},W_{-,\perp}^\top\xi^{(a)})=z^{\text{cav}}+\nu^{(a)}$，$z^{\text{cav}}\sim\mathcal{N}(0,Q)$，由 Moreau 包络定理梯度 $-V^{-1}\nu^{(a)}$ 与自洽方程闭合：
  $$Q=\beta_\xi\,\mathbb{E}\bigl[\nu^{(a)}(\nu^{(a)})^\top\bigr], \qquad V=\frac{\kappa_\xi}{2\mu_{L_2}}\left((1-\beta_\xi)I_2+\beta_\xi\,\mathbb{E}\!\left[\frac{\partial z^{(a)*}}{\partial z^{\text{cav}}}\right]\right).$$
  *证伪观测量*：跨 $n$ 标度不变的 $\operatorname{Tr}(Q)$ 与冲突组 Onsager 场 $\nu_{\text{conf}}$。
- **A4（小维数 Cover 容量边界）**：当 $d_\xi<n/2$ 且 $\alpha_{\text{cap}}=m d_\xi/n>1/2$ 时发生神经元多模分裂，双原型模型仅适用 $d_\xi>n/2$。*证伪观测量*：$d_\xi=50,n=1000$ 时 $\mathrm{PR}_{+/-}>2$。
- **A5（感受野高斯门控积分）**：`Disjoint Conv+GAP` 跨块交互恒为 $0$；`Merged RF` 层由凝聚态高斯 ReLU 积分 $\mathbb{E}[\operatorname{relu}(\mu+\sigma Z)]=\mu\Phi(\mu/\sigma)+\sigma\phi(\mu/\sigma)$ 闭合。*证伪观测量*：真实训练 `PatchConvGAP` 与 `MergedRF` 网络的 `yc_interaction` 与 `mean_gain`。
- **A6（训练 vs 空腔 LEACE 基底与 BBP 收敛）**：训练记忆态对比度由总体 $U_{\text{pop}}^{\text{tr}}$ 与有限样本 $\chi_4$ 涨落决定；空腔池 $N_{\text{val}}$ 余弦遵循 $\cos(\hat{d}_{\text{cav}},d_{\text{true}})=\cos_{\text{pop,true}}\sqrt{\|d_{\text{pop}}\|^2/(\|d_{\text{pop}}\|^2+\frac{4}{N_{\text{val}}}\operatorname{Tr}(P_\perp\Sigma_{\text{noise}}))}$，斜投影按 $(\lambda_1/\lambda_\perp)\sin\angle(\hat{d},d_{\text{true}})$ 放大。*证伪观测量*：`leace_u_ratio` 随 $n$ 缩尺与 BBP 余弦。

## 4. 边界特例自检与局部不可行声明
1. **严格零值身份与相对误差奇点**：在 $\kappa_\xi=0$ 下总体 $\Delta_e u_{\text{tr}}\equiv 0$（但 $n=1000$ 有限样本 $y_c$ 抽样噪声产生 $\sigma_{\Delta u}\approx 0.046$）；`Disjoint Conv+GAP` 下 `yc_interaction` $\equiv 0$（有限测试集波动 $\sim 10^{-5}$）。此二项不适用相对误差 $|0-\hat{v}|/|\hat{v}|$ 考核，改为在 `A5` 探针与 $\kappa_\xi\ge 0.002$ 区间直接检验，并在 $\kappa_\xi=0, \lambda=10$ 高信噪比工况下检验 `ds_tr` 与 `ratio_us_uc`（因 $\kappa_\xi=0, \lambda=50, n=1000$ 时有限样本损耗涨落诱发 $\operatorname{Std}(w_s)\approx 0.12$ 导致 $\mathrm{SNR}<1$ 及折叠正态上偏）。
2. **高记忆分裂边界（$\kappa_\xi=0.80$）**：实测轻度多模分裂（$\mathrm{PR}_{+/-}\approx 1.19, 1.17$），属 A1 边缘区间，模型保留严格双原型预言不作拟合修正。
3. **零边际敏感区（$\gamma_s=1.8, \kappa_\xi=0.04$）**：严格鞍点接近零决策边际，需 $\ge 5$ 个随机种子均值检验（低 $\kappa_\xi$ 梯度相敏区建议 $\ge 10$ 种子以压低 $O(1/\sqrt{n})$ 抽样标准误）。
