# 统一二维空腔 Moreau、非线性对偶方差耦合与斜投影漏泄闭式理论（Epoch 00 / B0.R01）

## 1. 符号定义与模型设定
考察固定均衡读出两层 ReLU 网络 $f(x)=\sum_{i=1}^m v_i\operatorname{ReLU}(w_i^\top x)$（$v_i=\pm m^{-1/2}$ 各半），输入 $x=(\gamma_c y_c,\,\gamma_s s,\,\xi)\in\mathbb{R}^{2+d_\xi}$，标签 $y\in\{\pm 1\}$ 等概，核心翻转率 $\eta_c=\mathbb{P}(y_c=-y)$，环境 $e\in\{0,1\}$（各 $n/2$ 样本）内 $\mathbb{P}(s=y\mid e)=p_e$，特异噪声 $\xi\sim\mathcal{N}(0,\frac{\sigma_\xi^2}{d_\xi}I_{d_\xi})$，比例极限标度 $\beta_\xi=n/d_\xi$、$\kappa_\xi=\sigma_\xi^2/n$。V-REx 正则经验风险为：
$$\mathcal{J}_n(W)=\frac{1}{2}(\hat{R}_0+\hat{R}_1)+\lambda(\hat{R}_0-\hat{R}_1)^2+\frac{\mu_{L_2}}{2}\sum_{i=1}^m\|w_i\|_2^2,\qquad \hat{R}_e=\frac{2}{n}\sum_{a\in\mathcal{I}_e}\log\bigl(1+e^{-y_a f(x^{(a)})}\bigr).$$

## 2. 零自由参数闭式方程与本轮精确数学修正（Hypothesis A 精炼闭合）
1. **双原型二维空腔 Moreau 鞍点基底**：在凝聚态 $w_i=\frac{2}{\sqrt{m}}W_\pm$ 下，$L_2$ 项精确化为 $\mu_{L_2}(\|W_+\|_2^2+\|W_-\|_2^2)$。分解 $(W_{+,\perp}^\top\xi^{(a)},W_{-,\perp}^\top\xi^{(a)})=z^{\mathrm{cav}}+\nu^{(a)}$，$z^{\mathrm{cav}}\sim\mathcal{N}(0,Q)$，对偶权重 $q_0=1+4\lambda(R_0-R_1),\,q_1=2-q_0$（含 $q_e<0$ 全部分支与非凸拐点）：
   $$z^{(a)*}=\arg\min_{z\in\mathbb{R}^2}\left\{q_{e_a}\ell\bigl(y_a(\operatorname{ReLU}(\mu_+^{(a)}+z_+)-\operatorname{ReLU}(\mu_-^{(a)}+z_-))\bigr)+\frac{1}{2}(z-z^{\mathrm{cav}})^\top V^{-1}(z-z^{\mathrm{cav}})\right\},$$
   $$Q=\beta_\xi\,\mathbb{E}\bigl[\nu^{(a)}(\nu^{(a)})^\top\bigr],\qquad V=\frac{\kappa_\xi}{2\mu_{L_2}}\left((1-\beta_\xi)I_2+\beta_\xi\,\mathbb{E}\!\left[\frac{\partial z^{(a)*}}{\partial z^{\mathrm{cav}}}\right]\right),\qquad \nabla_{W_\pm}\mathcal{M}=-V^{-1}\nu^{(a)}.$$
2. **有限样本经验风险差方差与隐函数微扰闭合（消除 $\kappa_\xi=0$ 伪梯度导数并纳入 ERM 得分涨落）**：
   - 上轮 `solver.py` 在 $\kappa_\xi=0$ 误将固定抽样涨落乘子 $\sigma_{\Delta R}(w)Z$ 对 $w$ 求导引入伪力，且在 $\lambda=0$（ERM）忽略了有限样本梯度方差。
   - 本轮严格固定鞍点处抽样标准差 $\sigma_{\Delta R}=\sqrt{\frac{2}{n}(\mathbb{V}_0(\ell^*)+\mathbb{V}_1(\ell^*))}$：在 $\kappa_\xi=0$ 对 $Z\sim\mathcal{N}(0,1)$ 精确求解 $\frac{1}{2}(R_0+R_1)+\lambda(R_0-R_1+\sigma_{\Delta R}Z)^2+\mu_{L_2}\|w\|_2^2$（消除伪导数后精确匹配多项分布全局极小值 `0.212`）；在 $\kappa_\xi>0,\lambda>0$ 沿精确 Moreau 隐函数微扰步 $\delta w(Z)=-(H_{\bar{R}}+2\lambda g_{\Delta R}g_{\Delta R}^\top)^{-1}(2\lambda\sigma_{\Delta R}Z g_{\Delta R})$ 积分；在 $\lambda=0$（ERM）则沿经验得分协方差 $\Sigma_w=H_{\bar{R}}^{-1}\Sigma_{\nabla\bar{R}}H_{\bar{R}}^{-1}$ 主轴做 Gauss-Hermite 积分。
3. **V-REx Schur 屏蔽 `4×4` 各向异性 LEACE 对比度定律**：四格 $(y,e)$ 内协方差 $C_{y,e}^{\mathrm{tr}}\in\mathbb{R}^{2\times 2}$ 与损失协方差 $g_{y,e}^\ell=\operatorname{Cov}(h^{\mathrm{tr}},\ell^*\mid y,e)$ 经惩罚刚度 $\theta_\lambda=(1+2\lambda\,\nabla_w\Delta R^\top H_{\bar{R}}^{-1}\nabla_w\Delta R)^{-1}$ 产生精确 Schur 屏蔽协方差：
   $$\Sigma_U^{\mathrm{tr}}(\lambda)=\Sigma_U^0-\bigl(1-\theta_\lambda^2\bigr)\frac{c_{U,\Delta R}c_{U,\Delta R}^\top}{\sigma_{\Delta R}^2},\qquad \mathbb{E}\bigl[\|\mathcal{N}(\mu,\Sigma)\|_2\bigr]=\frac{1}{\sqrt{\pi}}\int_0^\infty\frac{1-\det(I+2u^2\Sigma)^{-1/2}\exp(-u^2\mu^\top(I+2u^2\Sigma)^{-1}\mu)}{u^2}\,du.$$
4. **感受野高斯门控与真实 ResNet-18 Sherman-Morrison 几何谱 + 折叠正态漏泄定律**：
   - `Disjoint Conv+GAP` 跨块交互恒为 $0$，均值增益由双块共享核高斯门控驻点给出；`Merged RF` 由 `2d_moreau`（$d_\xi=2d_p,\kappa_\xi=2\sigma_\xi^2/n,\lambda=0$）与精确高斯 ReLU 积分闭合。
   - 真实三组种子 ResNet-18 CIFAR–MNIST（`seeds=[21,22,23], step=500`）未记忆空腔池 $N_{\mathrm{val}}$ 上，欧氏余弦严格服从平行/正交分解积分：
     $$\mathbb{E}\bigl[|\cos(\hat{d}_{\mathrm{cav}},d_{\mathrm{true}})|\bigr]=\cos_{\mathrm{pop,true}}\,\mathbb{E}_{Z}\!\left[\frac{\bigl|\|d_{\mathrm{pop}}\|_2+\sqrt{\frac{4}{N_{\mathrm{val}}}\sigma_\parallel^2}\,Z\bigr|}{\sqrt{\bigl(\|d_{\mathrm{pop}}\|_2+\sqrt{\frac{4}{N_{\mathrm{val}}}\sigma_\parallel^2}\,Z\bigr)^2+\frac{4}{N_{\mathrm{val}}}\operatorname{Tr}(P_\perp\Sigma_{\mathrm{noise}})}}\right].$$
   - **本轮精确修正白化斜投影捷径残留率**：在同一样本集 `hv` 上构造类内协方差 $\hat{\Sigma}_W=\hat{\Sigma}_{\mathrm{cell}}+\hat{M}_{\mathrm{env}}\hat{M}_{\mathrm{env}}^\top$ 时，由 **Sherman-Morrison ANOVA 恒等式**知秩一斜投影算子满足 $P_{\mathrm{wy}}=I-\frac{\hat{d}\hat{d}^\top(\hat{\Sigma}_{\mathrm{cell}}+\gamma I)^{-1}}{\hat{d}^\top(\hat{\Sigma}_{\mathrm{cell}}+\gamma I)^{-1}\hat{d}}$（平行方差精确为 $\sigma_\parallel^2+\gamma$），故均质捷径均值残留比例严格为 **$1-\cos_w^2=\sin_w^2$**（而非上轮误写的 $1-\cos_w$）！正交谱由唯一匹配 $(\operatorname{Tr}\Sigma_\perp,\mathrm{PR}_\perp)$ 的几何幂律谱 $\lambda_k\propto\alpha^{k-1}$ 结合 **Ledoit-Péché / Marchenko-Pastur 逆 Wishart 预解式膨胀** $d_{\mathrm{eff,MP}}=\frac{d_{\mathrm{eff,pop}}}{1-d_{\mathrm{eff,pop}}/(N_{\mathrm{val}}-2)}$ 决定；叠加非线性跨通道实例异质捷径方差 $\sigma_{\mathrm{het}}^2=\frac{\operatorname{Tr}\Sigma_\perp}{2\lambda_{1,y}}$ 的精确折叠正态期望：
     $$\rho_{\mathrm{ret}}(N_{\mathrm{val}})=\frac{\mathbb{E}_Z\bigl[\mathbb{E}_{\varepsilon\sim\mathcal{N}(0,\sigma_{\mathrm{het}}^2)}\bigl|(1-\cos_w^2(Z))+\varepsilon\bigr|\bigr]}{\mathbb{E}_{\varepsilon\sim\mathcal{N}(0,\sigma_{\mathrm{het}}^2)}\bigl|1+\varepsilon\bigr|},$$
     零自由参数解释 $N_{\mathrm{val}}=320\to 1000$ 的平缓平台（渐近非零异质底 $\approx 0.26$）及 $N_{\mathrm{val}}\ge 640$ 方超越零额外数据早停基线 `warm_100 + within-y LEACE`（`55.37%`）的谱几何机制。

## 3. 显式假设清单（A1–A6）与直接证伪探针
- **A1（双原型凝聚，根假设）**：$d_\xi>n/2$ 且 $\kappa_\xi\le 0.08$ 时正负神经元凝聚为 $W_\pm$。*证伪探针*：收敛（$\ge 1000$ 步）MLP 的 $\max(\mathrm{PR}_+,\mathrm{PR}_-)>1.30$。
- **A2（非线性有限样本对偶方差闭合）**：固定鞍点 $\sigma_{\Delta R}^2=\frac{2}{n}(\mathbb{V}_0+\mathbb{V}_1)$ 的全耦合 $(w(Z),q_0(Z),Q(Z),V(Z))$ 闭合低记忆区残留且 $\Delta_e u_{\mathrm{tr}}(0)=0$。*证伪探针*：多子平均 $\kappa_\xi\in\{0,0.002,0.01\}$ 的 `ratio_us_uc`/`du_tr`/`ds_tr` 偏离容差或 $|\Delta_e u_{\mathrm{tr}}(0)|>0.05$。
- **A3（比例极限二维空腔 Moreau 约化，根假设）**：充分收敛后近零边际 OOD 精度与序参量由二维空腔鞍点及有限样本微扰闭合。*证伪探针*：$\kappa_\xi\in[0.03,0.12]$ OOD 偏差 $>0.08$ 或跨 $n=500..2000$ $\operatorname{Tr}(Q)$ 展宽 $>25\%$。
- **A4（Cover 容量分裂边界）**：$d_\xi<n/2$ 且 $md_\xi/n>1/2$ 时多模分裂。*证伪探针*：$d_\xi=50,n=1000$ 时 $\min(\mathrm{PR}_+,\mathrm{PR}_-)\le 2.0$。
- **A5（真实感受野高斯门控积分）**：真实训练 `Disjoint` 跨块交互 $|\mathrm{yc\_inter}|<0.02$ 且增益命中闭式解，`Merged` 命中非零增益与交互（严禁高斯自采样伪验证）。*证伪探针*：真实训练 `width=128` Patch-CNN 超容差。
- **A6（Schur 屏蔽 LEACE 缩尺与真实 ResNet-18 Sherman-Morrison 几何谱漏泄定律）**：收敛 MLP 的 `leace_u_ratio` 随 $n=500\to 2000$ 单调下降；真实三组种子 ResNet-18（同台对照 `warm_100 + within-y LEACE`）同时命中 `cos_dhat_dtrue` 与折叠正态 `shortcut_retention_ratio`。*证伪探针*：$n=2000$ 不降反升或 ResNet-18 实测超容差。

## 4. 边界特例自检
- $\kappa_\xi\to 0,n\to\infty$：$(Q,V,\sigma_{\Delta R})\to 0$，精确退化为 16 格无记忆凸对偶解；$\lambda=0$ 时 $\theta_0=1$、$q_0\equiv 1$，退化为纯 ERM。
- $N_{\mathrm{val}}\to\infty$：$\gamma\to 0,\,\cos_w^2\to 1$，均质捷径完全擦除，$\rho_{\mathrm{ret}}(\infty)=\sqrt{\frac{2}{\pi}}\sigma_{\mathrm{het}}/\mathbb{E}|1+\varepsilon|>0$ 精确退化为非线性实例异质底，绝不病态归零。
