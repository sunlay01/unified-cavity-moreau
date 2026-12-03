# Falsified Hypotheses Graveyard

## Prior Killed Claims & Protocols (Epoch 00–01 Summary)
1. **`cancel_ratio = -du_tr / ds_tr` 指标**：V-REx 下 `ds_tr -> 0` 触发 `0/0` 奇异（误差 `1.98`），永久拆分为 `du_tr` 与 `ds_tr`。
2. **跳过 `qv < 0` 拐点的近端算子、单种子 `BLIND_SEED=1` 与擅删锁定零值 ID**：分别导致 `q=-0.8` 间隙 `0.0916`、跨轮 `0.341` 跳变及 `DROPPED_LOCKED_IDS` 阻断。
3. **纯 Python 嵌套求根与高斯 MC 自采样伪验证**：单点 `5.5s` 致 Gate 24 项超时 `nan`；未训网络的高斯 MC 公式自对比永久禁入实证集。
4. **“仅升阶 Gauss-Hermite 即可消除近零边际 OOD 高估”与“280 步欠收敛下的 LEACE 非衰减下界”**：升阶无半空间捕获仍高估 OOD `+0.20`；前轮 `n=2000` `leace_u_ratio=0.1825` 已被充分收敛实测（`0.09131`）证伪为欠收敛假象。

## Newly Killed Hypotheses & Implementation Bugs (Outer Loop Epoch 00: B0 & B1)
5. **【伪实验一票否决】B1 用代数恒等式冒充 ResNet-18 斜投影实测并矮化 `warm_100` 基线**
   - **最小反例**：`B1/run_experiments.py:L440` 对 7 项 `anisotropy_amplified_error` 未执行任何 LEACE 头干预，直接返回 `lam_rat * sqrt(1 - cos_emp^2)` 同义反复（且 `L435` 在 `N_val=2000` 仍用 `replace=True` 有放回采样）；同时 `L414` 对 `warm_100` 用 `mode="total"` 压低至 `48.2%`，却在 `L418` 给空腔 `N=640` 用 `mode="within_y"`（`52.9%`），掩盖了同口径 `within_y` 下 `warm_100`（`55.3%`）优于空腔 `N=640` 的事实。
6. **【特权先知泄漏】向 ResNet-18 `case` 硬编码注入测试集 `paired_view` 与全池事后经验矩，以及未推导硬编码正则**
   - **最小反例**：`B0/run_experiments.py:L390` 与 `B1/run_experiments.py:L465-470` 将测试集反事实差分算得的 `cos_pop_true=0.999679` 及全池 `norm_dpop2, tr_noise_perp, pr_perp, lam1_wy` 写入输入字典冒充零参数预测；`B0/solver.py:L714` 硬编码未推导经验公式 `gamma = 0.25 * sqrt(d_dim / n_val)` 与 `top_k=1`。
7. **【数学推导错误】B1 计算 V-REx 屏蔽相关性 `rho_lh^2` 时漏算 16 格间离散协方差（全协方差律残缺）**
   - **最小反例**：`B1/solver.py:L556-560` 中 `cov_hl` 与 `var_h_tot` 仅对格内高斯节点 `_W_FIN` 积分，分母 `var_l_tot` 却用全环境总方差，致 `rho_lh^2` 从真值 `0.8728` 暴跌至 `0.0241`，屏蔽失效（`eff_clamp2 -> 1`），在 `hold_vrex_k0.08_n2000_leace_u_ratio` 产生 `0.1343` vs `0.09131`（`NormErr = 0.4712`，全场最大瓶颈）。
8. **【变分不一致与旋转破缺】B1 半空间捕获事后覆写近端解却漏更雅可比 `J`，且用下三角 Cholesky 压缩噪声子空间**
   - **最小反例**：`B1/solver.py:L242-273` 在 `tr5..tr8` 分支覆写 `best_zp, best_zm, hp_out, hm_out` 但保留旧 `best_j00..j11`（且置 `best_kc=0`），破坏 Onsager 磁化率 `V` 自洽，致 `fresh_hold_k0.12_w32_src_conf_acc`（`0.8614` vs `0.9490`）与 `cal_k0.8_du_tr`（`-0.3288` vs `-0.3742`）MISS；`B1/run_experiments.py:L88-94` 下三角 Cholesky 破坏各向同性初值与 Adam 逐坐标非旋转不变性。
9. **【欠宽量化伪证伪与低记忆冻结】B0 用 `width=16 + fp16` 训练 MLP，且对 `k>0` 冻结 `du_tr/ds_tr` 有限样本修正、对 `q_e` 取绝对值反号**
   - **最小反例**：`B0/run_experiments.py:L50` `width=16, use_fp16=True` 导致 `hold_gammas1.8_k0.04_ood` 跌至 `0.4437`（收敛 `float32` 宽网为 `0.5913`），误触发 `ROOT_ASSUMPTION_FALSIFIED:A3`；`B0/solver.py:L519` 除以 `abs(q_e)` 在 `q_e<0` 反号，且 `L557-565` 在 `k>0` 仅更新 `ood_acc/ratio_us_uc` 而冻结 `du_tr/ds_tr`，致 `L_inf=0.6706` 及 `k=0.002..0.08` 连续 MISS。
10. **【性能假象与退化指标】以热缓存耗时冒充 `<1s` 向量化，以及用恒零对称项 `yc_interaction` 检验 Merged 门控**
    - **最小反例**：新建子进程冷启动实测 `B0=1.965s`（77 项）、`B1=1.676s`（82 项），所谓 `0.003s` 仅系进程内缓存命中；无偏反对称 ReLU 下 Merged 与 Disjoint 的 `yc_interaction` 理论均恒为 `0`（与零基线全同，无判别力）。
