# Epoch 00 Presiding Arbiter Verdict

- **Routing Action**: `REJECT_BACK_TO_INNER`
- **Inner Loop Input**: `branch_0 / round_01` (`MAX_STEPS_EXIT`)
- **Gate v3 Status**: `CONTINUE` (`REFINABLE_MISS`, `GateRecomputedPred=nan`, `NormErr=1000`, `stale_count=1`, `beats_baselines=False`)

## 1. 二元交叉质证裁决（Binary Rulings）
1. **Gate NaN 归因（局部打回）**：核查证实 `solver.py == .locked_snapshot/solver.py` 且直接调用 `solver.predict` 无 NaN（锁定预测 `37/51` 命中、`fresh` 盲测 `8/8` 命中）；但 Gate v3 机械重算全量返回 `nan` 且 `stale_count=1`，必须由内环查明并消除 Gate 重算链路异常，否则不得放行。
2. **`_prox_2d_exact` 负权重 Bug（采信红方）**：`solver.py` L97–156 在 `qv < 0` 时跳过边界拐点分支，且仅运行 6 步牛顿；网格验算实锤误差 `0.0916`（`-0.6385` vs `-0.7301`）。内环必须修复 `qv < 0` 的全分支（含边界/拐点）极小化及收敛判据。
3. **`cancel_ratio` 病态比值（采信蓝方+剃刀）**：6/7 校准点超差（最大差 `1.98`）源于 V-REx 下分母 `ds_tr -> 0` 的 `0/0` 涨落（`k=0` 在 R0/R1 由 `-0.6259` 跳至 `+1.1610`）。将其移入 `graveyard.md`，后续拆分为 `du_tr` 与 `ds_tr`。
4. **过渡区偏差归因（驳回纯单种子借口）**：`BLIND_SEED=1` 单种子方差确实解释了 `cal_k0.25_nu_conf`（R0 `1.3588` vs R1 `2.3862`）与 `gammas=1.8`（R0 `0.8400` vs R1 `0.4990`）的大跳变，但 `hold_k0.05_ood` 与 `hold_mul2_0.05_ood` 在 R0/R1 均系统高于 `solver` 预测 `0.037–0.108`，需在多随机种子（`>=5` seeds）下复核修复 `_prox_2d_exact` 后的误差。
5. **A5/A6 实验性质（采信红方+剃刀）**：`run_experiments.py` L177–233 对 `gate_rf (merged)` 与 `cavity_bbp` 仅传入 Oracle 参数做高斯 MC 采样，属同义反复验证，降级为解析恒等式上界，不构成神经网络实证；`theory.md` L28 引用陈旧 `PR/nu_conf` 数值已证伪。

## 2. 限期重修清单（打回内环 `branch_0`）
1. **修复 Gate v3 重算 NaN 与 `stale_count=1`**：对齐 `assumption_probes`（保证所有 root assumptions 无陈旧探针）与 Gate 评估接口，确保 `GateRecomputedPred` 全部有限且 `beats_baselines=True`。
2. **修复 `solver.py` `_prox_2d_exact`**：补全 `qv < 0` 边界拐点分支与精确一维求根（替换固定 6 步牛顿），校验网格极小误差 `< 1e-6`。
3. **指标去病态与多种子重测**：从锁定指标中剔除 `cancel_ratio` 改用 `du_tr`/`ds_tr`；`run_2d_moreau_batch` 改用 `>= 5` 个随机种子均值并报告标准差，同时同步修正 `theory.md` L28。
4. **补齐真实 CNN 与 LEACE 基线**：在 `run_experiments.py` 中用真实训练的 `Patch-CNN`（局部 vs 合并感受野）和训练态 vs 未记忆空腔池 `LEACE` 斜投影实测替换或独立验证 `gate_rf`/`cavity_bbp` 的 Oracle-MC 玩具实验。
