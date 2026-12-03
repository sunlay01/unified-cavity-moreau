# Epoch 01 Presiding Arbiter Verdict & Loop Routing

- **Final Decision**: `FORK_PIVOT`（三审采信：`critic` & `occam_razor` 的 `BLOCK` 裁决成立；驳回 `advocate` 的 `WARN` 缓刑建议）
- **Gate Status**: `STALLED` (`DROPPED_LOCKED_IDS`: 4 项被擅删；`stale_count=1/2`；`beats_baselines=False`；`L_inf=1000`；`mean_error=378.9`)

## 1. 三审分歧二元质证裁决（核查原始文件实锤）
1. **Gate NaN 项数与超时根因**：核查 `gate_summary.md`（65 行）确认为 **24 项 `nan`**、24 项 `HIT`、17 项非 NaN `MISS`（采信 `critic` 的 24 项，否定 `advocate` 的 27 项）。实测 `solver._solve_2d_moreau(cal_k0.08)` 单次耗时 **`5.502s`**，纯 Python 289/441 节点嵌套求根超时是 NaN 唯一主因；`solver.py == .locked_snapshot/solver.py`（未篡改）。
2. **OOD 跨区失真与基础误差**：`predictions_locked.json`（61 项锁定平均相对误差 `0.1655`，非超时下确实优于常数基线，采信 `occam_razor` 该点），但在 11/17 个 OOD 测点上**系统高估 `+0.0923` 至 `+0.2400`**（采信 `critic`/`occam` 的 `0.09–0.24`，修正 `advocate` 的 `0.09–0.21`）。`k=0.08` 处 $\gamma_c w_c=0.9114 \approx \gamma_s w_s=0.8950$，理论微偏直接跨越零边际翻转 OOD 精度。
3. **Oracle 同义反复 vs 真实 CNN**：`run_experiments.py` L133–139 与 L190–211 确系无训练网络的高斯 MC 自洽采样（采信 `critic`/`occam` 一票否决），**仅保留**真实训练 `Patch-CNN`（误差 `0.0001–0.0146`）与 `A1/A3`、`nu_conf`/`du_tr`（`k>=0.08` 误差 `0.4–3.4%`）入账 `findings.md`。
4. **路由抉择（`FORK_PIVOT` vs `REJECT_BACK_TO_INNER`）**：`branch_0` 在本轮已 `STALLED`（非内环报捷），且即使修复超时与 4 项删减，现有 `2d_moreau` 静态鞍点仍在 11 项 OOD（含 ERM `lam=0`）、`k=0.002`（`46–58%`）与 `n=2000` LEACE 缩尺（`0.1729 -> 0.1825`）上结构性撞墙。故清空旧上下文，按两条正交路径并发赛马（Fork-and-Flush）。

## 2. Epoch 02 并行赛马假说（`next_hypotheses`）
- **Hypothesis A（有限样本 V-REx 方差与动力学未收敛假说 + 向量化闭合）**：保留 `A1/A3` 二维空腔基底并将求解器 NumPy 向量化（全量 `<2s`）、恢复 4 项锁定 ID、剔除 3 项 Oracle 伪验证；检验 OOD `+0.09–0.24` 偏差、`k=0.002` 捷径高估及 `n=2000` LEACE 平台期是否源于有限样本 $\hat{R}_0-\hat{R}_1$ 方差导致的有效对偶权重偏移与 `run_experiments.py`（280 步/1–2 种子）未完全收敛，并补齐多随机种子收敛实验与 `input_bundle/audit_resnet18_cifarmnist.py` 真实端到端验证。
- **Hypothesis B（近零边际神经元色散与残余 $U_{\text{pop}}^{\text{tr}}$ 有限尺度修正假说）**：在相同向量化与去 Oracle 清洁基线协议下，直接冲击静态两原型 OOD 读出假设：检验有限宽度（$m=64$）及轻度分裂（$\mathrm{PR}>1.04$）引起的神经元方向色散方差、以及记忆相无法被 V-REx 完全压零的残余总体对比度 $U_{\text{pop}}^{\text{tr}}>0$（打破 $1/\sqrt{n}$ 缩尺），是否统一解释 ERM+V-REx 的 OOD 跌落与 LEACE $n=2000$ 饱和，并在充分收敛 MLP、Patch-CNN 与真实 ResNet-18 上实测对决。
