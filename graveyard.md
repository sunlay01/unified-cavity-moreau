# Falsified Hypotheses Graveyard

## Epoch 00 (Branch 0 / Round 01) — Killed Claims, Metrics & Bugs
1. **`cancel_ratio = -du_tr / ds_tr` 作为核心校准指标（已废弃）**：V-REx 使分母 `ds_tr -> 0` 引发 `0/0` 奇异（`cal_k0.0` 跳变 `-0.6259` vs `+1.1610`；`cal_k0.002` 误差 `1.9807`），必须拆分为 `du_tr` 与 `ds_tr`。
2. **旧版 `_prox_2d_exact` 跳过 `qv < 0` 拐点（已在 E01 修复）**：`q=-0.8` 网格反例 Gap=`0.0916`。
3. **`theory.md` L28 陈旧高记忆 PR 引用与单种子 `BLIND_SEED=1`（已废弃）**：`k=0.80` 实测 `PR=(1.191,1.168)` 非 `1.31-1.38`；单种子致 `hold_gammas1.8_k0.04_ood` 在 R0/R1 间跳变 `0.341`。

## Epoch 01 (Branch 0 / Round 01) — Newly Killed Claims, Protocols & Implementations
4. **声称：可通过删除 4 个零值锁定 ID 规避相对误差奇点（违规阻断）**
   - **最小反例**：`round_01` 擅自删去 `round_00` 中的 `cal_gate_disjoint_yc_inter`、`cal_k0.0_ds_tr`、`cal_k0.0_du_tr`、`cal_k0.0_ratio_us_uc`，直接触发 `Gate v3` `STALLED`（`DROPPED_LOCKED_IDS`）。零值项必须保留并通过合法绝对容差或替代协议处理，严禁擅删锁定集。
5. **声称：纯 Python 嵌套 `17x17 / 21x21` Gauss-Hermite 求解器可直接用于 Gate 重算（性能证伪）**
   - **最小反例**：实测 `solver._solve_2d_moreau(cal_k0.08)` 单次耗时 `5.502s`，导致 `Gate v3` 批量重算超时并在 `gate_summary.md` 中产生 **24 项 `nan`**（`NormErr=1000`、`mean_error=378.9`、`beats_baselines=False`）。后续实现必须 NumPy 向量化（目标全量 `< 2s`）。
6. **声称：`hold_gate_merged_gain`、`hold_gate_merged_inter` 与 `hold_cavity_bbp_cos` 已实证门控与 BBP 机制（重申禁令：Oracle 同义反复）**
   - **最小反例**：`run_experiments.py` L133–139（`if "ms" in case:`）与 L190–211（`run_cavity_bbp_exp`）仍未训练任何神经网络，直接将理论参数注入高斯 MC 采样并与公式闭合对比（误差 `0.00002–0.002`）。三项严禁再作为实证条目提交，必须彻底剔除并替换为真实训练网络与 ResNet-18 端到端检验。
7. **假说：单纯提升 Gauss-Hermite 精度（`9x9 -> 17x17/21x21`）+ 解析条件 CDF 即可消除过渡/记忆区 OOD 精度偏差（已证伪）**
   - **最小反例**：升阶后的无 Bug 理论在 11/17 个 OOD 测点上仍系统高估 `+0.0923` 至 `+0.2400`（如 `cal_k0.08`: `0.5287` vs `0.3254`；`hold_k0.05`: `0.6709` vs `0.4615`；`fresh_hold_erm_k0.15`: `0.3562` vs `0.2441`），且 `k=0.002` `du_tr` 误差仍达 `58.0%`。问题不在积分阶数，而在有限样本/有限宽度/优化收敛与近零边际动力学失配。
8. **假说：记忆态 V-REx 的 `leace_u_ratio` 在 $n \ge 1000$ 严格按纯零总体对比度 $1/\sqrt{n}$ 缩尺（在当前训练协议下被证伪）**
   - **最小反例**：`hold_vrex_k0.08_leace_u_ratio`（$n=1000$）理论 `0.1879`、实测 `0.1729`；扩至 $n=2000$（`hold_vrex_k0.08_n2000_leace_u_ratio`）理论降至 `0.1338`，但实测反升至 `0.1825`（未按 $1/\sqrt{n}$ 衰减）。
