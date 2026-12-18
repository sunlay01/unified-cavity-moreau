# 单轨迹逐样本空腔场试验

固定 seed 21、CMNIST ρ95、原 XRM 伪组、全数据 ConvNet4、GroupDRO、Adam。估计的范围是固定第一阶段以后的训练。参考删一把样本所有出现位置从组损失和 q 更新中剔除，组内均值重新归一，缺组无更新。保留原批次位置、随机序列及步数。ConvNet4 使用 GroupNorm。重算第一阶段、把空位填入其他样本或换为跨样本 BN 是不同的目标。

设 h 为二分类 logit1-logit0，标签对齐场是 (2y-1)h。对每个 i 计算
h_hat_minus_i(t) = h_full(t) + h_head_minus_i(t) - h_head_control(t)。
两次分类头轨迹都使用全模型实际历史特征，只有第一条删除 i。分别递推每步四组损失、q、分类头、偏置、Adam 一阶与二阶矩和权重衰减。无删除对照抵消回放数值偏差。不是从稀疏权重快照唯一反演历史，更不是选模。每 120 步读取一个场，共 10 个时点，另存每步批次和分类头输入。对每个 i 的轻量状态分块处理，成本仍随样本数、批量、步数、头维度的乘积增长。估计不包含删一导致的骨干改变。

评估前固定 4 个伪组各 6 个参考样本。先保存 30000 个样本的估计，再做 24 次全网配对重跑，不用这些重跑拟合估计器。主指标为 1200 步 |h_hat_minus_i - h_true_minus_i| 的均值，基线用 h_full。辅看自反馈相关、翻转和逐样本胜负。各步分别报告，不当独立样本。24 个样本是分层诊断，不能代表总体准确率。即使估计成功，也需要单独检验用于 q 更新后的 WGA。
作业 72105，远端 stable21 工作目录下 singleloo/cm-rho95 存全量模型、优化器 checkpoint 和 history.pt。fields.npz 的 full/estimate 为 [10,30000]，另含 ids、steps、labels、pseudo_group。原收集脚本仅保留在本地。evaluate.py 负责计算配对结果。
test.py 是固定特征的双精度独立删一校验。smoke.py 用合成输入测试 ConvNet4 代码和结果收集，不能代表实际效果。原代码在 source 下，命令 PYTHONPATH=../source python smoke.py。
