# 论文 A 进展归档 · 2026-12-01

统计截点为北京时间 09:40。越障配对复测进行中。累积漂移已排队。

## 目标格与航点

原 v3 的 30 格确认集上，原视觉组成功 30/30，打乱视觉后为 13/30。另一批独立种子上，学习目标格接最短路成功 30/30，接学习航点成功 11/30。两组的围挡选择都是 30/30。孪生场景启用学习航点后，目标预测翻转 10/10，两臂均到达 1/10。当前主方法采用学习目标格和已访问格最短路。 [原 v3 确认结果](REPORT_phase3e_confirmation_update.md) · [学习目标格与航点结果](phase3e-pointer-G03GizDn/pointer-confirmation.json)

航点审计使用同一组 30 个种子的逐步位姿和指令。学习航点的 19 场失败中，8 场曾到金柱 4 格内，其中 6 场结束时又退到 10 格外。按能唯一重建的航点选择计算，12/19 场至少一次给出的直连与墙体相交。两场在最后 200 步各发生 199 次大幅左右换向，水平净位移为零。联合验证优先选围挡准确率，选中的 epoch 7 在教师目标格 2 格内为 172/480，epoch 16 为 257/480，围挡成绩由 120/120 降到 119/120。 [逐场航点审计](phase3e-pointer-audit-20261130/paired-episode-audit.csv) · [训练记录](phase3e-pointer-G03GizDn/fit/training.csv)

## 原自然地形评测

四种地形各有 30 个独立种子，教师全部走通。脚本和共享 7B 收到相同的真值航点，两组分别完成 120 场。

| 地形 | 脚本 | 原 7B |
| --- | ---: | ---: |
| 高差 | 0/30 | 0/30 |
| 台阶 | 0/30 | 0/30 |
| 浅水 | 0/30 | 0/30 |
| 树木 | 30/30 | 30/30 |

高差、台阶、浅水的原 7B 全部超时。原控制器的 67,813 条回程标签只有 6 条跳跃，30 格常规和 DART 训练中的 8,777 条标签里跳跃为 0。 [地形完整结果及 Wilson 区间](phase3e-terrain-c11wbQL4/terrain-results.json) · [原训练标签审计](phase3e-terrain-repair-3DskxJQe/original-training-jump-audit.json)

## 越障修复和微调复测

浅水 DART 的 12 条回程在两次采集时超时。第三次保留出入水过渡段的教师动作，其他路段沿用 20% 扰动，原种子重采 12/12 通过。数据共 90 条轨迹，包含 36,889 个回程标签和 717 个跳跃标签。训练划分有 31,119 个回程标签，其中 593 个跳跃。训练、验证与正式评测在场景种子和世界种子上均零重叠。 [修复和采集记录](REPORT_phase3e_terrain_repair.md) · [数据索引校验](phase3e-terrain-repair-3DskxJQe/index/summary.json) · [归档校验和](phase3e-terrain-repair-3DskxJQe/archive_sha256.jsonl)

BF16 LoRA 从 Stage A 继续训练 1,200 步，实际使用 4,800 个回程样本。最后一次验证的整动作准确率为 92.58%，动作变化处为 51.94%。最终适配器与起始适配器的 SHA-256 不同。 [配置](phase3e-terrain-repair-3DskxJQe/controller/training_config.json) · [训练损失](phase3e-terrain-repair-3DskxJQe/controller/loss.csv) · [验证曲线数据](phase3e-terrain-repair-3DskxJQe/controller/val_loss.csv) · [权重校验和](phase3e-terrain-status-20261201/adapter-sha256.json)

| 地形 | 原 7B，同批已完成种子 | 微调后 7B | 原始跳跃 token | 提议跳跃 | 执行跳跃 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 高差 | 0/30 | 0/30 | 0 | 0 | 0 |
| 台阶 | 0/30 | 0/30 | 0 | 0 | 0 |
| 浅水 | 0/18 | 0/18 | 0 | 0 | 0 |

复测使用原评测的种子、真值航点和预算。截至统计截点，78 场均超时，余下 12 场均为浅水。复算训练顺序后确认，实际优化样本来自 11 条训练轨迹，其中有 90 条跳跃标签。每条跳跃在前六步中都有同航点提示、水平位置差小于 0.02 格、偏航差小于 0.2° 的未跳状态。三帧图像 CRC 和航点提示完全相同的标签冲突计数为 0。 [配对阶段快照](phase3e-terrain-status-20261201/paired-repair-snapshot.csv) · [逐地形动作统计](phase3e-terrain-status-20261201/paired-repair-snapshot.json) · [训练采样审计](phase3e-terrain-status-20261201/trained-sample-audit.json)

## 位姿实验

累积漂移在本轮越障复测结束后启动。截至统计截点为 0/480。计划含 360 场累积噪声加 120 场同种子零漂移对照。已完成的每步独立测量噪声一轮为 360/360。 [累积漂移调度状态](phase3e-drift-TFZpjO1g/progress) · [独立测量噪声结果](phase3e-pose-sweep-3nUxh055/pose-results.json)

动作积分闭环的 100 格为 0/30。回程第三步出现偏航回到起始角的场次为 60 格 15/30、100 格 30/30，真值位姿组和积分组相同。100 格同动作离线重放中，沿最终误差方向的平均贡献为朝向传播 54.09 格和剩余位移残差 2.91 格。 [逐步误差归因](phase3e-week2-20261130/diagnosis/odometry-error-breakdown.csv)
