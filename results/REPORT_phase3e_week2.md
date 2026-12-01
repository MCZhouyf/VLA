# 论文 A 第二周实验

主方法使用学习式目标格，在已访问格的图上求最短路。新种子闭环中，该组合为 30/30，学习航点指针为 11/30。孪生目标预测随材料交换正确翻转 10/10 对。学习航点指针保留为消融。 [第一周最终报告](REPORT_phase3e_followup.md)

## 自然地形探针

30 格原 v3 的出生点、双围挡和外出终点保持原有几何。按场景种子在回程走廊生成 ±1–2 格高差、2–4 个单格台阶、1–3 处一格深水池或树木和灌木。树林路线使用教师绕行航点。四层各有两场独立试点和 30 场正式评测，同层正式场景金柱左右各 15，场景和世界种子与归档均无重叠。 [种子和布景](phase3e-terrain-seeds-20261130/seed-plan.json) · [去重审计](phase3e-terrain-seeds-20261130/seed-audit.json)

每个正式场景用真值航点分别驱动脚本和共享 7B。两组使用相同的起始朝向、教师路线和 `2×教师步数+200` 回程预算，同时启用强制转向和稳定器。卡障定义为至少连续五步发出平移指令，水平位移小于 .02 格且垂直位移小于 .04 格。跳跃按执行指令计数。逐场同时记录到当步前看航点的距离、到教师路线的横向偏离和终止原因。

首轮部署在导入种子审计模块时退出，产生 0 条评分。同一批试点在补齐依赖后重新启动。正式报告列出双方的成功数、Wilson 区间、失败原因和动作统计。按用户给出的 20/30 和 25/30 界值判定优势，双方均达到 25/30 归入加难分支，双方均至多 20/30 归入教师采集与短时微调分支。

## 累积位姿漂移

位姿漂移使用原 v3 的四档确认种子。每一步对 x、z 和偏航增量分别加入零均值高斯噪声，从共用零误差起点累积。三组每轴水平和偏航增量标准差分别为 0.01 格与 0.05°、0.02 格与 0.1°、0.05 格与 0.2°。每组每档 30 场。用同一学习目标格检查点、最短路和 7B 补跑零漂移配对参考，合计 480 场，其中 360 场有漂移。实际终点误差从累计增量计算，曲线使用水平及偏航终点误差的中位数与成功率。

## 动作积分误差分解

比较 15 条离线校准留出轨迹，以及四档各 120 场使用相同种子的真值位姿和动作积分闭环。对齐每个执行动作及其前后位姿。逐步记录预测水平位移与实际位移的残差、转角残差、垂直运动和临近障碍物的情况。墙边受阻用执行平移而位移很小、预测运动进入障碍邻域来识别。该标签来自动作、位姿和布景几何。分解表报告每类步数、每步残差及沿终点误差方向的有符号贡献。

## 论文中的位姿口径

将位姿作为模拟器提供的本体感知输入，明确记录使用的位置和朝向字段。Minecraft Java 官方说明指出 F3 调试屏可读取 XYZ，已有 Minecraft 研究也将 `player_pos` 的位置和朝向纳入观测。累积漂移曲线及动作积分诊断用于量化定位误差对闭环的影响。 [Minecraft 官方坐标说明](https://www.minecraft.net/en-us/article/exploring-minecraft) · [Minecraft 智能体观测定义，表 5](https://craftjarvis.github.io/SkillDiscovery/static/paper.pdf)

T3 和新增对照在地形探针结果出来后安排。

## 动作积分诊断结果

重放 15 条离线留出轨迹、120 场真值位姿闭环及 120 场动作积分闭环。

正值增加终点误差，负值抵消。用真实偏航离线重算同一组动作，可将贡献分为朝向传播和剩余位移残差。

| 组别 | 距离 | 原因 | 步数 | 每步平均误差 | 终点总贡献 | 朝向传播 | 剩余位移残差 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| action_only_closed_loop | 10 | straight_motion | 3592 | 0.017 格 | 0.76 格 | -0.00 格 | 0.76 格 |
| action_only_closed_loop | 10 | turn_in_place | 6020 | 0.002 格 | 0.15 格 | -0.00 格 | 0.15 格 |
| action_only_closed_loop | 30 | moving_turn | 5 | 0.011 格 | 0.00 格 | 0.00 格 | 0.00 格 |
| action_only_closed_loop | 30 | stationary | 1 | 0.003 格 | 0.00 格 | 0.00 格 | 0.00 格 |
| action_only_closed_loop | 30 | straight_motion | 7296 | 0.018 格 | 1.92 格 | -0.00 格 | 1.92 格 |
| action_only_closed_loop | 30 | turn_in_place | 12053 | 0.002 格 | 0.37 格 | -0.00 格 | 0.37 格 |
| action_only_closed_loop | 60 | blocked_elsewhere | 2 | 0.160 格 | 0.00 格 | 0.00 格 | -0.00 格 |
| action_only_closed_loop | 60 | camera_yaw_mismatch | 15 | 0.019 格 | 0.00 格 | 0.00 格 | -0.00 格 |
| action_only_closed_loop | 60 | descent | 30 | 0.003 格 | 0.00 格 | 0.00 格 | 0.00 格 |
| action_only_closed_loop | 60 | moving_turn | 2 | 0.024 格 | 0.00 格 | 0.00 格 | 0.00 格 |
| action_only_closed_loop | 60 | straight_motion | 12158 | 0.057 格 | 15.85 格 | 12.78 格 | 3.07 格 |
| action_only_closed_loop | 60 | turn_in_place | 17787 | 0.009 格 | 3.79 格 | 2.88 格 | 0.90 格 |
| action_only_closed_loop | 100 | blocked_elsewhere | 3 | 0.090 格 | 0.00 格 | 0.01 格 | -0.00 格 |
| action_only_closed_loop | 100 | camera_yaw_mismatch | 30 | 0.006 格 | 0.00 格 | 0.00 格 | -0.00 格 |
| action_only_closed_loop | 100 | descent | 60 | 0.001 格 | 0.00 格 | 0.00 格 | 0.00 格 |
| action_only_closed_loop | 100 | straight_motion | 18887 | 0.101 格 | 48.57 格 | 46.39 格 | 2.17 格 |
| action_only_closed_loop | 100 | turn_in_place | 22682 | 0.017 格 | 8.42 格 | 7.69 格 | 0.74 格 |
| calibration_holdout | 30 | moving_turn | 2 | 0.013 格 | 0.00 格 | -0.00 格 | 0.00 格 |
| calibration_holdout | 30 | straight_motion | 3198 | 0.016 格 | 1.95 格 | 0.00 格 | 1.95 格 |
| calibration_holdout | 30 | turn_in_place | 813 | 0.008 格 | 0.32 格 | 0.00 格 | 0.32 格 |
| true_pose_closed_loop | 10 | straight_motion | 3047 | 0.016 格 | 0.58 格 | 0.00 格 | 0.58 格 |
| true_pose_closed_loop | 10 | turn_in_place | 1248 | 0.006 格 | 0.10 格 | 0.00 格 | 0.10 格 |
| true_pose_closed_loop | 30 | moving_turn | 3 | 0.011 格 | 0.00 格 | 0.00 格 | 0.00 格 |
| true_pose_closed_loop | 30 | stationary | 1 | 0.003 格 | 0.00 格 | 0.00 格 | 0.00 格 |
| true_pose_closed_loop | 30 | straight_motion | 6398 | 0.016 格 | 2.07 格 | -0.00 格 | 2.07 格 |
| true_pose_closed_loop | 30 | turn_in_place | 1616 | 0.008 格 | 0.32 格 | -0.00 格 | 0.32 格 |
| true_pose_closed_loop | 60 | blocked_elsewhere | 1 | 0.133 格 | -0.00 格 | 0.00 格 | -0.00 格 |
| true_pose_closed_loop | 60 | camera_yaw_mismatch | 15 | 0.019 格 | -0.00 格 | 0.00 格 | -0.01 格 |
| true_pose_closed_loop | 60 | descent | 30 | 0.003 格 | -0.00 格 | 0.00 格 | -0.00 格 |
| true_pose_closed_loop | 60 | moving_turn | 1 | 0.009 格 | 0.00 格 | 0.00 格 | 0.00 格 |
| true_pose_closed_loop | 60 | straight_motion | 10154 | 0.060 格 | 14.30 格 | 12.40 格 | 1.91 格 |
| true_pose_closed_loop | 60 | turn_in_place | 2802 | 0.028 格 | 2.27 格 | 1.71 格 | 0.56 格 |
| true_pose_closed_loop | 100 | blocked_elsewhere | 1 | 0.133 格 | 0.00 格 | 0.00 格 | 0.00 格 |
| true_pose_closed_loop | 100 | camera_yaw_mismatch | 30 | 0.006 格 | 0.00 格 | 0.00 格 | 0.00 格 |
| true_pose_closed_loop | 100 | descent | 60 | 0.001 格 | 0.00 格 | 0.00 格 | 0.00 格 |
| true_pose_closed_loop | 100 | stationary | 1 | 0.007 格 | 0.00 格 | 0.00 格 | -0.00 格 |
| true_pose_closed_loop | 100 | straight_motion | 15441 | 0.108 格 | 46.24 格 | 45.19 格 | 1.04 格 |
| true_pose_closed_loop | 100 | turn_in_place | 3584 | 0.046 格 | 4.99 格 | 4.58 格 | 0.40 格 |

60 格在回程第 3 个动作后跳回起始偏航的场次，真值位姿 15/30，动作积分 15/30。动作积分终点误差沿最终误差方向分解为 15.67 格朝向传播和 3.97 格剩余位移残差。

100 格在回程第 3 个动作后跳回起始偏航的场次，真值位姿 30/30，动作积分 30/30。动作积分终点误差沿最终误差方向分解为 54.09 格朝向传播和 2.91 格剩余位移残差。

两种控制都出现了同一步偏航重置。记录只确认控制日志与模拟器反馈在此处不一致，尚未追溯到模拟器内部的具体触发源。以上分解重放了实际执行的动作，不能推导重新闭环的成功率。

[误差分解 CSV](phase3e-week2-20261130/diagnosis/odometry-error-breakdown.csv) · [逐场诊断](phase3e-week2-20261130/diagnosis/odometry-errors.json)

## 自然地形运行状态

首轮试点完成 7 场，教师 7/7。脚本在高差、台阶、浅水各 0/2，均超时，在已完成的树木场景为 1/1。第二个树木种子反复遇到距中心 110 格的边缘校验失败。随后把平台验收点移到 45 格范围，覆盖闭环路线和两个围挡。地形方块在走廊区块加载后验证，泥土和草方块按相同通行几何核验，转化会记录。补救使用原种子。7 场已验收试点先提交 7B，正式组仍使用注册的每层 30 场。 [试点评分](phase3e-terrain-c11wbQL4/ground-recovery/edge-retry/pilot-script.csv) · [边缘校验异常日志](phase3e-terrain-c11wbQL4/ground-recovery/edge-retry/pilot-2/worker-000/worker.log)

## 自然地形正式结果

| 地形 | 控制器 | 成功 | Wilson 95% 区间 | 卡障步数 | 跳跃 | 平均航点距离 | 平均路线偏离 | 终止分布 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 高差 | 脚本 | 0/30 | 0.0%–11.4% | 17009 | 0 | 6.03 格 | 0.55 格 | budget 30 |
| 高差 | 7B | 0/30 | 0.0%–11.4% | 8324 | 0 | 6.00 格 | 0.18 格 | budget 30 |
| 台阶 | 脚本 | 0/30 | 0.0%–11.4% | 18274 | 0 | 6.03 格 | 0.54 格 | budget 30 |
| 台阶 | 7B | 0/30 | 0.0%–11.4% | 11299 | 0 | 6.01 格 | 0.22 格 | budget 30 |
| 浅水 | 脚本 | 0/30 | 0.0%–11.4% | 24649 | 0 | 6.03 格 | 0.56 格 | budget 30 |
| 浅水 | 7B | 0/30 | 0.0%–11.4% | 8144 | 0 | 6.00 格 | 0.14 格 | budget 30 |
| 树木 | 脚本 | 30/30 | 88.6%–100.0% | 0 | 0 | 5.40 格 | 0.52 格 | reached 30 |
| 树木 | 7B | 30/30 | 88.6%–100.0% | 0 | 0 | 5.31 格 | 0.66 格 | reached 30 |

配对判断。
- 高差归入教师采集和 7B 微调。
- 台阶归入教师采集和 7B 微调。
- 浅水归入教师采集和 7B 微调。
- 树木归入组合地形加难。

[配对统计与区间](phase3e-terrain-c11wbQL4/terrain-results.json) · [脚本逐场评分](phase3e-terrain-c11wbQL4/evaluation-script.csv) · [7B 逐场评分](phase3e-terrain-c11wbQL4/evaluation-7b.csv)

## 累积漂移运行状态

启动环境恢复后完成 240 场。 [调度清单](phase3e-drift-TFZpjO1g/drift-schedule.json)

## 累积漂移正式结果

| 距离 | 平移增量 σ | 偏航增量 σ | 选对围挡 | 到达 | 终点水平误差中位数 | 终点偏航误差中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 格 | 0 | 0° | 30/30 | 30/30 | 0.000 格 | 0.00° |
| 30 格 | 0.01 | 0.05° | 30/30 | 30/30 | 0.381 格 | 0.95° |
| 30 格 | 0.02 | 0.1° | 30/30 | 26/30 | 0.736 格 | 2.23° |
| 30 格 | 0.05 | 0.2° | 30/30 | 21/30 | 1.896 格 | 5.29° |
| 100 格 | 0 | 0° | 30/30 | 30/30 | 0.000 格 | 0.00° |
| 100 格 | 0.01 | 0.05° | 30/30 | 30/30 | 0.408 格 | 1.37° |
| 100 格 | 0.02 | 0.1° | 29/30 | 27/30 | 0.826 格 | 3.13° |
| 100 格 | 0.05 | 0.2° | 30/30 | 20/30 | 2.091 格 | 5.62° |

[成功率、区间及实际误差](phase3e-drift-TFZpjO1g/drift-results.csv) · [累积漂移曲线](phase3e-week2-20261130/cumulative-drift.pdf)
