# 第一轮角色与闭合实验结论

Chameleon-F、Squirrel-F、Actor 已完成 **480 次正式训练**，包括 12 个新变体（含两个机制对照）的 360 次训练及四个基线的 120 次训练。每个方法在每张图上覆盖固定的十个划分，种子 42–51。源码、原始数据、划分文件和逐划分掩码哈希均通过核对。Roman-E 已停止，单独保留 6 次 Backbone 记录。远端三图作业退出码为 0，下载包 SHA-256 与远端一致。[完整结果](role_round1_results.md) · [原始 JSON 和日志包](../exp_results/point2_role_round1_results.tar.gz) · [Roman-E 部分记录](../exp_results/round1_20261218/backbone/roman-empire.json)

## 与基线的比较

表中为测试 Accuracy / Macro-F1，单位为 %。前三列各取十划分均值，末列对三图等权平均。样本标准差、配对差与计算开销见完整结果。[完整结果](role_round1_results.md)

| 方法 | Chameleon-F | Squirrel-F | Actor | 三图均值 |
|---|---:|---:|---:|---:|
| Backbone | 46.69 / 40.45 | 43.12 / 35.42 | 37.45 / 34.71 | 42.42 / 36.86 |
| Stats | 48.15 / 41.19 | 44.92 / 38.06 | 37.57 / 35.02 | **43.55** / 38.09 |
| Table-2 | 47.30 / 41.88 | 42.88 / 34.74 | 37.55 / 34.62 | 42.58 / 37.08 |
| Edge-Joint | 48.20 / 42.19 | 41.87 / 35.94 | **38.01 / 35.41** | 42.69 / 37.85 |
| Closure | 47.98 / 42.39 | 44.92 / 37.85 | 37.56 / 34.81 | 43.49 / **38.35** |
| Conditional-Closure | **49.44 / 43.92** | 42.85 / 34.95 | 37.57 / 34.84 | 43.29 / 37.91 |
| Z-Role | 48.99 / 42.72 | 43.01 / 36.81 | 37.77 / 35.22 | 43.26 / 38.25 |

**优先保留简单闭合计数作为轻量对照。** Closure 相对 Backbone 在三图上两项均值均为正，幅度分别为 +1.29/+1.94、+1.80/+2.44、+0.11/+0.10 个百分点。它的三图 Accuracy 比 Stats 低 0.06 个百分点，Macro-F1 高 0.26，后者来自 Chameleon-F 的 +1.20，在另两张图上均为 −0.21。Squirrel-F 上两者准确率完全相同，十划分各胜五次。Stats 的等权 Accuracy 最高，三张图的结果仍支持把 Stats 作为默认基线。[逐图结果](role_round1_results.md)

**条件闭合的收益集中在 Chameleon-F。** 在该图上，Conditional-Closure 相比 Stats 的验证准确率高 1.44 个百分点，验证集 8 胜 2 负。测试 Accuracy 和 Macro-F1 分别高 1.29 和 2.73，均为 7 胜 3 负。它在 Squirrel-F 的两项指标分别低 2.07 和 3.11，在 Actor 持平和下降 0.18。对闭合计数再细分角色时，Closure-Role 对 Closure 在 Chameleon-F 和 Actor 的两项均值均为正，在 Squirrel-F 分别下降 1.73 和 1.66。固定划分共享原图，胜负数用于描述配对一致性。[逐图配对结果](role_round1_results.md)

## 机制取舍

- **Z 角色保留为边际消融，暂停 Z-Joint。** Z-Role 对同参数量的 CLR-Role，Accuracy 变化依次为 +0.51、−0.54、+0.09，Macro-F1 变化为 +0.00、+0.76、+0.02 个百分点。额外加入九类结构角色对频率后，Z-Joint 的 Macro-F1 在三图均下降（−0.88、−0.43、−0.24）。这组消融衡量角色对频率的增量，Table-2 衡量事件内度标记的二元边际。[逐图配对结果](role_round1_results.md)
- **暂停独立的 Role-Product，平方差保留为交互对照。** 同候选和同参数量下，Role-Difference 相对 Role-Product 的 Accuracy 提高 +0.79、+1.26、+0.00 个百分点。Role-Product 在 Squirrel-F 两项指标比 Stats 低 3.55 和 3.10 个百分点，三图等权 Accuracy 也低于 Backbone 0.12 个百分点。Closure-Feature 在 Squirrel-F 比 Role-Product 高 2.38 和 1.35 个百分点，但同时改变了候选分组和乘积计算顺序，当前比较无法单独估计闭合拆分的贡献。[逐图配对结果](role_round1_results.md)
- **暂停可学习角色聚合。** 对同一候选池，Adaptive-Role-Aggregation 相对固定均值的 Macro-F1 在三图均有所下降（−0.52、−0.08、−0.12），固定求和在 Squirrel-F 提高 Macro-F1 1.00 个百分点，同时 Accuracy 下降 0.20。固定聚合作为后续特征实验的对照。[逐图配对结果](role_round1_results.md)

## 开销与后续实验

Closure 的参数量按 Chameleon-F、Squirrel-F、Actor 顺序为 723,098、1,630,940、1,785,390，均少于对应 Stats。训练峰值分配显存分别为 73.6、240.2、449.5 MiB，Stats 为 163.2、816.7、2,474.4 MiB。Closure 所在组的图预处理耗时为 0.42、9.70、11.38 秒，统计包含读取和上卡。三个队列训练计时累计 5.86 进程小时，运行期间有进程并行，且先结束的队列释放了 GPU 资源。表中的单划分耗时适合复盘本次运行，方法速度比较需在同等并发条件下计时。原始产物记录逐划分指标和运行开销，采用指标 JSON 保存方式。[开销明细](role_round1_results.md)

1. 先在完全相同的 C/L/R 事件和等宽读出下，比较闭合无关的计数、全局闭合率与按角色闭合率，检验 Chameleon-F 的验证收益和 Squirrel-F 的下降是否可复现。
2. 为 Closure-Feature 加入同候选、同交互公式、同读出宽度的合并边状态对照。沿相同的固定划分检验分开聚合是否有独立收益，再决定是否引入平方差。
3. 用训练标签检验三类 Z 事件的覆盖和类别区分，再以验证表现决定是否单独测试 R–Z 路径端点通道。当前混合 Z 边际只显示零星增益，组合机制留待上述对照有一致证据后再启动。
