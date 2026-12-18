# 第一轮角色与闭合实验

[本轮分析](role_round1_analysis.md) · [全量结果](role_round1_results.md)

正式范围为 Chameleon-F、Squirrel-F 和 Actor。沿用 `config.py`、`data.py` 与 `main.py` 的主干、数据处理、Adam、训练上限和验证准确率早停。每组运行固定划分 0–9，种子 42–51。所有新分支在首层添加零初始化输出的结构残差。四个原基线在同一 AutoDL 环境补跑。历史 Chameleon 与 Actor 记录可作为复核，但无逐作业源码指纹、预处理耗时和峰值显存，且训练环境不同。

## 实验入口

| 入口 | 输入与对照 |
|---|---|
| `clr-role` | 对四点 C/L/R 事件计数，按扩展角色读出对数质量与四组度标记边际。Z 消融对照 |
| `z-role` | 加入 C–Z、L–Z 和 R–Z 的连通事件，沿用 `clr-role` 的读出 |
| `z-joint` | 在 `z-role` 上加入九类角色对的质量与相对频率 |
| `closure` | 合并 C/L/R 角色对，记录扩展点间边与非边的两类质量及比例 |
| `closure-role` | 对六个 C/L/R 角色对分别记录边与非边的质量，比例按根全局归一化 |
| `conditional-closure` | 每个角色对记录总质量及其内部边与非边的条件概率。与 `closure-role` 共享原始计数，检验归一化和读出参数化 |
| `role-pooling` | 按真实事件参与频数聚合每个角色的投影特征，对活跃角色取均值 |
| `role-sum` | 对同一批角色候选求和。固定聚合对照 |
| `adaptive-role-aggregation` | 节点用主干状态和四个角色均值计算掩蔽 softmax，初始化等同于有效角色均值 |
| `role-product` | 同锚边两个不同扩展点的逐维乘积，按六种 C/L/R 角色对归并。`edge-joint` 的四点交互还乘锚边另一端特征 |
| `role-difference` | 与 `role-product` 共用配对候选和读出，计算逐维平方差 |
| `closure-feature` | 把有边与无边的 C/L/R 事件分组，分别聚合每个扩展位置后求逐维乘积。这里测的是闭合条件下的边际特征交互 |

固定锚边 $(i,j)$ 后，C 与两端均相连，L 与根相连，R 与另一端相连，Z 与两端均无边。四点连通要求 Z 通过另一个扩展点接入。Z 有三种可能的伙伴角色 C、L、R。其中 R–Z 补入根在四节点路径端点的情形。实现以诱导轨道计数重建各候选中两个扩展位置的精确参与频数。闭合前后的 C/L/R 池化也使用这些计数。两扩展点的乘积和平方差通过同锚边的集合和与平方和分解。

所有新增分支共用训练入口原有的优化器分组。静态表宽为 4–38，动态图特征投影使用各数据集原 `orbit_dim`。固定求和、均值和门控共享输入及宽度。`z-role` 和 `clr-role` 共用输入宽度，`z-joint` 增加读出列。`role-product` 与 `role-difference` 的模型容量相同。

## 复现

从仓库根目录执行。训练脚本逐划分原子保存。命令重复运行时，已保存的划分会被跳过，续跑核对源码和环境清单。正式结果记录逐划分指标和运行开销，采用指标 JSON 保存方式。

```bash
python -B -m unittest discover -s tests
python -B -u run_role_round.py --output exp_results/round1_smoke --smoke --datasets chameleon actor squirrel
python -B -u run_role_round.py --output exp_results/round1_20261218 --datasets chameleon actor squirrel
python -B summarize_role_round.py exp_results/round1_20261218
```

正式结果生成后，先对照验证准确率、逐划分配对差和三图方向一致性。`z-role` 与 `clr-role` 比较 Z，`z-joint` 与 `z-role` 比较角色对。闭合读出依次比较 `closure`、`closure-role`、`conditional-closure`。`role-product` 与 `role-difference` 检验两种特征交互。`role-sum`、`role-pooling`、`adaptive-role-aggregation` 对比聚合规则。固定划分共享图和部分测试节点，配对差作为探索性描述。组合候选由验证表现与机制互补性约束，再独立完成三图十划分。

## AutoDL 调度记录

同一张 GTX 1080 Ti 上先顺序启动 Chameleon，随后按数据集并行启动独立进程。Chameleon 从已保存划分恢复。根据用户更新的正式范围，已停止 Roman-E 训练，保留其已完成记录，仅由其他三图生成正式汇总。训练时间受并行进程竞争影响，表中用时用于描述本轮开销。远端工作目录为 `/root/autodl-tmp/point2_role_round1`，其中 `round1.log` 保存初始命令的输出，`round1-<dataset>.log` 保存并行队列输出。三图进程结束后，续跑命令补齐这三图缺失的划分并生成 `round1.exit` 和 `/root/autodl-tmp/point2_role_round1_results.tar.gz`。
