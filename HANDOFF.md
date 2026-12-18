# point2_Lite2 结构分支交接

更新于 2026-12-18。**第一轮角色与闭合实验已完成存档；第二轮方向感知与结构角色图实验已在 AutoDL 后台启动。**

## 第二轮（进行中）

按[第二轮方案](research/structure_round2.md)实现 11 个新编码（`dir-stat`、`dir-prop`、`dir-role`、`dir-deg`、`undir-stat`、`dir-shuffle`、`rwse`、`role-knn`、`role-knn-deg`、`role-knn-rand`、`dir-role-knn`），与 `backbone`、`stats`、`closure` 三个基线在 Chameleon-F、Squirrel-F、Actor 的固定十划分上运行（420 次训练）。

- 远端工作目录 `/root/autodl-tmp/point2_structure_round2`（Python 3.8.10、PyTorch 2.0.0+cu118、GTX 1080 Ti），启动脚本 `launch.sh`，输出 `exp_results/round2_20261218/`，结束标记 `round2.done`，汇总 `structure_round2_results.md`，打包 `point2_structure_round2_results.tar.gz`。
- 本地新增：`models/structure_bank.py`、`models/structure_routes.py`、`run_structure_round2.py`、`summarize_structure_round2.py`、`probe_structure_signals.py`、`tests/test_structure_branch.py`。渲染器 dispatch 与 `GraphOperators.structure_bank` 为新字段；旧编码行为未变（47 项测试通过）。
- 只读诊断（`probe_structure_signals.py`）：Chameleon/Squirrel 互惠边同配率高于单向边，结构画像 top-10 非邻域同配率高于随机和近度；Actor 上方向与结构均接近随机（负对照）。
- 运行完成后（`round2.done` 出现）先下载结果包并运行 `python -B summarize_structure_round2.py exp_results/round2_20261218` 核对，再按[可证伪预测](research/structure_round2.md)分析 `dir-*` 相对 `undir-stat`/`dir-shuffle`、`role-knn` 相对 `role-knn-deg`/`role-knn-rand` 的配对差，决定是否进入第三轮（边级门控、全局 PE 组合或方向+角色图的特征交互）。

## 第一轮（已完成）

角色与闭合第一轮的三图实验已完成并存档。

本轮 12 个新变体（含两个机制对照）完成 Chameleon-F、Squirrel-F、Actor 的固定十划分，含新变体 360 次和基线 120 次。Roman-E 队列已停止，保留已完成的 6 次 Backbone。AutoDL 三图作业退出码为 0，已断开 SSH。原始结果和日志已下载并通过 SHA-256 校验，480 个正式划分均通过配置、数据、掩码哈希、种子及早停核查。简单闭合计数以较低显存接近 Stats，按角色条件化的闭合率在 Chameleon-F 提升、在 Squirrel-F 下降。继续研究前优先做同候选的闭合消融。复现汇总可运行 `python -B summarize_role_round.py exp_results/round1_20261218`。[分析](research/role_round1_analysis.md) · [全量结果](research/role_round1_results.md) · [运行记录](research/role_round1.md)

## 给新 Agent 的启动语

> 请接手 point2_Lite2 的异配图节点分类研究。先读根目录 HANDOFF.md，再看 research/README.md 与 research/results.md。优先判断结构信息应如何组织、应在预测中发挥什么作用。可以推翻已有设计。请选一个有明确对照和可证伪预测的方向，直接推进实现、测试和实验。若证据不支持路线，及时换方法。用中文汇报关键决策、结果和局限。

用户看重方法本身的研究价值。图元实例、节点轨道、共享点、共享边、包含关系都是线索，**不限定最终方案**。避免在 27 个矩阵上反复叠加统计量和注意力，也避免做少量实验后长时间围绕同一个弱结果分析。已有文献用于厘清机制与创新边界，无需逐个复现。

## 上一轮共边实验

默认仍为 `stats`。在 Chameleon 与 Actor 各 10 个固定划分上完成了 8 种新配置，共 160 次训练。另复用 20 条历史 Stats 记录。下表是测试准确率均值，单位为 %。完整 Macro-F1、标准差、配对差和原始 JSON 见[实验表](research/results.md)。

| 入口 `--structure-encoding` | Chameleon | Actor | 交接判断 |
|---|---:|---:|---|
| `backbone` | 47.70 | 37.87 | 保留零跳路由，关闭结构残差。**纯主干对照用它** |
| `stats` | 48.43 | 37.06 | 原 27 类轨道基线。`none` 仍传播 27 类消息 |
| `edge-joint` | 46.40 | 37.50 | 同锚边内先做成员乘积，在两图上均低于同参数 `edge-marginal` |
| `table-1` | 48.65 | 37.41 | 保留角色的一元边际。Chameleon 的 Macro-F1 为 44.09% |
| `table-2` | 49.04 | 37.28 | 再保留两两搭配，值得作为候选对照 |
| `table-3` | 47.36 | 37.32 | 三个非根位置的完整联合表，未见稳定增益 |
| `peers` | 41.74 | 37.54 | 按结构匹配远端节点，去除自身和一跳邻居。暂停这版全图平均 |

`table-2` 在 Chameleon 相对 Stats 的平均差为 +0.62 个百分点，探索性配对区间为 [−1.35, +2.59]，在 Actor 低于纯主干。**没有稳定胜出的新默认模型。** Roman-empire 与 Squirrel 只做过本轮结构岭回归探针，不能当作已完成的端到端对照。

## 从哪里继续

核心发现是，旧分支先按关系汇总属性，根节点随后无法直接读出哪些成员属于同一次匹配。完整原图仍在，可以重新构造实例。新共边分支保留了部分配对，却没有判断两个扩展点之间是否相连，因而混合了部分诱导图元。两种表示各有盲区。

**可优先验证的一个假设，尚未实现。** 如果角色配对只在特定诱导结构中有意义，把四团和菱形混在一起就会冲淡信号。可以先在相同的共边匹配上按扩展点间是否连边分组，再分别比较一元和二元读出。用同一组事件做“区分闭合与否 × 保留配对与否”的四组对照。这样可以区分收益来自结构类型还是成员搭配。若有更强的宏观假设，直接替换这个候选。

- 先用[正反例测试](tests/test_structure_witnesses.py)检查新方法究竟能分辨什么。尤其看车图与 Shrikhande 图，以及同色三点配置相同但双扩展数为 6 和 4 的例子。另有[两棵 23 点树](tests/test_role_tables.py)检验纯三阶差异。
- Actor 有约 3.92 亿个连通四节点诱导实例。优先考虑稀疏关联、分块或等价分解，计数用 int64。可在小图上显式枚举作真值。[附录第 5 节](research/edge_orbit_appendix.md)有补齐诱导角色的公式，当前训练代码尚未实现全部公式。
- 保持可比的主干和划分，先明确验证标准，再看测试结果。新增信号若不能超过匹配的简单对照，就考虑换建模对象或传播机制。不要据这批已看过的测试结果逐图调参。

## 代码导航

| 要做的事 | 从这里开始 |
|---|---|
| 找训练参数、注册新模式 | [config.py](config.py) 的编码集合与 `CONFIGS`，再看 [data.py](data.py) 的 `load_dataset` |
| 查构图和输入 | [models/orbits.py](models/orbits.py) 的 `GraphOperators` 与 `build_operators`。原边对称化、去重、去自环。主干传播另加自环 |
| 接入分类器 | [models/model.py](models/model.py) 的 `RouteQK` 和 [models/layers.py](models/layers.py)。大部分结构信号在首层注入，`peers` 在分类分数处相加 |
| 实现结构算子 | [共边扩展](models/extensions.py)、[角色表](models/role_tables.py)、[全图同伴](models/peers.py)。旧大图算子在 [orbit_factored.py](models/orbit_factored.py) |
| 检查训练与评估 | [main.py](main.py) 的 `train_split`、`pairing_interventions`。优化器显式分组，若把新参数挂到 `model.attention` 等已有组之外，记得加入优化器并测梯度 |
| 查论文与重合风险 | [重点六篇](research/motif_prior.md)、[轨道映射及其余文献](research/orbit_prior.md)、[同伴传播](research/peer_prior.md)。MMFReGen 仅核到公开片段，ORCA 仅核到摘要与软件说明 |
| 查设计与证据 | [总报告](research/README.md)、[跨层表达能力](research/witnesses.md)、[角色表原理](research/role_tables.md)。[方法对齐说明](方法对齐说明.md)主要描述旧默认模型 |

协议为传导式节点分类。每次划分的种子为 `42 + split`，最多 2,000 轮，验证准确率严格改善才更新最佳轮次。测试标签不用于选模。`--interventions` 只用于 `edge-joint` 和 `table-3`，测固定参数时的即时依赖，与删项后重新训练分开解读。十划分共享同一张图，测试节点可重叠。

## 换机器或换工作区

**先确认文件完整。** 写交接时分支为 `main`，基准提交 `3c8cf6a7546a88acbdbb20e0ad72af2dea7c2bf5`。当时有未提交修改和未跟踪文件，含新增模型、测试、报告和实验 JSON。只克隆该提交或导出普通 `git diff` 都会漏文件。迁移时带上工作区内容并保留相对路径。同目录换 Agent 可直接接手。已有 Stats-IRFI 等改动早于本轮，保留现场，先检查 `git status --short`。

复制全项目最简单。仅需复核本轮时，以下文件足够。

- 根目录 `*.py`、`*.md`，以及 `models/`、`tests/`、`research/`。汇总脚本还会导入 [summarize_stats_film.py](summarize_stats_film.py)。
- `data/` 下的 `chameleon_filtered_directed.npz`、`squirrel_filtered_directed.npz`、`roman_empire.npz`，以及 `actor/raw/` 的 `out1_graph_edges.txt` 和 `out1_node_feature_label.txt`。
- `data/random_splits/fixed_splits/` 中各以 `chameleon_critical`、`squirrel_critical`、`roman-empire_critical`、`actor_pyg` 开头且以 `-48-32-splitsx10.npy` 结尾的四个文件。它们用 pickle 读取，使用可信项目副本。
- [结果重建脚本](research/reproduce_results.ps1)列出的 18 份训练 JSON 和 1 份探针 JSON，保留 `exp_results/` 下的时间戳目录。历史权重、外部文献库和 Python 缓存不参与报告重建。使用其他数据集需另带对应原始数据及划分。

## 到新环境先验证

所有命令从项目根目录执行。已验证环境为 Windows、Python 3.9.13、PyTorch 1.12.0+cu113、NumPy 1.21.5、SciPy 1.9.1、NetworkX 2.8.4。原训练机为 GTX 1650 4 GiB。版本用于定位差异，CPU 可完成以下检查。

```powershell
python -B -m unittest discover -s tests -v
pwsh -NoProfile -File research/reproduce_results.ps1
python -B main.py --datasets chameleon --device cpu --structure-encoding table-2 --splits 0 --max-epochs 2 --no-checkpoints
```

1. 快照应通过 39 项测试。诊断测试会读取 Chameleon 并在 CPU 训练 3 轮。
2. 第二条只核对已有记录、掩码哈希和配对，**会重写** [research/results.md](research/results.md)。没有 PowerShell 时可按脚本中的文件列表调用 [summarize_extensions.py](summarize_extensions.py)，把 `--output` 指向另一个 Markdown 文件。
3. 第三条只检查训练链路，会在 `exp_results/` 新建时间戳目录。两轮结果不能用于论文比较。正式十划分训练去掉 `--splits` 与 `--max-epochs`，需要保存权重时去掉 `--no-checkpoints`。新目录不会自动加入旧报告。完整命令见[复现说明](research/README.md)。

后续交接时，请在这里更新结论、最新结果路径、是否有未完成任务，以及下一步最有价值的决定。
