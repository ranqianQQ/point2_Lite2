# 第二轮结构分支：方向感知与结构角色图

依据 [第一轮分析](role_round1_analysis.md) 与[结构分支重设计](README.md)，本轮不再扩展局部无向图元阶数，转向两类被当前分支忽略的结构信息：**原始有向边的方向**与**非邻域的结构角色相似性**。正式训练在 Chameleon-F、Squirrel-F、Actor 三图固定十划分上进行。

## 一、只读诊断（先于训练）

[probe_structure_signals.py](../probe_structure_signals.py) 只用原图与标签做测量，不训练模型。三个数据集的原始边均为有向边，代码在 `build_operators` 中做了对称化、去自环、二值化。

| 数据集 | 节点 | 有向边 | 无向边同配 | 有向边同配 | 互惠边同配 | 单向边同配 | 互惠边占比 | 随机一致率 | 结构画像 top-10 | 仅方向画像 top-10 | 近度 top-10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chameleon-F | 890 | 13,534 | 0.2361 | 0.2446 | 0.2609 | 0.2082 | 0.6916 | 0.2108 | 0.3088 | 0.3108 | 0.2484 |
| Squirrel-F | 2,223 | 65,578 | 0.2072 | 0.2157 | 0.2374 | 0.1874 | 0.5667 | 0.2333 | 0.3242 | 0.3215 | 0.2883 |
| Actor | 7,600 | 29,926 | 0.2167 | 0.2163 | 0.2130 | 0.2173 | 0.2183 | 0.2134 | 0.2118 | 0.2123 | 0.2156 |

读数：

- Chameleon-F 与 Squirrel-F 上，互惠边同配率明显高于单向边（Chameleon 0.261 vs 0.208；Squirrel 0.237 vs 0.187），方向携带标签信号；Actor 上方向、互惠与结构画像都接近随机，是天然负对照。
- 结构画像（14 维有向结构统计 + 8 维 RWSE）的 top-10 非邻域近邻同配率在 Chameleon/Squirrel 高于随机与近度对照，Actor 无增益。Chameleon 上近度只到 0.248，画像到 0.309，说明不只是度。
- 该测量用全部节点标签，仅用于判断方向，不参与模型选择。

## 二、新增编码

实现位于 [structure_bank.py](../models/structure_bank.py)、[structure_routes.py](../models/structure_routes.py)，全部为首层零初始化门控残差（与 Backbone 同种子初始输出一致），沿用原优化器分组。

| 编码 | 信息与注入 | 对照目的 |
|---|---|---|
| `dir-stat` | 14 维有向节点统计（入/出度、log 差、互惠率、互惠度、四类有向三角形角色、入/出邻居平均度、出/入 PageRank、无向三角形数），标准化后经 `stats_mix` + 门控残差 | 方向统计本身 |
| `dir-prop` | 5 个行归一化有向传播算子（出、入、互惠、单向出、单向入）作用于 0 跳投影，拼接后读出 | 方向消息通道；不使用统计特征 |
| `dir-role` | `dir-stat` + `dir-prop` 合并读出 | 统计与传播是否互补 |
| `dir-deg` | `dir-stat` 前 4 维（入/出度、log 差、互惠率） | 仅度不对称是否已足够 |
| `undir-stat` | 同一公式以对称化邻接代替有向邻接，同维同参数量 | 排除“多一组结构特征/容量”解释 |
| `dir-shuffle` | 与 `dir-stat` 相同特征但按节点固定种子置换 | 排除“节点无关特征分布”解释 |
| `rwse` | 16 步随机游走回返概率 `log1p(1e3·diag(P^k))`，标准化 | 全局位置编码基线 |
| `role-knn` | 14 维有向统计 + 8 维 RWSE 画像，余弦 top-10（排除自身和一跳邻居），行归一化角色图，在 0 跳投影上传播 | 非邻域结构角色检索 |
| `role-knn-deg` | 仅 log 度，按最近度取 top-10 | 度数相似性对照 |
| `role-knn-rand` | 均匀随机非邻点 top-10 | 稀疏额外传播通道的容量对照 |
| `dir-role-knn` | `dir-role` + `role-knn` 角色图合并读出 | 方向与角色图互补 |
| 基线 | `backbone`、`stats`、`closure` | 同批同环境对照 |

## 三、可证伪预测

1. 若方向是缺失信号：`dir-stat`、`dir-prop`、`dir-role` 在 Chameleon/Squirrel 应高于 `undir-stat`、`dir-shuffle` 与 `backbone`；在 Actor 上应接近中性。若 `dir-stat` 与 `dir-deg` 接近，则增益主要来自度不对称而非高阶方向模式。
2. 若非邻域结构角色有效：`role-knn` 在 Chameleon/Squirrel 应高于 `role-knn-rand` 与 `role-knn-deg`；在 Actor 上应接近 `role-knn-rand`。
3. 若结构分支只是容量：`dir-shuffle`、`undir-stat`、`role-knn-rand` 应解释大部分增益。
4. 固定参数干预（后续如需要）检查训练后模型是否真正依赖结构输入，作为“均值差之外”的证据。

## 四、运行命令

```powershell
python -B -m unittest tests.test_structure_branch -v
python -B probe_structure_signals.py --datasets chameleon squirrel actor
python -B run_structure_round2.py --output exp_results/round2_20261218 --datasets chameleon squirrel actor --device cuda:0
python -B summarize_structure_round2.py exp_results/round2_20261218
```

正式训练在 AutoDL（GTX 1080 Ti，PyTorch 2.0.0+cu118）后台运行，工作目录 `/root/autodl-tmp/point2_structure_round2`，输出 `exp_results/round2_20261218`，结束后汇总为 `structure_round2_results.md` 并打包 `point2_structure_round2_results.tar.gz`。实验范围限定 Chameleon-F、Squirrel-F、Actor，不含 Roman-E。14 个模式（3 基线 + 11 新变体）× 3 图 × 10 划分 = 420 次训练。

## 五、文献边界

- 方向消息分支与 Dir-GNN（Rossi 等，LoG 2023）的入/出边分离同族；有向度/互惠/有向三角形是通用结构描述子。
- 结构画像 top-k 非邻域传播与 StrucGCN、struc2vec、GraphWave、Geom-GCN 的拓扑相似性思想同族；本轮用连续画像 + 稀疏 top-k + 门控残差，并加入随机/近度对照以检验“结构角色”本身的贡献。
- RWSE 来自 GraphGPS（Rampasek 等，NeurIPS 2022）；HOPSE、高阶 PPR、团复形暂未纳入本轮。
