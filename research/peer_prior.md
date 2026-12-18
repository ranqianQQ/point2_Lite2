# 结构相似性如何改变传播邻域

[图元度签名](https://arxiv.org/abs/0802.0556)已用轨道参与次数比较节点。[struc2vec](https://arxiv.org/pdf/1704.03165) 比较不同距离的邻居度序列，在多层相似图上游走。[Geom-GCN-S](https://arxiv.org/pdf/2002.05287) 第 6 页直接用该嵌入的半径邻域和原图邻域聚合。按结构寻找远处同伴已有直接先例。

[REGNN](https://www.hogunpark.com/papers/PAKDD2020-Park_and_Neville.pdf) 第 5–6 页在邻域内用角色相似度分配标签传播权重。

[RAHG](https://zhenhuascut.github.io/pdfs/RAHG_A_Role-Aware_Hypergraph_Neural_Network_for_Node_Classification_in_Graphs.pdf) 用同度节点组成超边。[RAwR](https://arxiv.org/abs/2605.09457) 按邻居在各组中的数量近似相等来划分角色，通过商图传递信息。[超图随机游走](https://proceedings.neurips.cc/paper/2006/file/dff8e9c2ac33381546d96deea9922999-Paper.pdf) 已给出点经超边再回点的归一化思路。

[本项目](../models/peers.py)的关联矩阵 B 按根的度分箱、共边扩展模式、成员按角色排列的度分箱组合建列。每个有效模式填入联合频率。核 $B\,\mathrm{diag}(1/\mathrm{colsum}(B))B^\top$ 抑制常见组合，空列权重为零。删除自身和原边贡献后按行归一化，汇集所有匹配非邻点的输入属性，不截取最近若干点。

**待验证的贡献**是角色间的真实配对能否选到更有用的远端节点。保持根分箱、有效模式、排除规则和读出相同，将联合频率换成各角色边际频率的乘积。另与只按根分箱连边比较。若收益只来自同度组或额外传播路径，不能归功于图元联合结构。
