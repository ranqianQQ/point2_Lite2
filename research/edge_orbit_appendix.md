# 附录　从共边扩展反推诱导图元的轨道贡献

[实现](../models/extensions.py)里的 30 个通道可以逐一对照[原始轨道计数](../models/orbits.py)。**21 个边际通道可由旧计数矩阵直接算出。9 个联合通道在相同扩展内先乘特征，再对根汇总。** 后者保留了一部分配对信息，也混合了部分四点诱导图元。以下是对本项目算子的推导。轨道编号与[独立枚举模板](../tests/test_orbit_enumeration.py)一致。所有等式作用于 `EdgeExtensions` 的输入和输出，尚未经过可学习的混合与分类层。

## 1　统一计数约定

固定有向锚边 $(v,u)$，$v$ 为接收消息的根，$u$ 为锚边的另一端。无向图中的每条边有两个方向。去掉这两个点后，将剩余点按对 $v,u$ 的邻接关系分成四组。

| 组 | 邻接 $v$ | 邻接 $u$ | 所代表的三点结构 |
|---|---|---|---|
| $C$ | 是 | 是 | 三角形 |
| $L$ | 是 | 否 | 以 $v$ 为中心的开楔 |
| $R$ | 否 | 是 | 以 $u$ 为中心的开楔 |
| $Z$ | 否 | 否 | 第三点孤立，当前算子不选取 |

对任一特征维度记输入为 $z_w$。记 $F_i(v;z)$ 为所有包含根 $v$、且根在诱导图元中处于轨道 $i$ 的**无序顶点集**上，其余成员特征乘积的和。每个顶点集只计一次。

$$
F_i(v;z)=\sum_{S:\,\mathrm{orbit}_{G[S]}(v)=i}
        \prod_{w\in S\setminus\{v\}} z_w .
$$

记 $J_p$ 为模式 $p$ 的联合特征分子。它把每条锚边、每个符合模式的有序扩展都计入。重复字母如 $CC$ 要求两点互异，$CL$ 的两个位置则由角色唯一决定。分母为 $D_p=J_p(v;\mathbf1)$。实际输出为 $J_p/\max(1,D_p)$。空模式的分子、分母原值都为零。

## 2　联合通道恰好混合哪些轨道

| 模式 | 扩展点之间无边时的贡献 | 扩展点之间有边时的贡献 | $J_p$ |
|---|---|---|---|
| C | 单扩展 | 单扩展 | $2F_3$ |
| L | 单扩展 | 单扩展 | $2F_2$ |
| R | 单扩展 | 单扩展 | $F_1$ |
| CC | 菱形度 3 点 $2F_{13}$ | 四团 $6F_{14}$ | $2F_{13}+6F_{14}$ |
| CL | 带尾三角形的度 3 点 $2F_{11}$ | 菱形度 3 点 $2F_{13}$ | $2F_{11}+2F_{13}$ |
| CR | 带尾三角形的度 2 点 $F_{10}$ | 菱形度 2 点 $2F_{12}$ | $F_{10}+2F_{12}$ |
| LL | 三叶星中心 $6F_7$ | 带尾三角形的度 3 点 $2F_{11}$ | $6F_7+2F_{11}$ |
| LR | 四点路径中间点 $F_5$ | 四环 $2F_8$ | $F_5+2F_8$ |
| RR | 三叶星叶子 $2F_6$ | 带尾三角形的叶子 $2F_9$ | $2F_6+2F_9$ |

系数由允许的锚边和排序数决定。例如根位于四团时有 3 个伴点可选，每次剩余两点有 2 种排法。根位于菱形的度 3 点时，只有另一个度 3 点能和它一起产生 $CC$。

特别注意带尾三角形的三个根轨道。9 号根是叶子，唯一伴点是度 3 点，其余两点落在 $R$ 且相邻。10 号根度为 2，取度 3 点为伴点后，另一度 2 点落在 $C$，叶子落在 $R$，两者不相邻。11 号根度为 3，取叶子为伴点时得到有边的 $LL$，取任一度 2 点为伴点时得到无边的 $CL$。这些情况解释了同一图元会出现在多个模式中的原因。

**没有覆盖的情形**是根处于四点路径端点的轨道 4。沿唯一起始边向外走，最远端落在 $Z$。此外，六个四点联合分子最多给出六个独立线性组合，不能只靠它们逐个解出十一项 $F_4,\ldots,F_{14}$。这个判断针对给定的乘积通道，不能推广到同时持有原图、边际量或更多特征的网络。

## 3　边际通道与旧矩阵的精确关系

用 $m_{a-b}$、$m_{a--b}$ 表示 `orbit_counts` 返回的计数矩阵乘 $z$，连接号数对应图元内距离。下表列出**分子**，每行各项都除以同一 $\max(1,D_p)$。重复角色只需一个均值。权重取决于该成员能与多少其他成员完成一次模式匹配。

| 模式 | 伴点 $u$ | 第一个扩展角色 | 第二个不同的扩展角色 |
|---|---|---|---|
| C | $m_{3-3}$ | $m_{3-3}$ | — |
| L | $m_{2-1}$ | $m_{2-1}$ | — |
| R | $m_{1-2}$ | $m_{1--1}$ | — |
| CC | $2m_{13-13}+2m_{14-14}$ | $m_{13-12}+2m_{14-14}$ | — |
| CL | $m_{11-10}+m_{13-12}$ | $m_{11-10}+2m_{13-13}$ | $2m_{11-9}+m_{13-12}$ |
| CR | $m_{10-11}+m_{12-13}$ | $m_{10-10}+m_{12-13}$ | $m_{10--9}+2m_{12--12}$ |
| LL | $2m_{7-6}+2m_{11-9}$ | $2m_{7-6}+m_{11-10}$ | — |
| LR | $m_{5-5}+m_{8-8}$ | $m_{5-4}+m_{8-8}$ | $m_{5--4}+2m_{8--8}$ |
| RR | $2m_{6-7}+2m_{9-11}$ | $m_{6--6}+m_{9--10}$ | — |

据此，`edge-marginal` 的每个输入通道均可从旧的原始矩阵和相同的节点投影重算。直接把旧的行归一化后输出相加会改变相对权重。新旧模型间还存在网络结构与参数化差异，判断配对价值宜首先对比共用投影和读出的几个 `edge-*` 模式。

## 4　怎样解释消融差异

对单扩展，按每条锚边可选的第三点数加权，记伴点值为 $x=z_u$，该边扩展集合的均值为 $a$。联合通道与边际乘积的差恰为 $\operatorname{Cov}(x,a)$。这与 `edge-triples` 和 `edge-marginal` 间的输入干预相对应。

对双扩展 $AB$，按该边有效有序对数 $n_A(n_B-\mathbf1_{A=B})$ 加权，只考虑权重为正的边。令 $a,b$ 为该边两组特征的均值，$\sigma_A^2$ 为 $A$ 组以 $n_A$ 作分母的方差。当 $A=B$ 时，不放回抽两个点的平均积是 $a^2-\sigma_A^2/(n_A-1)$，可由平方和展开直接验证。因此有

$$
\Delta_{AB}
=\mathbb E[xab]-\mathbb E[x]\mathbb E[a]\mathbb E[b]
-\begin{cases}
  \mathbb E[x\,\sigma_A^2/(n_A-1)] & A=B,\\
  0 & A\ne B .
\end{cases}
$$

这里的 $\Delta_{AB}$ 是 `edge-joint` 相对 `edge-triples` 在同一投影下对该乘积通道的改变量。第一部分包含三个二阶协方差乘剩余均值的项，以及三阶中心矩。第二部分来自排除同一扩展点与自身配对。**单次对照无法把性能差异全部归给三阶交互或共边机制。** 如需拆分，可保持原锚边权重，单独用 $\mathbb E[xab]$ 作为允许重复取点的对照。对于 $A\ne B$，两个候选集合互斥且全部笛卡尔积都有效，区别完全来自保留同一锚边。

## 5　完整诱导轨道的可选扩展

以下推导用于核对或设计后续算子。训练实现无须实际构造这些组间邻接。对固定 $(v,u)$，记 $c,l,r$ 为对应集合的特征和。对任意集合 $B$ 定义 $P_B=((\sum_{w\in B} z_w)^2-\sum_{w\in B} z_w^2)/2$。再令 $H_{AB}$ 为一端在 $A$、另一端在 $B$ 的**无向边**上特征乘积和，$A=B$ 时每条组内边计一次。

引入 $Z$ 并补上扩展点间的连边判断后，所有十一项都可由 $F_i(v;z)=\sum_{u\in N(v)} z_u\,g_i(v,u)$ 计算。下表每个轨道只取一种可行锚边角色，避免同一实例重复进入。

| $i$ | $g_i$ | 选择规则 |
|---|---|---|
| 4 | $H_{RZ}$ | 走完整条四点路径 |
| 5 | $lr-H_{LR}$ | 锚定路径中间边 |
| 6 | $P_R-H_{RR}$ | 伴点是星中心 |
| 7 | $(P_L-H_{LL})/3$ | 三种叶子可选 |
| 8 | $H_{LR}/2$ | 环上两个方向 |
| 9 | $H_{RR}$ | 锚定尾边，根是叶子 |
| 10 | $cr-H_{CR}$ | 伴点度为 3 |
| 11 | $H_{LL}$ | 锚定尾边，根度为 3 |
| 12 | $H_{CR}/2$ | 两个度 3 伴点可选 |
| 13 | $P_C-H_{CC}$ | 锚定菱形的两个度 3 点 |
| 14 | $H_{CC}/3$ | 三种伴点可选 |

除法应在累计后执行，逐边整除会截断贡献。上表中的 $H_{AB}$ 可能昂贵。尤其在高密度图上，直接按锚边枚举候选点对会失去 `EdgeExtensions` 仅用集合和与平方和的计算优势。即使补齐这些项，每个 $F_i$ 仍是一个对称乘积汇总，单独使用时无法区分同一组三个特征在不同伙伴角色间的交换。

## 6　可复核的全枚举

在 5 个标号顶点的所有 $2^{10}=1024$ 张无向简单图上，每图使用全 1 和另外四组随机有符号整数权重，合计 5,120 次。以诱导子图度序列和根的内部度数作独立判别，这对三、四点连通图元已足够。逐一核对 $F_1,\ldots,F_{14}$、9 个模式的质量、实现的 9 个联合通道和 21 个边际通道。整数项逐项相等，双精度对照通过绝对误差 $10^{-12}$ 的阈值。下面的核验脚本可从仓库根目录运行，稠密小图实现只用于复核。

```python
from itertools import combinations
import numpy as np
import torch
import scipy.sparse as sp
from models.orbits import orbit_counts
from models.extensions import EdgeExtensions, PATTERNS

torch.set_num_threads(1)

def factor(A, z):
    s = A @ z
    S2 = A @ (z*z)
    T = ((A * ((A * z) @ A)) @ z) // 2
    inc_u, inc_w = np.triu(A, 1).nonzero()
    B = A[:, inc_u] * A[:, inc_w]
    assert np.array_equal(T, B @ (z[inc_u]*z[inc_w]))
    out = np.zeros((15, len(z)), dtype=np.int64)
    out[3] = T
    out[2] = (s*s-S2)//2 - T
    out[1] = A @ (z*s) - z*s - 2*T
    for v, u in zip(*A.nonzero()):
        # X, Y, I represent L, R, C respectively.
        X, Y, I = A[v].copy(), A[u].copy(), A[v]*A[u]
        X[u], Y[v] = 0, 0
        X, Y = X-I, Y-I
        Z = 1-X-Y-I
        Z[v], Z[u] = 0, 0
        def H(L, R):
            return ((z*L) @ A @ (z*R)) // (2 if L is R else 1)
        def P(L):
            return ((L@z)**2 - L@(z*z)) // 2
        x, y, c = X@z, Y@z, I@z
        xx, yy, xy, cy, cc = H(X,X), H(Y,Y), H(X,Y), H(I,Y), H(I,I)
        out[4:,v] += z[u] * np.array([H(Y,Z), x*y-xy, P(Y)-yy, P(X)-xx, xy,
                                      yy, c*y-cy, xx, cy, P(I)-cc, cc])
    for i, d in [(7,3), (8,2), (12,2), (14,3)]:
        assert (out[i] % d == 0).all()
        out[i] //= d
    return out

def explicit(A, z):
    # Degree sequence and root degree identify each connected 3/4-node orbit.
    roles = {(1,1,2): {1:1, 2:2}, (2,2,2): {2:3},
             (1,1,2,2): {1:4, 2:5}, (1,1,1,3): {1:6, 3:7},
             (2,2,2,2): {2:8}, (1,2,2,3): {1:9, 2:10, 3:11},
             (2,2,3,3): {2:12, 3:13}, (3,3,3,3): {3:14}}
    out = np.zeros((15, len(z)), dtype=np.int64)
    for k in (3, 4):
        for U in combinations(range(len(z)), k):
            deg = A[np.ix_(U,U)].sum(1)
            lookup = roles.get(tuple(sorted(deg)))
            if lookup:
                for v,d in zip(U,deg):
                    out[lookup[d],v] += np.prod(z[[i for i in U if i!=v]])
    return out

def mix(F):
    return np.stack([2*F[3], 2*F[2], F[1], 2*F[13]+6*F[14],
                     2*F[11]+2*F[13], F[10]+2*F[12], 6*F[7]+2*F[11],
                     F[5]+2*F[8], 2*F[6]+2*F[9]])

# Position rows are ordered as in EdgeExtensions.forward: partner, first role, second distinct role.
def slot_rows(m):
    return [
        [m["3-3"], m["3-3"]],
        [m["2-1"], m["2-1"]],
        [m["1-2"], m["1--1"]],
        [2*m["13-13"]+2*m["14-14"], m["13-12"]+2*m["14-14"]],
        [m["11-10"]+m["13-12"], m["11-10"]+2*m["13-13"], 2*m["11-9"]+m["13-12"]],
        [m["10-11"]+m["12-13"], m["10-10"]+m["12-13"], m["10--9"]+2*m["12--12"]],
        [2*m["7-6"]+2*m["11-9"], 2*m["7-6"]+m["11-10"]],
        [m["5-5"]+m["8-8"], m["5-4"]+m["8-8"], m["5--4"]+2*m["8--8"]],
        [2*m["6-7"]+2*m["9-11"], m["6--6"]+m["9--10"]],
    ]

assert tuple(PATTERNS) == ("C","L","R","CC","CL","CR","LL","LR","RR")
idx = np.cumsum([2 + len(set(p)) for p in PATTERNS]) - 1
rng = np.random.default_rng(20261218)
pairs = list(combinations(range(5), 2))
for mask in range(1 << len(pairs)):
    A = np.zeros((5,5), dtype=np.int64)
    for i,(u,v) in enumerate(pairs):
        A[u,v] = A[v,u] = (mask>>i) & 1
    Z = np.vstack([np.ones(5,dtype=np.int64), rng.integers(-3,4,size=(4,5),dtype=np.int64)])
    sums = []
    for z in Z:
        F = factor(A,z)
        np.testing.assert_array_equal(F, explicit(A,z))
        sums.append(mix(F))
    op = EdgeExtensions(sp.csr_matrix(A)).double()
    np.testing.assert_array_equal(op.mass[:,:,0].numpy(), sums[0])
    features = op(torch.tensor(Z.T, dtype=torch.float64), "edge-joint").numpy()
    actual = features[:,idx,:]
    expected = np.stack(sums,axis=2) / np.maximum(1, sums[0][:,:,None])
    np.testing.assert_allclose(actual, expected.transpose(1,0,2), rtol=0, atol=1e-12)
    rows = slot_rows({key: M @ Z.T for key, M in orbit_counts(sp.csr_matrix(A))})
    for j, r in enumerate(rows):
        slot = features[:,idx[j]-len(r):idx[j],:]
        target = np.stack(r,axis=1) / np.maximum(1, sums[0][j,:,None,None])
        np.testing.assert_allclose(slot, target, rtol=0, atol=1e-12)
print("1024 graphs, 5120 weighted checks passed")
```
