"""Connected edge extensions with closure-conditioned role distributions."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

from config import ROLE_PAIR_ENCODINGS, ROLE_STAT_ENCODINGS
from .layers import BackboneRoute
from .orbits import normalize, orbit_counts, sparse_tensor
from .role_tables import degree_marks


# Per rooted event, the two extension slots (not the partner) are weighted
# by their number of completions. Repeated roles are ordered, so one matrix
# describes either slot. Each Z pattern is necessarily closed and connected.
# These expressions follow by counting each possible anchor in the induced
# 4-node orbit. The unit tests compare them to explicit connected events.
SLOT_RELATIONS = (
    ("CC", False, ((1, "13-12"),), ((1, "13-12"),)),
    ("CC", True, ((2, "14-14"),), ((2, "14-14"),)),
    ("CL", False, ((1, "11-10"),), ((2, "11-9"),)),
    ("CL", True, ((2, "13-13"),), ((1, "13-12"),)),
    ("CR", False, ((1, "10-10"),), ((1, "10--9"),)),
    ("CR", True, ((1, "12-13"),), ((2, "12--12"),)),
    ("LL", False, ((2, "7-6"),), ((2, "7-6"),)),
    ("LL", True, ((1, "11-10"),), ((1, "11-10"),)),
    ("LR", False, ((1, "5-4"),), ((1, "5--4"),)),
    ("LR", True, ((1, "8-8"),), ((2, "8--8"),)),
    ("RR", False, ((1, "6--6"),), ((1, "6--6"),)),
    ("RR", True, ((1, "9--10"),), ((1, "9--10"),)),
    ("CZ", True, ((1, "10-11"),), ((1, "10--9"),)),
    ("LZ", True, ((1, "5-5"),), ((1, "5--4"),)),
    ("RZ", True, ((1, "4--5"),), ((1, "4---4"),)),
)
ROLE_PAIRS = ("CC", "CL", "CR", "LL", "LR", "RR", "CZ", "LZ", "RZ")
ROLE_WIDTHS = {"clr-role": 20, "z-role": 20, "z-joint": 38, "closure": 4,
               "closure-role": 24, "conditional-closure": 18}


def _sum_rows(matrix):
    return np.asarray(matrix.sum(axis=1)).ravel()


def _distribution(counts):
    return counts / np.maximum(1, counts.sum(-1, keepdims=True))


def slot_matrices(a):
    needed = {key for _, _, left, right in SLOT_RELATIONS for _, key in left + right}
    matrices = {}
    for key, matrix in orbit_counts(a):
        if key in needed:
            matrix.eliminate_zeros()
            matrices[key] = matrix.astype(np.int64)

    def combine(terms):
        return sum((factor * matrices[key] for factor, key in terms),
                   sp.csr_matrix(a.shape, dtype=np.int64))

    for pair, closed, left, right in SLOT_RELATIONS:
        yield pair, closed, combine(left), combine(right)


class RoleBank(nn.Module):
    def __init__(self, a, branch):
        super().__init__()
        n = a.shape[0]
        marks = F.one_hot(degree_marks(torch.from_numpy(np.diff(a.indptr)).long()), 4).numpy()
        # For role marginals count each extension appearance once per ordered event.
        clr = np.zeros((n, 4, 4), dtype=np.int64)
        all_roles = np.zeros_like(clr)
        joint = np.zeros((n, len(ROLE_PAIRS), 2), dtype=np.int64)
        if branch == "role-pool":
            pooled = [sp.csr_matrix(a.shape, dtype=np.int64) for _ in range(4)]
        elif branch == "closure-features":
            pooled = [sp.csr_matrix(a.shape, dtype=np.int64) for _ in range(4)]
        for pair, closed, left, right in slot_matrices(a):
            count = _sum_rows(left)
            if not np.array_equal(count, _sum_rows(right)):
                raise ArithmeticError(f"Mismatched extension masses for {pair}, closed={closed}")
            joint[:, ROLE_PAIRS.index(pair), int(closed)] = count
            for role, matrix in zip(pair, (left, right)):
                r = "CLRZ".index(role)
                hist = matrix @ marks
                all_roles[:, r] += hist
                if "Z" not in pair:
                    clr[:, r] += hist
                if branch == "role-pool":
                    pooled[r] = pooled[r] + matrix
            # Distinct slot distributions for open and closed CLR events.
            # By pooling over patterns we isolate the additional closure bit.
            if branch == "closure-features" and "Z" not in pair:
                offset = 2 * int(closed)
                pooled[offset] = pooled[offset] + left
                pooled[offset + 1] = pooled[offset + 1] + right

        def register(name, value):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32), persistent=False)

        def marginal(hist):
            return np.concatenate((np.log1p(hist.sum(-1, keepdims=True)), _distribution(hist)), -1).reshape(n, -1)

        counts = joint.sum(-1)
        closure_count = joint[:, :6].sum(1)
        register("clr_role", marginal(clr))
        register("z_role", marginal(all_roles))
        register("z_joint", np.concatenate((marginal(all_roles), np.log1p(counts), _distribution(counts)), -1))
        register("closure", np.concatenate((np.log1p(closure_count), _distribution(closure_count)), -1))
        joint_clr = joint[:, :6].reshape(n, 12)
        register("closure_role", np.concatenate((np.log1p(joint_clr), _distribution(joint_clr)), -1))
        conditional = np.concatenate((np.log1p(counts[:, :6]), _distribution(joint[:, :6]).reshape(n, 12)), -1)
        register("conditional_closure", conditional)

        if branch != "role-stats":
            active = np.stack([_sum_rows(m) > 0 for m in pooled], axis=1)
            packed = sp.vstack([normalize(m) for m in pooled], format="csr")
            packed.eliminate_zeros()
            if packed.shape[0] * n <= 128 * 1024**2:
                operator = torch.from_numpy(packed.toarray()).float()
            else:
                operator = sparse_tensor(packed)
            self.register_buffer("pool", operator, persistent=False)
            self.register_buffer("active", torch.from_numpy(active), persistent=False)

    def pooled(self, z):
        return torch.mm(self.pool, z).view(4, z.size(0), -1).transpose(0, 1)


class RoleRoute(BackboneRoute):
    def __init__(self, hidden_dim, width, mode):
        super().__init__(hidden_dim)
        self.structure_encoding = mode
        if mode in ROLE_STAT_ENCODINGS:
            self.mix = nn.Linear(ROLE_WIDTHS[mode], width, bias=False)
        else:
            self.project = nn.Linear(hidden_dim, width, bias=False)
            channels = 6 if mode in ROLE_PAIR_ENCODINGS else 2 if mode == "closure-feature" else 1
            self.mix = nn.Linear(channels * width, width, bias=False)
            if mode == "adaptive-role-aggregation":
                self.role_gate = nn.Linear(hidden_dim + 4 * width, 4)
                nn.init.zeros_(self.role_gate.weight)
                nn.init.zeros_(self.role_gate.bias)
        self.output = nn.Linear(width, hidden_dim, bias=False)
        nn.init.zeros_(self.output.weight)
        self.gate = nn.Linear(hidden_dim + width, hidden_dim)

    def forward(self, hidden, own, zero, graph):
        mode = self.structure_encoding
        base = super().forward(hidden, own, zero, graph)
        if mode in ROLE_STAT_ENCODINGS:
            features = getattr(graph.role_bank, mode.replace("-", "_"))
        else:
            z = F.layer_norm(self.project(own), (self.project.out_features,))
            if mode in ROLE_PAIR_ENCODINGS:
                features = graph.extensions.pair_moments(z, mode).flatten(1)
            else:
                bank = graph.role_bank
                pooled = bank.pooled(z)
                if mode == "closure-feature":
                    features = torch.cat((pooled[:, 0] * pooled[:, 1], pooled[:, 2] * pooled[:, 3]), -1)
                elif mode == "role-sum":
                    features = pooled.sum(1)
                elif mode == "role-pooling":
                    features = pooled.sum(1) / bank.active.sum(1, keepdim=True).clamp_min(1)
                else:
                    scores = self.role_gate(torch.cat((base, pooled.flatten(1)), -1))
                    weights = scores.masked_fill(~bank.active, torch.finfo(scores.dtype).min).softmax(1)
                    features = (pooled * (weights * bank.active).unsqueeze(-1)).sum(1)
        context = F.gelu(self.mix(features))
        gate = self.gate(torch.cat((base, context), dim=1)).sigmoid()
        return base + gate * self.output(context)
