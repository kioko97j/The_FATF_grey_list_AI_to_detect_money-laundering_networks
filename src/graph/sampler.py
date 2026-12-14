"""Causal temporal neighbourhood sampler.

PyG's LinkNeighborLoader needs compiled extensions on Windows and, used on a whole period, lets a transaction
aggregate messages from LATER ones. Here each target transaction gets its own small subgraph holding only strictly
earlier transactions: the k most recent in- and out-edges per account, per hop. One disjoint subgraph per target also
gives exact ego IDs and something directly explainable.
"""
import numpy as np, torch
from numba import njit
from .features import arrays, raw_features, graph_features, ports, KINDS


@njit(cache=True)
def _hi(idx, lo, hi, T, t):
    while lo < hi:
        m = (lo + hi) // 2
        if T[idx[m]] < t: lo = m + 1
        else: hi = m
    return lo


@njit(cache=True)
def _sample(targets, T, S, R, op, oi, ip, ii, fan, n, window, hub):
    cap_e = 1; w = 2
    for k in fan: w = w * 2 * k; cap_e += w
    m = len(targets); cap = min(m * cap_e, 40_000_000)
    N = np.empty(m * 2 + cap, np.int64); NG = np.empty(m * 2 + cap, np.int64)
    E = np.empty(cap, np.int64); LS = np.empty(cap, np.int64); LR = np.empty(cap, np.int64)
    EG = np.empty(cap, np.int64)
    ns = np.full(n, -1, np.int64); loc = np.zeros(n, np.int64); es = np.full(len(T), -1, np.int64)
    nn = ne = 0; tpos = np.empty(m, np.int64); epos = np.empty((m, 2), np.int64)
    for g in range(m):
        e0 = targets[g]; t = T[e0]
        for c, v in enumerate((S[e0], R[e0])):
            if ns[v] != g: ns[v] = g; loc[v] = nn; N[nn] = v; NG[nn] = g; nn += 1
            epos[g, c] = loc[v]
        E[ne] = e0; LS[ne] = loc[S[e0]]; LR[ne] = loc[R[e0]]; EG[ne] = g; tpos[g] = ne; es[e0] = g; ne += 1
        a, b = epos[g].min(), nn
        for k in fan:
            for q in range(a, b):
                v = N[q]
                if hub[v] and q > max(epos[g, 0], epos[g, 1]): continue     # never expand THROUGH agents/utilities
                for d in range(2):
                    ptr, idx = (op, oi) if d == 0 else (ip, ii)
                    hi = _hi(idx, ptr[v], ptr[v + 1], T, t)
                    for z in range(hi - 1, max(ptr[v], hi - k) - 1, -1):
                        e = idx[z]
                        if t - T[e] > window: break
                        if es[e] == g: continue
                        es[e] = g
                        for u in (S[e], R[e]):
                            if ns[u] != g: ns[u] = g; loc[u] = nn; N[nn] = u; NG[nn] = g; nn += 1
                        E[ne] = e; LS[ne] = loc[S[e]]; LR[ne] = loc[R[e]]; EG[ne] = g; ne += 1
            a, b = b, nn
    return N[:nn].copy(), NG[:nn].copy(), E[:ne].copy(), LS[:ne].copy(), LR[:ne].copy(), EG[:ne].copy(), tpos, epos


class TxGraph:
    """All arrays needed to train on and score one (possibly partial) view of the transaction graph."""

    def __init__(self, df, nodes, fan=(8, 4), window_days=14, X_graph=None, hide_institutions_except=None):
        self.df, self.nodes, self.fan, self.window = df, nodes, np.array(fan), window_days * 86400
        self.arr = arrays(df, nodes)
        vis = np.ones(len(nodes), bool)
        if hide_institutions_except is not None:
            # A federated client knows KYC and opening dates only for its OWN customers.
            vis = nodes.institution.to_numpy() == hide_institutions_except
            nodes = nodes.copy(); nodes.loc[~vis, "created"] = 10 ** 6; nodes.loc[~vis, "kyc_tier"] = 0
        self.X_raw = raw_features(df, nodes)
        self.X_graph = graph_features(df, nodes) if X_graph is None else X_graph
        self._raw, self._graph = self.X_raw.to_numpy(np.float32), self.X_graph.to_numpy(np.float32)
        self.ports = ports(df, nodes)
        self.hub = np.isin(nodes.kind.to_numpy(), ["agent", "branch"]) | nodes.category.isin(["utility", "lender", "school", "sacco"]).to_numpy()
        self.y = df.is_laundering.to_numpy(np.int64)
        k = nodes.kind.to_numpy()
        self.kind = np.stack([k == x for x in KINDS] + [vis], 1).astype(np.float32)
        self.created, self.kyc = nodes.created.to_numpy(float), nodes.kyc_tier.to_numpy(float) / 3
        s_i, r_i = df.src_inst.to_numpy(), df.dst_inst.to_numpy()
        sb = np.char.startswith(s_i.astype(str), "BANK"); rb = np.char.startswith(r_i.astype(str), "BANK")
        self.cross = np.stack([s_i != r_i, sb & ~rb, ~sb & rb], 1).astype(np.float32)
        # Auxiliary account label: a mule or controller that has laundered up to and including this transaction.
        T, S, R = self.arr[:3]; bad = np.isin(nodes.role.to_numpy(), ["mule", "controller"]); first = np.full(len(nodes), np.inf)
        for e in np.where(self.y == 1)[0]:
            for v in (S[e], R[e]): first[v] = min(first[v], T[e])
        self.y_acct = np.stack([bad[S] & (first[S] <= T), bad[R] & (first[R] <= T)], 1).astype(np.float32)

    def batch(self, targets):
        T, S, R, A, n, op, oi, ip, ii = self.arr; targets = np.asarray(targets, np.int64)
        N, NG, E, LS, LR, EG, tpos, epos = _sample(targets, T, S, R, op, oi, ip, ii, self.fan, n, self.window, self.hub)
        t = T[targets]; f = torch.from_numpy
        age = np.log1p(np.maximum(t[NG] / 86400 - self.created[N], 0)) / 4
        x = np.concatenate([self.kind[N], age[:, None], self.kyc[N, None]], 1).astype(np.float32)
        ego = np.zeros((len(N), 2), np.float32); ego[epos[:, 0], 0] = 1; ego[epos[:, 1], 1] = 1
        return dict(x=f(x), ego=f(ego), edge_index=f(np.stack([LS, LR])), e_raw=f(self._raw[E]),
                    e_graph=f(self._graph[E]), e_port=f(self.ports[E]), e_cross=f(self.cross[E]),
                    dt=f(((t[EG] - T[E]) / 3600).astype(np.float32)), target=f(tpos), ends=f(epos), node_id=N, edge_id=E,
                    y=f(self.y[targets]), y_acct=f(self.y_acct[targets]))
