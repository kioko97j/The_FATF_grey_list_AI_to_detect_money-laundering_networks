"""Cross-institution federated training.

Each bank / mobile money operator is one Flower NumPyClient holding only transactions where it is sender or receiver.
For customers of OTHER institutions it sees the account number and nothing else (no KYC, no opening date, no activity
elsewhere). Rounds run in this process, because Flower's Ray simulator is poorly supported on Windows; the client class is
a standard Flower client and can be served over the network unchanged.

Scoring: each transaction is scored by the SENDER's institution from its own local graph, for local-only and federated alike.
"""
import copy
import numpy as np, torch
from flwr.client import NumPyClient
from sklearn.metrics import average_precision_score
from ..graph.sampler import TxGraph
from ..train.train_gnn import new_model, run_epoch, predict, val_subset, cosine
from .privacy import mask_update, unmask_sum, clip


def flat(ps): return np.concatenate([np.asarray(p, np.float64).ravel() for p in ps])


def unflat(v, like):
    out, i = [], 0
    for p in like: out.append(v[i:i + p.size].reshape(p.shape).astype(np.float32)); i += p.size
    return out


class AMLClient(NumPyClient):
    def __init__(self, inst, df, nodes, t1, t2, cfg, seed):
        self.inst, self.rng = inst, np.random.default_rng([seed, sum(map(ord, inst))])
        m = ((df.src_inst == inst) | (df.dst_inst == inst)).to_numpy(); self.rows = np.where(m)[0]
        self.G = TxGraph(df[m].reset_index(drop=True), nodes, hide_institutions_except=inst)
        t, own = self.G.df.t.to_numpy(), (self.G.df.src_inst == inst).to_numpy()
        self.tr = np.where(t < t1)[0]
        self.own_va, self.own_te = np.where(own & (t >= t1) & (t < t2))[0], np.where(own & (t >= t2))[0]
        self.vi, self.vw = val_subset(self.G.y, self.own_va, np.random.default_rng(1), k=3000)
        self.model = new_model(cfg, self.G, seed)
        k = int(self.G.y[self.tr].sum()); self.n_examples = k + max(5 * k, 500)      # examples used per epoch after undersampling

    def get_parameters(self, config=None): return [p.detach().numpy().copy() for p in self.model.parameters()]

    def set_parameters(self, ps):
        with torch.no_grad():
            for p, v in zip(self.model.parameters(), ps): p.copy_(torch.from_numpy(np.asarray(v, np.float32)))

    def fit(self, parameters, config):
        self.set_parameters(parameters); ref = [p.detach().clone() for p in self.model.parameters()]
        opt = torch.optim.AdamW(self.model.parameters(), lr=config.get("lr", 2e-3), weight_decay=1e-4)
        mu = config.get("mu", 0.0)
        for _ in range(config.get("local_epochs", 1)):
            run_epoch(self.model, self.G, self.tr, opt, self.rng, prox=(mu, ref) if mu else None)
        return self.get_parameters(), self.n_examples, {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters); p = predict(self.model, self.G, self.vi); y = self.G.y[self.vi]
        ap = average_precision_score(y, p, sample_weight=self.vw) if y.sum() else 0.0
        return 1 - float(ap), len(self.vi), {"pr_auc": float(ap), "n_pos": int(y.sum())}


def collect(clients, n, which):
    """Assemble one score per transaction from whichever institution sent it."""
    p = np.full(n, np.nan)
    for c in clients:
        i = c.own_va if which == "val" else c.own_te
        p[c.rows[i]] = predict(c.model, c.G, i)
    return p


def make_clients(df, nodes, t1, t2, cfg, seed):
    return [AMLClient(i, df, nodes, t1, t2, cfg, seed) for i in sorted(set(df.src_inst) | set(df.dst_inst))]


def local_only(clients, init, epochs, log=print):
    for c in clients:
        c.set_parameters(init); opt = torch.optim.AdamW(c.model.parameters(), lr=2e-3, weight_decay=1e-4); best, st = -1, None
        for ep in range(epochs):
            for g in opt.param_groups: g["lr"] = cosine(2e-3, ep, epochs)
            run_epoch(c.model, c.G, c.tr, opt, c.rng); ps = c.get_parameters(); ap = c.evaluate(ps, {})[2]["pr_auc"]
            if ap > best: best, st = ap, ps
        c.set_parameters(st)
        if log: log(f"  local {c.inst}: val PR-AUC {best:.3f}")


def federated(clients, init, rounds, mu=0.0, clip_norm=None, noise=0.0, seed=0, log=print):
    """FedAvg (mu=0) or FedProx. Optional client-level DP (clip + Gaussian noise); aggregation is always masked."""
    glob, best, best_ps, hist, rng = [p.copy() for p in init], -1, init, [], np.random.default_rng(seed)
    n = np.array([c.n_examples for c in clients], float)
    w = np.full(len(clients), 1 / len(clients)) if clip_norm else n / n.sum()      # DP needs a fixed per-client weight
    for r in range(rounds):
        sent = []
        for i, c in enumerate(clients):
            ps, _, _ = c.fit([p.copy() for p in glob], {"mu": mu, "lr": cosine(2e-3, r, rounds)}); d = flat(ps) - flat(glob)
            if clip_norm: d = clip(d, clip_norm)
            sent.append(mask_update(d * w[i], i, len(clients), seed * 1000 + r))
        upd = unmask_sum(sent)
        if noise: upd = upd + rng.normal(0, noise * clip_norm / len(clients), len(upd))
        glob = unflat(flat(glob) + upd, glob)
        ev = [c.evaluate(glob, {})[2] for c in clients]; k = np.array([e["n_pos"] for e in ev], float)
        ap = float(np.dot([e["pr_auc"] for e in ev], k) / max(k.sum(), 1)); hist.append(ap)
        if log: log(f"  round {r:2d} val PR-AUC {ap:.4f}")
        if ap > best: best, best_ps = ap, [p.copy() for p in glob]
    for c in clients: c.set_parameters(best_ps)
    size = sum(p.size for p in glob)
    return dict(history=hist, megabytes=2 * 4 * size * len(clients) * rounds / 1e6, params=size)
