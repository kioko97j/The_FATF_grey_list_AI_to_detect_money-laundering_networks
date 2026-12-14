"""GNN training: keep every laundering edge, undersample legitimate ones during TRAINING only, then correct the logit."""
import copy, time
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import average_precision_score
from ..models.gnn import MuleGNN
from ..graph.features import GRAPH_FEATS


def cosine(lr, i, n):
    """Learning rate at step i of n, decaying to 5%."""
    return lr * (0.05 + 0.475 * (1 + np.cos(np.pi * i / n)))


def new_model(cfg, G, seed):
    torch.manual_seed(seed); d = (G.X_raw.shape[1], len(GRAPH_FEATS), G.kind.shape[1] + 2)
    m = MuleGNN(cfg, *d); m.dims = list(d); return m


def loss_fn(model, b, pos_weight):
    z, acct = model(b); l = F.binary_cross_entropy_with_logits(z, b["y"].float(), pos_weight=torch.tensor(pos_weight))
    if acct is not None: l = l + 0.3 * F.binary_cross_entropy_with_logits(acct, b["y_acct"])
    return l


def epoch_targets(y, idx, ratio, rng):
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    k = min(len(neg), max(int(ratio * len(pos)), 500))
    return rng.permutation(np.concatenate([pos, rng.choice(neg, k, replace=False)]))


def run_epoch(model, G, idx, opt, rng, ratio=5, bs=256, pos_weight=1.0, prox=None, max_steps=None):
    model.train(); tot = n = 0
    T = epoch_targets(G.y, idx, ratio, rng)
    for s, i in enumerate(range(0, len(T), bs)):
        if max_steps and s >= max_steps: break
        loss = loss_fn(model, G.batch(T[i:i + bs]), pos_weight); obj = loss
        if prox is not None:
            mu, ref = prox; obj = loss + mu / 2 * sum(((p - q) ** 2).sum() for p, q in zip(model.parameters(), ref))
        opt.zero_grad(); obj.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        tot += float(loss.detach()); n += 1
    return tot / max(n, 1)


@torch.no_grad()
def predict(model, G, idx, bs=1024):
    """Raw logits. Ranking and validation-chosen thresholds are unaffected by the undersampling offset."""
    model.eval(); return np.concatenate([model(G.batch(idx[i:i + bs]))[0].numpy() for i in range(0, len(idx), bs)]) if len(idx) else np.zeros(0)


def val_subset(y, va, rng, k=12000):
    """All positives plus a weighted random subset of negatives: an unbiased, cheap PR-AUC for early stopping."""
    pos, neg = va[y[va] == 1], va[y[va] == 0]; s = rng.choice(neg, min(k, len(neg)), replace=False)
    return np.concatenate([pos, s]), np.concatenate([np.ones(len(pos)), np.full(len(s), len(neg) / len(s))])


def train(cfg, G, tr, va, seed=0, epochs=12, patience=5, lr=2e-3, log=print):
    rng = np.random.default_rng(seed); model = new_model(cfg, G, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    tr, va = np.where(tr)[0], np.where(va)[0]; vi, vw = val_subset(G.y, va, np.random.default_rng(123))
    best, state, bad, t0 = -1, None, 0, time.time()
    for ep in range(epochs):
        for g in opt.param_groups: g["lr"] = cosine(lr, ep, epochs)
        l = run_epoch(model, G, tr, opt, rng); ap = average_precision_score(G.y[vi], predict(model, G, vi), sample_weight=vw)
        if log: log(f"  epoch {ep:2d} loss {l:.4f} val PR-AUC {ap:.4f} ({time.time() - t0:.0f}s)")
        if ap > best: best, state, bad = ap, copy.deepcopy(model.state_dict()), 0
        else: bad += 1
        if bad >= patience: break
    model.load_state_dict(state); return model, best
