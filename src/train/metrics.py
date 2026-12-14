"""Metrics for rare-event detection. Thresholds always come from the validation period."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[min(int(f.argmax()), len(th) - 1)])


def account_labels_scores(df, nodes, p):
    """Account risk = highest score among its transactions. Agents, branches and tills are not suspects."""
    n = len(nodes); sc = np.full(n, -np.inf); lab = np.zeros(n, bool)
    sus = np.isin(nodes.role.to_numpy(), ["mule", "controller"])
    for c in ("src", "dst"):
        v = df[c].to_numpy(); np.maximum.at(sc, v, p); lab[v[df.is_laundering.to_numpy() == 1]] = True
    seen = np.zeros(n, bool); seen[df.src] = seen[df.dst] = True
    m = seen & np.isin(nodes.kind.to_numpy(), ["wallet", "bank_acct"])
    return (lab & sus)[m], sc[m]


def evaluate(df, nodes, p, thr, alerts_per_day=20):
    """df: test rows; p: scores; thr: chosen on validation."""
    y = df.is_laundering.to_numpy(); hit = p >= thr; tp = int((hit & (y == 1)).sum())
    prec, rec = tp / max(hit.sum(), 1), tp / max(y.sum(), 1)
    k = min(int(alerts_per_day * max((df.t.max() - df.t.min()) / 86400, 1)), len(y)); top = np.argsort(-p, kind="stable")[:k]
    out = dict(pr_auc=average_precision_score(y, p), f1=2 * prec * rec / max(prec + rec, 1e-12), precision=prec, recall=rec,
               alerts=int(hit.sum()), precision_at_budget=float(y[top].mean()), recall_at_budget=float(y[top].sum() / max(y.sum(), 1)),
               fpr=float((hit & (y == 0)).sum() / max((y == 0).sum(), 1)))
    neg = np.sort(p[y == 0])[::-1]; cut = neg[int(0.001 * len(neg))]
    out["recall_at_fpr_0.1pct"] = float((p[y == 1] > cut).mean())
    L = df[y == 1].assign(hit=hit[y == 1]); g = L.groupby("group")
    out["network_recall"] = float(g.hit.any().mean())
    first = g.t.min(); det = L[L.hit].groupby("group").t.min()
    out["median_detection_delay_h"] = float((det - first.reindex(det.index)).median() / 3600) if len(det) else float("nan")
    out["recall_by_pattern"] = {k: float(v) for k, v in L.groupby("pattern").hit.mean().items()}
    ya, sa = account_labels_scores(df, nodes, p); out["account_pr_auc"] = float(average_precision_score(ya, sa))
    return {k: (v if isinstance(v, (dict, int)) else float(v)) for k, v in out.items()}
