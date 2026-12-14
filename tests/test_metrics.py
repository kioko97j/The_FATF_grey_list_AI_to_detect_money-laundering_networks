import numpy as np
from src.train.metrics import evaluate, best_f1_threshold


def test_metrics_do_not_depend_on_score_scale(data):
    """Regression: negative logits were once clipped to zero in the account-level metric."""
    df, nodes = data; p = np.random.default_rng(0).normal(0, 1, len(df)) + df.is_laundering * 2; p = p.to_numpy(); q = 1 / (1 + np.exp(-(p - 9)))
    a, b = (evaluate(df, nodes, s, best_f1_threshold(df.is_laundering, s)) for s in (p - 9, q))
    for k in ("pr_auc", "f1", "account_pr_auc", "network_recall", "recall_at_fpr_0.1pct"): assert abs(a[k] - b[k]) < 1e-6, k
