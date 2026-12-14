"""Baselines: fixed rules (current practice) and gradient boosting, without and with graph features."""
import numpy as np, xgboost as xgb
from ..graph.features import GRAPH_FEATS

RULES = {  # thresholds are typical-looking ASSUMPTIONS; replace with a partner's real rule book
    "large_amount": lambda d, g: d.amount >= 100_000,
    "many_out_24h": lambda d, g: g.src_n24h >= 10,
    "many_new_receivers": lambda d, g: g.src_new >= 5,
    "many_senders_24h": lambda d, g: g.dst_uniq_in >= 10,
    "quick_cash_out": lambda d, g: (d.ttype == "CASH_OUT") & (g.dwell <= 3600) & (g.match >= 0.9) & (d.amount >= 5000),
    "pass_through": lambda d, g: (d.ttype != "CASH_OUT") & (g.dwell <= 3600) & (g.match >= 0.9) & (d.amount >= 10000),
}


def rule_scores(df, nodes, X_graph):
    """Score = number of rules that fire; alert = at least one (logical OR)."""
    import pandas as pd
    g = pd.DataFrame({"src_n24h": np.expm1(X_graph.src_out_n24h * 2), "src_new": np.expm1(X_graph.src_new_receivers24h * 2),
                      "dst_uniq_in": np.expm1(X_graph.dst_in_uniq24h * 2), "dwell": np.expm1(X_graph.src_dwell * 5),
                      "match": X_graph.src_matched_in24h})
    k = nodes.kind.to_numpy(); cust_s = np.isin(k[df.src], ["wallet", "bank_acct"]); cust_r = np.isin(k[df.dst], ["wallet", "bank_acct"])
    hit = {n: np.asarray(f(df, g)) & (cust_r if "senders" in n else cust_s) for n, f in RULES.items()}
    return np.sum(list(hit.values()), 0).astype(float), hit


def fit_xgb(X, y, tr, va, seed=0):
    m = xgb.XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                          scale_pos_weight=float(np.sqrt((y[tr] == 0).sum() / max(y[tr].sum(), 1))), eval_metric="aucpr",
                          early_stopping_rounds=50, tree_method="hist", n_jobs=4, random_state=seed)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    return m
