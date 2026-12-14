"""Leak-free transaction features.

RULE: a feature of a transaction at time t uses only transactions with time STRICTLY BEFORE t. Transactions in the same
second do not see each other. tests/test_leakage.py enforces this by deleting the future and checking nothing moves.

All scaling is fixed (log1p and constants), never fitted, so there is no train/test leakage through a scaler and
federated clients need not share statistics.
"""
import numpy as np, pandas as pd
from numba import njit

H, D = 3600, 86400
KINDS = ["wallet", "bank_acct", "agent", "paybill", "branch"]
TTYPES = ["P2P", "TILL", "PAYBILL", "CASH_IN", "CASH_OUT", "BANK_TO_WALLET", "WALLET_TO_BANK", "BANK_TRANSFER",
          "LOAN", "LOAN_REPAY", "PAYBILL_TO_BANK", "CASH_DEPOSIT"]
LOOKBACK = 400   # most recent transactions inspected per account and direction (bounds the cost of hubs)

_STATS = ["n1h", "n24h", "n7d", "sum24h", "sum7d", "uniq24h", "uniq7d", "since_last"]
GRAPH_FEATS = ([f"{v}_{d}_{s}" for v in ("src", "dst") for d in ("out", "in") for s in _STATS] +
               ["src_amt_z30d", "src_passthrough24h", "src_matched_in24h", "src_dwell", "src_new_receivers24h",
                "dst_new_senders24h", "dst_paid_src_before7d", "pair_prior7d", "closes_cycle3d", "src_fan_in_then_out"])


def csr(key, n):
    """Edge ids grouped by node, in time order (edges are already time-sorted)."""
    order = np.argsort(key, kind="stable"); ptr = np.zeros(n + 1, np.int64)
    np.add.at(ptr, key + 1, 1)
    return np.cumsum(ptr), order.astype(np.int64)


@njit(cache=True)
def _window(v, t, ptr, idx, hi, T, A, other, created, stamp, tag, out, o):
    """Trailing-window statistics for node v in one direction; returns (#distinct 24h partners with young accounts)."""
    c1 = c24 = c7 = u24 = u7 = 0; s24 = s7 = 0.0; last = -1.0; young = 0
    k = hi; lo = max(ptr[v], hi - LOOKBACK)
    while k > lo:
        k -= 1; e = idx[k]; dt = t - T[e]
        if dt > 7 * D: break
        if last < 0: last = dt
        p = other[e]; new = stamp[p] != tag
        stamp[p] = tag
        c7 += 1; s7 += A[e]; u7 += new
        if dt <= D:
            c24 += 1; s24 += A[e]; u24 += new
            if new and 0 <= T[e] - created[p] * D < 30 * D: young += 1   # unknown opening date (other institution) never counts
        if dt <= H: c1 += 1
    out[o:o + 8] = np.array([c1, c24, c7, s24, s7, u24, u7, last if last >= 0 else 30.0 * D])
    return young


@njit(cache=True)
def _graph_feats(T, S, R, A, hub, created, op, oi, ip, ii, n):
    m = len(T); F = np.zeros((m, 42)); stamp = np.full(n, -1, np.int64); tag = 0
    ohi, ihi = op[:-1].copy(), ip[:-1].copy()       # edges strictly before the current time
    a = 0
    while a < m:
        b = a
        while b < m and T[b] == T[a]: b += 1
        for e in range(a, b):
            s, r, t, x = S[e], R[e], T[e], A[e]; f = F[e]
            ys = _window(s, t, op, oi, ohi[s], T, A, R, created, stamp, tag, f, 0); tag += 1
            _window(s, t, ip, ii, ihi[s], T, A, S, created, stamp, tag, f, 8); tag += 1
            _window(r, t, op, oi, ohi[r], T, A, R, created, stamp, tag, f, 16); tag += 1
            yr = _window(r, t, ip, ii, ihi[r], T, A, S, created, stamp, tag, f, 24); tag += 1
            # amount against the sender's own last 30 days (log scale)
            c = 0; m1 = m2 = 0.0; pair = 0
            for k in range(ohi[s] - 1, max(op[s], ohi[s] - LOOKBACK) - 1, -1):
                q = oi[k]
                if t - T[q] > 30 * D: break
                l = np.log1p(A[q]); c += 1; m1 += l; m2 += l * l
                if R[q] == r and t - T[q] <= 7 * D: pair += 1
            if c >= 3:
                mu = m1 / c; f[32] = (np.log1p(x) - mu) / (np.sqrt(max(m2 / c - mu * mu, 0)) + 0.3)
            f[33] = min((f[3] + x) / (f[11] + 1.0), 5.0) if f[11] > 0 else 0.0     # out / in over 24h
            best = 1.0; dwell = 7.0 * D
            for k in range(ihi[s] - 1, max(ip[s], ihi[s] - 60) - 1, -1):           # similar amount received recently?
                q = ii[k]
                if t - T[q] > D: break
                g = abs(A[q] - x) / max(A[q], x)
                if g < best: best = g; dwell = t - T[q]
            f[34] = 1 - best; f[35] = dwell; f[36] = ys; f[37] = yr
            for k in range(ohi[r] - 1, max(op[r], ohi[r] - LOOKBACK) - 1, -1):
                q = oi[k]
                if t - T[q] > 7 * D: break
                if R[q] == s: f[38] = 1; break
            f[39] = pair
            # time-respecting path r -> ... -> s in the last 3 days: this payment would close a cycle (length 2-5)
            found = 0
            if not hub[s] and not hub[r]:
                qn = np.empty(600, np.int64); qt = np.empty(600, np.int64); qd = np.empty(600, np.int64)
                qn[0], qt[0], qd[0] = s, t, 1; h, tl = 0, 1
                while h < tl and not found:
                    v, tv, dp = qn[h], qt[h], qd[h]; h += 1; seen = 0
                    k = ihi[v] - 1
                    while k >= ip[v] and seen < 12:
                        q = ii[k]; k -= 1
                        if t - T[q] > 3 * D: break
                        if T[q] >= tv: continue
                        seen += 1
                        if S[q] == r: found = dp + 1; break
                        if dp < 4 and tl < 600 and not hub[S[q]]: qn[tl], qt[tl], qd[tl] = S[q], T[q], dp + 1; tl += 1
            f[40] = 1.0 / found if found else 0.0
            f[41] = np.log1p(f[13]) * np.log1p(f[5])                              # many in AND many out
        for e in range(a, b): ohi[S[e]] += 1; ihi[R[e]] += 1
        a = b
    return F


@njit(cache=True)
def _ports(S, R, op, oi, ip, ii, n):
    """Port numbers (Multi-GNN): rank of each counterparty by first appearance, plus the count of earlier parallel edges.
    Causal, because numbering only depends on earlier edges."""
    P = np.zeros((len(S), 3))
    for rev in range(2):
        ptr, idx, oth = (ip, ii, S) if rev == 0 else (op, oi, R)
        num = np.full(n, -1, np.int64); cnt = np.zeros(n, np.int64)
        for v in range(n):
            c = 0
            for k in range(ptr[v], ptr[v + 1]):
                u = oth[idx[k]]
                if num[u] < 0: num[u] = c; c += 1
                P[idx[k], rev] = num[u]
                if rev == 0: P[idx[k], 2] = cnt[u]; cnt[u] += 1
            for k in range(ptr[v], ptr[v + 1]): u = oth[idx[k]]; num[u] = -1; cnt[u] = 0
    return P


def raw_features(df, nodes):
    """What a monitoring system sees by looking at ONE transaction."""
    s, r, t = df.src.to_numpy(), df.dst.to_numpy(), df.t.to_numpy()
    ts = pd.DatetimeIndex(df.timestamp); hr = (t % D) / D * 2 * np.pi
    cr, kyc = nodes.created.to_numpy(), nodes.kyc_tier.to_numpy()
    age = lambda v: np.log1p(np.maximum(t / D - cr[v], 0)) / 4
    X = {"log_amount": np.log1p(df.amount.to_numpy()) / 5, "hour_sin": np.sin(hr), "hour_cos": np.cos(hr),
         "weekend": (ts.day_of_week >= 5).astype(float), "month_end": ((ts.day >= 25) | (ts.day <= 3)).astype(float),
         "src_age": age(s), "dst_age": age(r), "src_kyc": kyc[s] / 3, "dst_kyc": kyc[r] / 3,
         "round_amount": (df.amount.to_numpy() % 100 == 0).astype(float)}
    for k in TTYPES: X[f"tt_{k}"] = (df.ttype.to_numpy() == k).astype(float)
    return pd.DataFrame(X, dtype=np.float32)


def arrays(df, nodes):
    n = len(nodes); T, S, R = (df[c].to_numpy(np.int64) for c in ("t", "src", "dst"))
    assert (np.diff(T) >= 0).all(), "transactions must be sorted by time"
    return T, S, R, df.amount.to_numpy(float), n, *csr(S, n), *csr(R, n)


def graph_features(df, nodes):
    T, S, R, A, n, op, oi, ip, ii = arrays(df, nodes)
    hub = np.isin(nodes.kind.to_numpy(), ["agent", "branch"]) | nodes.category.isin(["utility", "lender"]).to_numpy()
    F = _graph_feats(T, S, R, A, hub, nodes.created.to_numpy(np.int64), op, oi, ip, ii, n)
    X = pd.DataFrame(F, columns=GRAPH_FEATS)
    for c in X.columns:
        if c not in ("src_amt_z30d", "src_passthrough24h", "src_matched_in24h", "dst_paid_src_before7d", "closes_cycle3d", "src_fan_in_then_out"):
            X[c] = np.log1p(X[c]) / (5 if ("sum" in c or "since" in c or "dwell" in c) else 2)
    X["src_amt_z30d"] = X.src_amt_z30d.clip(-5, 5) / 2
    return X.astype(np.float32)


def ports(df, nodes):
    T, S, R, A, n, op, oi, ip, ii = arrays(df, nodes)
    return (np.log1p(_ports(S, R, op, oi, ip, ii, n)) / 3).astype(np.float32)


def time_split(t, a=0.6, b=0.8):
    """60/20/20 by time, never random."""
    t = np.asarray(t); t1, t2 = t[int(a * len(t))], t[int(b * len(t))]
    return t < t1, (t >= t1) & (t < t2), t >= t2
