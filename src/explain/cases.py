"""Group alerts into cases (suspected networks) and build the evidence pack: the ONLY input the report writer may see."""
import numpy as np, networkx as nx


def linkable(nodes):
    return ~(np.isin(nodes.kind.to_numpy(), ["agent", "branch"]) | nodes.category.isin(["utility", "lender", "school", "sacco"]).to_numpy())


def build_cases(df, nodes, alert_idx, hours=72):
    """Union alerts that share a customer, business account or till within `hours`. Agents never link cases."""
    ok = linkable(nodes); par = {int(e): int(e) for e in alert_idx}
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    T, last = df.t.to_numpy(), {}
    for e in sorted(par):
        for v in (df.src.iat[e], df.dst.iat[e]):
            if not ok[v]: continue
            if v in last and T[e] - T[last[v]] <= hours * 3600: par[find(e)] = find(last[v])
            last[v] = e
    out = {}
    for e in par: out.setdefault(find(e), []).append(e)
    return sorted((sorted(v) for v in out.values()), key=len, reverse=True)


def match_typology(d, nodes):
    """Transparent rules, so an officer can check why a case got its label."""
    tt = d.ttype.value_counts(); b2w = d[d.ttype == "BANK_TO_WALLET"]
    fan = int(b2w.groupby("src").dst.nunique().max()) if len(b2w) else 0
    cash, w2b = int(tt.get("CASH_OUT", 0)), d[d.ttype == "WALLET_TO_BANK"]
    gather = int(w2b.groupby("dst").src.nunique().max()) if len(w2b) else 0
    pb = d[d.ttype.isin(["PAYBILL", "TILL"])]; pbf = int(pb.groupby("dst").src.nunique().max()) if len(pb) else 0
    g = nx.DiGraph(); g.add_edges_from(zip(d.src, d.dst))
    cyc = any(len(c) > 1 for c in nx.strongly_connected_components(g))
    if pbf >= 3: return "paybill_layering"
    if gather >= 3: return "scatter_gather"
    if cash >= 4 and cash >= 0.5 * max(fan, 1): return "cashout_smurfing"
    if fan >= 5: return "fan_out"
    if len(w2b) >= 2 and len(b2w) >= 2: return "bank_wallet_pingpong"
    if cyc: return "cycle"
    if tt.get("P2P", 0) >= 2: return "rapid_passthrough"
    return "unclassified"


LABEL = dict(fan_out="fan-out from one bank account to many wallets", cashout_smurfing="fan-out followed by agent cash-outs",
             paybill_layering="layering through a paybill or till", scatter_gather="scatter across wallets then gather into one account",
             bank_wallet_pingpong="repeated bank-wallet-bank movement", cycle="funds returning to their origin",
             rapid_passthrough="rapid pass-through along a chain of wallets", unclassified="no catalogue pattern matched")


def evidence_pack(case_id, df, nodes, edges, alerts, score, day0_of=86400):
    d = df.loc[sorted(set(edges))]; acc = nodes.account_id.to_numpy(); kind = nodes.kind.to_numpy(); cr = nodes.created.to_numpy()
    when, pat = d.t.max() / day0_of, match_typology(d, nodes)
    ids = [int(v) for v in dict.fromkeys(np.concatenate([d.src, d.dst]))]
    sent, got = d.groupby("src").amount.sum(), d.groupby("dst").amount.sum()
    accounts = [dict(id=acc[v], type=kind[v], institution=nodes.institution.iat[v], age_days=int(max(when - cr[v], 0)),
                     sent_kes=round(float(sent.get(v, 0)), 2), received_kes=round(float(got.get(v, 0)), 2)) for v in ids]
    cust = [a for a in accounts if a["type"] in ("wallet", "bank_acct")]
    wal = [a for a in accounts if a["type"] == "wallet"]; A = set(alerts)
    by = {k: dict(count=int(len(x)), total_kes=round(float(x.amount.sum()), 2)) for k, x in d.groupby("ttype")}
    return dict(case_id=case_id, risk_score=round(float(score), 3), matched_pattern=pat, pattern_description=LABEL[pat], accounts=accounts,
                transactions=[dict(tx_id=r.tx_id, time=r.timestamp.strftime("%Y-%m-%d %H:%M"), **{"from": acc[r.src], "to": acc[r.dst]},
                                   amount_kes=float(r.amount), type=r.ttype, basis="alert" if i in A else "explanation") for i, r in d.iterrows()],
                summary=dict(n_transactions=len(d), n_alerts=len(A), n_customer_accounts=len(cust), n_wallets=len(wal),
                             n_new_wallets_under_30_days=sum(a["age_days"] < 30 for a in wal),
                             largest_transaction_kes=float(d.amount.max()), by_type=by, first=d.timestamp.min().strftime("%Y-%m-%d %H:%M"),
                             last=d.timestamp.max().strftime("%Y-%m-%d %H:%M"), time_span_hours=round(float(d.t.max() - d.t.min()) / 3600, 1),
                             institutions=sorted(set(d.src_inst) | set(d.dst_inst))))
