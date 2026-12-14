"""Step 6: compare simulated aggregates with published Kenyan figures.

Only figures that could be traced to a source are targets. Anything else is reported without a target rather
than compared with a guess.
"""
TARGETS = {
    "cico_value_per_active_customer_month_kes": dict(
        value=7.514e12 / 11 / 44.4e6,
        source="CBK agent cash-in/cash-out, Sh7.514tn Jan-Nov 2025 (Business Daily, 14 Jan 2026), divided by 44.4m active "
               "customers Dec 2025 (The Standard, cited in the concept note)"),
    "customers_per_agent": dict(value=51.4e6 / 501399, source="KNBS 2025: 51.4m subscribers, 501,399 agents"),
}


def calibration_report(df, nodes, cfg):
    months = cfg["days"] / 30
    cash = df[df.ttype.isin(["CASH_IN", "CASH_OUT"]) & (df.is_laundering == 0)]
    n_w = int((nodes.kind == "wallet").sum())
    sim = {"cico_value_per_active_customer_month_kes": cash.amount.sum() / n_w / months,
           "customers_per_agent": n_w / int((nodes.kind == "agent").sum())}
    rep = {"targets": {k: dict(simulated=round(sim[k], 1), published=round(v["value"], 1),
                               ratio=round(sim[k] / v["value"], 3), source=v["source"]) for k, v in TARGETS.items()}}
    rep["untargeted"] = {
        "transactions": len(df), "accounts": len(nodes), "laundering_rate": round(float(df.is_laundering.mean()), 5),
        "laundering_groups": int(df.loc[df.is_laundering == 1, "group"].nunique()),
        "mean_cico_amount": round(float(cash.amount.mean()), 1),
        "cico_tx_per_customer_month": round(len(cash) / n_w / months, 2),
        "median_amount_by_type": {k: float(v) for k, v in df.groupby("ttype").amount.median().round(0).items()},
        "count_by_type": {k: int(v) for k, v in df.ttype.value_counts().items()},
        "laundering_by_pattern": {k: int(v) for k, v in df[df.is_laundering == 1].pattern.value_counts().items()},
        "median_amount_laundering_vs_normal": [float(df[df.is_laundering == 1].amount.median()), float(df[df.is_laundering == 0].amount.median())]}
    rep["warning"] = ("customers_per_agent is deliberately low in small runs because agent_floor keeps several agents per county. "
                      "CBK monthly CICO transaction COUNTS could not be retrieved, so mean cash amount is uncalibrated.")
    return rep
