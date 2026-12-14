"""Look for simulator 'tells': simple facts that only launderers show, which would make any detector look better than it is.

  python -m kenyaamlsim.audit small_hi
"""
import sys
import numpy as np, pandas as pd


def describe(df, nodes):
    """Context-free description of each transaction: who pays whom, how, and how the amount is written."""
    k = nodes.kind.astype(str) + np.where(nodes.persona == "business", "(business)", np.where(nodes.kind.isin(["wallet", "bank_acct"]), "(person)", ""))
    k = k.to_numpy(); own = nodes.owner.to_numpy()
    rel = np.where(own[df.src] == own[df.dst], "own", "other")
    amt = np.where(df.amount % 1 != 0, "cents", "whole")
    return pd.DataFrame(dict(flow=k[df.src] + " -> " + k[df.dst], ttype=df.ttype.to_numpy(), owner=rel, amount_style=amt, y=df.is_laundering.to_numpy()))


def tells(df, nodes, min_count=20, max_share=0.25):
    d, out = describe(df, nodes), []
    for cols in (["flow", "ttype", "owner"], ["amount_style"], ["flow", "ttype", "owner", "amount_style"]):
        g = d.groupby(cols).y.agg(["size", "sum", "mean"]).reset_index(); g = g[(g["sum"] >= min_count) & (g["mean"] > max_share)]
        out += [dict(what=" | ".join(str(r[c]) for c in cols), transactions=int(r["size"]), laundering=int(r["sum"]), share=round(float(r["mean"]), 3)) for _, r in g.iterrows()]
    return out


if __name__ == "__main__":
    p = f"data/simulated/{sys.argv[1] if len(sys.argv) > 1 else 'small_hi'}/"; df, nodes = pd.read_parquet(p + "transactions.parquet"), pd.read_parquet(p + "nodes.parquet")
    t = tells(df, nodes); print(pd.DataFrame(t).to_string(index=False) if t else "No tells found.")
