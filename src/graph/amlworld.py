"""Convert IBM AMLworld (Altman et al., 2023) into this project's schema, so every step runs on it unchanged.

  1. Download HI-Small_Trans.csv from Kaggle ("IBM Transactions for Anti Money Laundering (AML)") into data/raw/
  2. python -m src.graph.amlworld data/raw/HI-Small_Trans.csv amlworld_hi_small
  3. python run.py baselines --data amlworld_hi_small      (then gnn, ...)

Limits: AMLworld has no KYC, opening dates or account roles, so those are constant, and any account touching a laundering
transaction counts as illicit. Pattern and group labels live in a separate Patterns file that is not read here, so ignore
the network-level metrics for this dataset. Amounts stay in the paid currency.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HEADER = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering"]
# The 7 payment formats reuse existing one-hot slots. The slot is only an identifier; its Kenyan name has no meaning here.
FORMAT_SLOT = {"ACH": "BANK_TRANSFER", "Wire": "PAYBILL_TO_BANK", "Cheque": "PAYBILL", "Credit Card": "TILL", "Cash": "CASH_DEPOSIT", "Bitcoin": "P2P", "Reinvestment": "LOAN"}


def convert(path, days=None):
    raw = pd.read_csv(path, dtype={"From Bank": str, "To Bank": str, "Account": str, "Account.1": str})
    if list(raw.columns) != HEADER: raise ValueError(f"Unexpected header {list(raw.columns)}; expected {HEADER}")
    bad = set(raw["Payment Format"]) - set(FORMAT_SLOT)
    if bad: raise ValueError(f"Unknown payment formats: {bad}")
    ts = pd.to_datetime(raw["Timestamp"], format="%Y/%m/%d %H:%M"); t = ((ts - ts.min().normalize()).dt.total_seconds()).astype(np.int64)
    s, r = "BANK_" + raw["From Bank"] + ":AC" + raw["Account"], "BANK_" + raw["To Bank"] + ":AC" + raw["Account.1"]
    ids = pd.Index(pd.unique(pd.concat([s, r])))
    df = pd.DataFrame(dict(t=t, src=ids.get_indexer(s), dst=ids.get_indexer(r), amount=raw["Amount Paid"].astype(float), ttype=raw["Payment Format"].map(FORMAT_SLOT),
                           is_laundering=raw["Is Laundering"].astype(int), src_inst="BANK_" + raw["From Bank"], dst_inst="BANK_" + raw["To Bank"], timestamp=ts))
    if days: df = df[df.t < days * 86400]
    df = df.sort_values("t", kind="stable").reset_index(drop=True); df.insert(0, "tx_id", [f"TX{i:08d}" for i in range(len(df))])
    df["pattern"] = np.where(df.is_laundering == 1, "unknown", ""); df["group"] = np.where(df.is_laundering == 1, df.tx_id, "")
    bad = np.zeros(len(ids), bool); L = df[df.is_laundering == 1]; bad[L.src] = bad[L.dst] = True
    nodes = pd.DataFrame(dict(nid=np.arange(len(ids)), account_id=ids, kind="bank_acct", institution=[i.split(":")[0] for i in ids], inst_type="bank", owner="", county="", created=-365,
                              age_band="", kyc_tier=2, persona="", category="", role=np.where(bad, "mule", "normal")))
    return df, nodes


if __name__ == "__main__":
    df, nodes = convert(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else None); out = Path("data/simulated") / sys.argv[2]; out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "transactions.parquet"); nodes.to_parquet(out / "nodes.parquet"); print(f"{len(df):,} transactions, {len(nodes):,} accounts, laundering rate {df.is_laundering.mean():.4%}")
