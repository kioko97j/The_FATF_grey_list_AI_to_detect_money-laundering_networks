"""KenyaAMLSim: linked bank + mobile money transactions with labelled laundering.

Usage:  python -m kenyaamlsim.sim configs/small_hi.yaml
Writes data/simulated/<name>/{transactions,nodes}.parquet and calibration.json
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
from .entities import Population
from .behaviour import generate, DAY, SWEEP
from .laundering import Launderer
from .calibrate import calibration_report

TTYPES = ["P2P", "TILL", "PAYBILL", "CASH_IN", "CASH_OUT", "BANK_TO_WALLET", "WALLET_TO_BANK", "BANK_TRANSFER",
          "LOAN", "LOAN_REPAY", "PAYBILL_TO_BANK", "CASH_DEPOSIT"]


def settle(ev, pop, cfg, r):
    """Replay events in time order against balances. A customer who is short tops up at an agent first or does
    not transact, and wallet limits apply. Laundering flows are funded by proceeds, so they are never dropped."""
    t, s, d, a, tt, lab, pat, grp = ev
    nodes = pop.nodes; kind = nodes.kind.to_numpy(); n = len(nodes)
    inf = np.isin(kind, ["agent", "branch"]) | (nodes.category.to_numpy() == "lender")
    biz = nodes.persona.to_numpy() == "business"
    bal = np.where(biz, r.lognormal(13, 1, n), r.lognormal(8, 1, n)); bal[kind == "paybill"] = 0; bal[inf] = 1e15
    near = dict(zip(pop.c_wallet, pop.near_agents[:, 0]))
    is_w = kind == "wallet"; lim, dlim = cfg["wallet_tx_limit"], cfg["wallet_daily_limit"]
    spent, out, o = {}, [], np.argsort(t, kind="stable")
    u = r.random(len(t))
    for i in o:
        si, di, amt, ti, l = s[i], d[i], a[i], t[i], lab[i]
        if amt == SWEEP:
            amt = round(bal[si] * 0.95, 2)
            if amt < 500: continue
        if not l:
            if is_w[si] or is_w[di]: amt = min(amt, lim)
            if is_w[si]:
                key = (si, int(ti // DAY)); used = spent.get(key, 0.0)
                if used + amt > dlim: continue
                if bal[si] < amt:
                    if tt[i] == "CASH_OUT" or u[i] > 0.6: continue      # cannot pay: gives up
                    top = float(np.ceil(amt * 1.1 / 50) * 50)
                    if top > lim: continue
                    out.append((ti - 60 - 1500 * u[i], near[si], si, top, "CASH_IN", 0, "", ""))
                    bal[si] += top
                spent[key] = used + amt
            elif not biz[si] and bal[si] < amt and tt[i] != "CASH_DEPOSIT":
                if u[i] > 0.5: continue
                amt = float(np.floor(max(bal[si] * 0.6, 0)))
                if amt < 100: continue
        bal[si] -= amt; bal[di] += amt
        out.append((ti, si, di, round(amt, 2), tt[i], l, pat[i], grp[i]))
    return out


def simulate(cfg):
    r = np.random.default_rng(cfg["seed"])
    pop = Population(cfg, r)
    parts = generate(pop, cfg, r).concat()
    opened = pop.nodes.created.to_numpy() * DAY                     # nobody transacts with an account that is not open yet
    keep = (parts[0] >= 0) & (parts[0] < cfg["days"] * DAY) & (parts[0] >= opened[parts[1]]) & (parts[0] >= opened[parts[2]])
    parts = [p[keep] for p in parts]; n = len(parts[0])
    la = Launderer(pop, cfg, r)
    L = la.generate(int(n * 1.02 * cfg["illicit_ratio"] / (1 - cfg["illicit_ratio"])))
    pop.nodes["role"] = [x["role"] for x in pop.rows]
    cols = [np.concatenate([parts[k], np.array([x[k] for x in L], parts[k].dtype)]) for k in range(5)]
    cols += [np.concatenate([np.zeros(n, int), np.ones(len(L), int)]),
             np.concatenate([np.full(n, "", object), np.array([x[5] for x in L], object)]),
             np.concatenate([np.full(n, "", object), np.array([x[6] for x in L], object)])]
    df = pd.DataFrame(settle(cols, pop, cfg, r), columns=["t", "src", "dst", "amount", "ttype", "is_laundering", "pattern", "group"])
    df["t"] = df.t.clip(lower=0).astype(np.int64)
    df = df.sort_values("t", kind="stable").reset_index(drop=True)
    inst = pop.nodes.institution.to_numpy()
    df["src_inst"], df["dst_inst"] = inst[df.src], inst[df.dst]
    df.insert(0, "tx_id", [f"TX{i:08d}" for i in range(len(df))])
    df["timestamp"] = pd.Timestamp(cfg["start_date"]) + pd.to_timedelta(df.t, unit="s")
    return df, pop.nodes


def main(path):
    cfg = yaml.safe_load(open(path)); df, nodes = simulate(cfg)
    out = Path("data/simulated") / cfg["name"]; out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "transactions.parquet"); nodes.to_parquet(out / "nodes.parquet")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    rep = calibration_report(df, nodes, cfg); (out / "calibration.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/small_hi.yaml")
