"""Step 4: laundering typologies.

Each pattern is a small function returning linked transactions. Every one is labelled with its pattern and
group, which is the ground truth for detection AND for scoring explanations.
Parameters are ASSUMPTIONS pending the typology catalogue (docs/typology_catalogue.md).
Mules are ordinary customers who keep living their normal financial lives, so an account is never "all bad".
"""
import numpy as np

DAY = 86400
PATTERNS = ["fan_out", "cashout_smurfing", "paybill_layering", "bank_wallet_pingpong",
            "scatter_gather", "rapid_passthrough", "cycle"]


class Launderer:
    def __init__(self, pop, cfg, r):
        self.pop, self.cfg, self.r = pop, cfg, r
        self.kind = [x["kind"] for x in pop.rows]
        self.cr = [x["created"] for x in pop.rows]
        self.orgs = [self._org() for _ in range(cfg["organisations"])]

    def _org(self):
        r, p, D = self.r, self.pop, self.cfg["days"]
        free = np.array([p.rows[w]["role"] == "normal" for w in p.c_wallet])
        new = np.where((p.c_created > -45) & (p.c_created < D * 0.6) & free)[0]
        old = np.where((p.c_created <= -45) & free)[0]
        k = int(r.integers(14, 45)); k_new = min(int(k * 0.5), len(new))
        mem = np.concatenate([r.choice(new, k_new, replace=False),
                              r.choice(old, min(k - k_new, len(old)), replace=False)]).astype(int)
        banked = np.where((p.c_bank >= 0) & (p.c_created < -45) & free)[0]
        banked = np.setdiff1d(banked, mem)
        src = r.choice(banked, min(3, len(banked)), replace=False)
        small = [b for b in p.biz if b["cat"] in ("shop", "wholesaler") and b["created"] <= 0 and p.rows[b["bank"]]["role"] == "normal"]
        shell = small[r.integers(0, len(small))]
        for m in mem:
            p.rows[p.c_wallet[m]]["role"] = "mule"
            if p.c_bank[m] >= 0: p.rows[p.c_bank[m]]["role"] = "mule"
        for s in src: p.rows[p.c_bank[s]]["role"] = "controller"
        p.rows[shell["bank"]]["role"] = p.rows[shell["paybill"]]["role"] = "controller"
        return dict(mules=mem, sources=[int(p.c_bank[s]) for s in src], shell=shell)

    # ---- helpers
    def hop(self, t, a, b, amt):
        ka, kb = self.kind[a], self.kind[b]
        tt = {("bank_acct", "wallet"): "BANK_TO_WALLET", ("wallet", "wallet"): "P2P", ("wallet", "bank_acct"): "WALLET_TO_BANK",
              ("wallet", "agent"): "CASH_OUT", ("wallet", "paybill"): "TILL", ("paybill", "bank_acct"): "PAYBILL_TO_BANK",
              ("bank_acct", "bank_acct"): "BANK_TRANSFER", ("branch", "bank_acct"): "CASH_DEPOSIT"}[(ka, kb)]
        if "wallet" in (ka, kb): amt = min(amt, self.cfg["wallet_tx_limit"])
        if tt != "PAYBILL_TO_BANK":                                       # people type amounts the same way whatever the purpose
            step = 10 if amt < 1000 else 50 if amt < 10000 else 500
            amt = max(np.floor(amt / step) * step if self.r.random() < 0.75 else np.floor(amt), 10)
        return (t, int(a), int(b), float(amt), tt)

    def split(self, total, n):
        a = self.r.dirichlet(np.full(n, 6.0)) * total
        step = np.where(a < 10000, 50, 500)
        return np.maximum(np.where(self.r.random(n) < 0.6, np.round(a / step) * step, np.round(a)), 100)

    def mules(self, org, day, n, bank=False):
        p = self.pop; m = org["mules"]
        m = m[(p.c_created[m] < day - 0.5) & ((p.c_bank[m] >= 0) if bank else True)]
        return self.r.choice(m, min(n, len(m)), replace=False)

    def gap(self, n=None): return self.pace * self.r.lognormal(0, 0.7, n)
    def cut(self, n=None): return 1 - self.r.uniform(0.02, 0.10, n)          # mule commission

    # ---- patterns
    def fan_out(self, o, t, tot, S):
        ms = self.mules(o, t / DAY, int(self.r.integers(10, 30)))
        out, tt = [], t
        for m, a in zip(ms, self.split(tot, max(len(ms), 1))):
            tt += self.gap() * 0.15; out.append(self.hop(tt, S, self.pop.c_wallet[m], a))
        return out

    def _cash(self, m, t, a):
        out, parts, r = [], self.split(a, int(self.r.integers(1, 4))), self.r
        ags = r.choice(np.concatenate([self.pop.near_agents[m], r.choice(self.pop.agents, 2)]), len(parts))
        for ag, x in zip(ags, parts):
            t += self.gap(); out.append(self.hop(t, self.pop.c_wallet[m], ag, x))
        return out

    def cashout_smurfing(self, o, t, tot, S):
        out = []
        ms = self.mules(o, t / DAY, int(self.r.integers(5, 16)))
        for m, a in zip(ms, self.split(tot, max(len(ms), 1))):
            t1 = t + self.gap() * 0.5
            out.append(self.hop(t1, S, self.pop.c_wallet[m], a)); out += self._cash(m, t1, a * self.cut())
        return out

    def paybill_layering(self, o, t, tot, S):
        out, last, got = [], t, 0
        ms = self.mules(o, t / DAY, int(self.r.integers(5, 16))); sh = o["shell"]
        for m, a in zip(ms, self.split(tot, max(len(ms), 1))):
            t1 = t + self.gap() * 0.5; t2 = t1 + self.gap(); b = a * self.cut()
            out += [self.hop(t1, S, self.pop.c_wallet[m], a), self.hop(t2, self.pop.c_wallet[m], sh["paybill"], b)]
            last, got = max(last, t2), got + b
        out.append(self.hop(last + self.gap(), sh["paybill"], sh["bank"], got)); return out

    def bank_wallet_pingpong(self, o, t, tot, S):
        ms, out, a = self.mules(o, t / DAY, int(self.r.integers(2, 5)), bank=True), [], min(tot, 240000)
        cur = S
        for m in ms:
            for nxt in (self.pop.c_wallet[m], self.pop.c_bank[m]):
                t += self.gap(); out.append(self.hop(t, cur, nxt, a)); a *= self.cut(); cur = nxt
        return out

    def scatter_gather(self, o, t, tot, S):
        out, dst = [], o["shell"]["bank"]
        ms = self.mules(o, t / DAY, int(self.r.integers(5, 18)))
        for m, a in zip(ms, self.split(tot, max(len(ms), 1))):
            t1 = t + self.gap() * 0.5
            out += [self.hop(t1, S, self.pop.c_wallet[m], a), self.hop(t1 + self.gap(), self.pop.c_wallet[m], dst, a * self.cut())]
        return out

    def rapid_passthrough(self, o, t, tot, S):
        ms, out, cur, a = self.mules(o, t / DAY, int(self.r.integers(3, 7))), [], S, min(tot / 4, 150000)
        for m in ms:
            out.append(self.hop(t, cur, self.pop.c_wallet[m], a)); cur, a, t = self.pop.c_wallet[m], a * self.cut(), t + self.gap() * 0.4
        if len(ms): out += self._cash(ms[-1], t, a)
        return out

    def cycle(self, o, t, tot, S):
        ms, out, cur, a = self.mules(o, t / DAY, int(self.r.integers(2, 6))), [], S, min(tot / 3, 200000)
        for m in ms:
            out.append(self.hop(t, cur, self.pop.c_wallet[m], a)); cur, a, t = self.pop.c_wallet[m], a * self.cut(), t + self.gap()
        if len(ms): out.append(self.hop(t, cur, S, a))
        return out

    # ---- driver
    def generate(self, target):
        """Add episodes until `target` laundering transactions exist."""
        r, D, rows, g = self.r, self.cfg["days"], [], 0
        while len(rows) < target:
            o = self.orgs[r.integers(0, len(self.orgs))]
            pat = PATTERNS[g % len(PATTERNS)]
            day = int(r.integers(1, D - 2)); t = day * DAY + np.clip(r.normal(14, 5), 0.2, 23.5) * 3600
            self.pace = r.lognormal(np.log(1800), 1.2)                       # median 30 min, seconds to a day
            tot, S = float(np.clip(r.lognormal(np.log(110000), 0.9), 15000, 4e6)), o["sources"][r.integers(0, len(o["sources"]))]
            ep = getattr(self, pat)(o, t, tot, S)
            if len(ep) < 3: g += 1; continue
            if r.random() < 0.6:                                             # placement: structured cash deposits
                inst = self.pop.rows[S]["institution"]; k = int(r.integers(1, 5))
                ep = [self.hop(t - r.uniform(1, 40) * 3600, r.choice(self.pop.branches[inst]), S, x)
                      for x in self.split(tot, k)] + ep
            gid = f"G{g:05d}"
            rows += [(*e, pat, gid) for e in ep if 0 <= e[0] < D * DAY]
            g += 1
        return rows
