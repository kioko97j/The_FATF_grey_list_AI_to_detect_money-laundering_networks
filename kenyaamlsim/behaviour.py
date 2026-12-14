"""Step 2-3: legitimate activity.

Besides everyday payments this deliberately includes HARD NEGATIVES, i.e. lawful behaviour that looks
like laundering: bulk wage payments (fan-out), chama savings groups (fan-in then payout), harambee
fundraising (fan-in), and traders who pay a supplier minutes after being paid (rapid pass-through).
Without them any detector would look unrealistically good.
"""
import numpy as np

DAY = 86400
SWEEP = -1.0   # amount placeholder: "send most of the current balance"


class Events:
    def __init__(self):
        self.parts = []

    def add(self, t, src, dst, amt, ttype):
        t = np.atleast_1d(np.asarray(t, float))
        n = len(t)
        b = lambda a, d: np.broadcast_to(np.asarray(a, d), (n,)).copy()
        self.parts.append((t, b(src, np.int64), b(dst, np.int64), b(amt, float), np.array([ttype] * n, object)))

    def concat(self):
        return [np.concatenate([p[i] for p in self.parts]) for i in range(5)]


def day_time(r, n, peak=14, sd=4.0):
    """Second of day, concentrated in waking hours."""
    return np.clip(r.normal(peak, sd, n), 0.1, 23.9) * 3600


def poisson_events(r, rate, created, days):
    """(customer index, time) for a per-customer daily rate; nothing before the account exists."""
    k = r.poisson(rate * days)
    who = np.repeat(np.arange(len(k)), k)
    t = np.floor(r.random(len(who)) * days) * DAY + day_time(r, len(who))
    ok = t > (np.maximum(created[who], 0) + 0.2) * DAY
    return who[ok], t[ok]


def round_kes(r, a):
    """People mostly send round figures."""
    step = np.where(a < 1000, 10, np.where(a < 10000, 50, 500))
    return np.maximum(np.where(r.random(len(a)) < 0.75, np.round(a / step) * step, np.round(a)), 10)


def month_days(day_of_month, days):
    return np.arange(day_of_month, days, 30)


def generate(pop, cfg, r):
    D, ev, n = cfg["days"], Events(), cfg["customers"]
    w, bank, cr, per, inc = pop.c_wallet, pop.c_bank, pop.c_created, pop.c_persona, pop.c_income
    act = r.lognormal(-0.25, 0.7, n)                           # person-level activity
    rel = (inc / 25000) ** 0.5
    has_b = bank >= 0
    by = lambda *cats: [b for b in pop.biz if b["cat"] in cats]

    def pick(bs, size):
        p = np.array([b["size"] for b in bs]); return r.choice(len(bs), size, p=p / p.sum())

    # contacts (social network), mostly inside the county
    by_c = [np.where(pop.c_county == k)[0] for k in range(8)]
    contacts = np.array([np.where(r.random(9) < 0.7, r.choice(by_c[pop.c_county[i]], 9), r.integers(0, n, 9))
                         for i in range(n)])
    ag_c = [pop.agents[pop.agent_county == k] for k in range(8)]
    near = np.array([r.choice(ag_c[pop.c_county[i]], 3) for i in range(n)])
    pop.near_agents = near

    # person to person
    i, t = poisson_events(r, 0.25 * act, cr, D)
    j = contacts[i, r.integers(0, 9, len(i))]
    ok = (j != i) & (t > cr[j] * DAY)
    ev.add(t[ok], w[i[ok]], w[j[ok]], round_kes(r, r.lognormal(6.7, 1.1, ok.sum()) * rel[i[ok]]), "P2P")

    # till payments at shops
    shops = by("shop", "wholesaler")
    i, t = poisson_events(r, 0.40 * act, cr, D)
    fav = pick(shops, (n, 4))[i, r.integers(0, 4, len(i))]
    ev.add(t, w[i], np.array([b["paybill"] for b in shops])[fav],
           round_kes(r, r.lognormal(5.6, 1.0, len(i)) * rel[i]), "TILL")

    # bills: utilities, fees, SACCO contributions
    bills = by("utility", "school", "sacco")
    i, t = poisson_events(r, 0.07 * np.minimum(act, 2), cr, D)
    fav = pick(bills, (n, 3))[i, r.integers(0, 3, len(i))]
    ev.add(t, w[i], np.array([b["paybill"] for b in bills])[fav],
           round_kes(r, r.lognormal(7.2, 1.0, len(i)) * rel[i]), "PAYBILL")

    # agent cash-in / cash-out
    for rate, tt in ((0.05, "CASH_IN"), (0.095, "CASH_OUT")):
        i, t = poisson_events(r, rate * np.minimum(act, 3), cr, D)
        a = near[i, r.integers(0, 3, len(i))]
        away = r.random(len(i)) < 0.15
        a[away] = r.choice(pop.agents, away.sum())
        amt = round_kes(r, r.lognormal(7.15, 1.0, len(i)) * rel[i] * cfg["cash_scale"])
        ev.add(t, a if tt == "CASH_IN" else w[i], w[i] if tt == "CASH_IN" else a, amt, tt)

    # bank <-> wallet, own or someone else's account
    i, t = poisson_events(r, np.where(has_b, 0.12, 0) * np.minimum(act, 3), cr, D)
    own = r.random(len(i)) < 0.7
    j = np.where(own, i, contacts[i, r.integers(0, 9, len(i))])
    ok = t > cr[j] * DAY
    ev.add(t[ok], bank[i[ok]], w[j[ok]], round_kes(r, r.lognormal(8.3, 1.0, ok.sum()) * rel[i[ok]]), "BANK_TO_WALLET")
    i, t = poisson_events(r, np.where(has_b, 0.04, 0) * np.minimum(act, 3), cr, D)
    ev.add(t, w[i], bank[i], round_kes(r, r.lognormal(8.2, 1.0, len(i)) * rel[i]), "WALLET_TO_BANK")

    # salaries: monthly bulk fan-out from employers to bank or wallet
    emp = by("employer", "school", "wholesaler")
    sal = np.where(per == "salaried")[0]
    boss = pick(emp, len(sal))
    for pay in month_days(27, D):
        for b in np.unique(boss):
            s = sal[(boss == b) & (cr[sal] < pay)]
            t0 = pay * DAY + day_time(r, 1, 11, 2)[0]
            to_bank = has_b[s] & (r.random(len(s)) < 0.8)
            t = t0 + np.sort(r.random(len(s))) * 900
            src = emp[b]["bank"]
            if to_bank.any(): ev.add(t[to_bank], src, bank[s[to_bank]], np.round(inc[s[to_bank]]), "BANK_TRANSFER")
            if (~to_bank).any(): ev.add(t[~to_bank], src, w[s[~to_bank]], np.round(inc[s[~to_bank]]), "BANK_TO_WALLET")

    # casual wages: weekly fan-out of mid-size amounts to changing, often new, wallets (HARD NEGATIVE)
    cas = np.where(per == "casual")[0]
    for b in by("employer", "wholesaler", "shop"):
        if r.random() > 0.35: continue
        crew = r.choice(cas, min(int(r.integers(6, 30)), len(cas)), replace=False)
        for d in range(int(r.integers(0, 7)), D, 7):
            s = crew[(r.random(len(crew)) < 0.8) & (cr[crew] < d)]
            if len(s): ev.add(d * DAY + day_time(r, 1, 16, 1.5)[0] + r.random(len(s)) * 2400, b["bank"], w[s],
                              round_kes(r, inc[s] / 4 * r.lognormal(0, 0.25, len(s))), "BANK_TO_WALLET")

    # digital loans
    len_b = by("lender")
    i, t = poisson_events(r, 0.02 * np.minimum(act, 2), cr, D)
    L = pick(len_b, len(i)); amt = round_kes(r, r.lognormal(7.8, 0.8, len(i)) * rel[i])
    ev.add(t, np.array([b["paybill"] for b in len_b])[L], w[i], amt, "LOAN")
    ev.add(t + r.uniform(5, 30, len(i)) * DAY, w[i], np.array([b["paybill"] for b in len_b])[L], np.round(amt * 1.08), "LOAN_REPAY")

    # traders: paid by a customer, pay the supplier within minutes to hours (HARD NEGATIVE)
    tr = np.where(per == "trader", 0.07 * np.minimum(act, 3), 0)
    i, t = poisson_events(r, tr, cr, D)
    j = contacts[i, r.integers(0, 9, len(i))]; ok = (j != i) & (t > cr[j] * DAY); i, j, t = i[ok], j[ok], t[ok]
    amt = round_kes(r, r.lognormal(8.6, 0.9, len(i)))
    ev.add(t, w[j], w[i], amt, "P2P")
    who = by("wholesaler"); f = pick(who, n)[i]
    t2, fwd = t + r.lognormal(7.6, 1.2, len(i)), np.round(amt * r.uniform(0.8, 0.99, len(i)))
    to_bank = r.random(len(i)) < 0.3
    ev.add(t2[~to_bank], w[i[~to_bank]], np.array([b["paybill"] for b in who])[f[~to_bank]], fwd[~to_bank], "TILL")
    ev.add(t2[to_bank], w[i[to_bank]], np.array([b["bank"] for b in who])[f[to_bank]], fwd[to_bank], "WALLET_TO_BANK")

    # chamas: monthly fan-in to a treasurer, same-day payout (HARD NEGATIVE)
    for _ in range(max(n // 70, 2)):
        m = r.choice(by_c[r.choice(8, p=np.bincount(pop.c_county, minlength=8) / n)], int(r.integers(8, 22)))
        m = np.unique(m[cr[m] < 0])
        if len(m) < 5: continue
        contrib, first = round_kes(r, r.lognormal(7.8, 0.5, 1))[0], int(r.integers(0, 28))
        for k, d in enumerate(month_days(first, D)):
            t0 = d * DAY + day_time(r, 1, 12, 3)[0]
            s = m[1:]
            ev.add(t0 + r.random(len(s)) * 20000, w[s], w[m[0]], contrib, "P2P")
            ev.add(t0 + 20000 + r.random() * 9000, w[m[0]], w[s[k % len(s)]], np.floor(contrib * len(s) * 0.97), "P2P")

    # harambee fundraising: burst fan-in, then moved to a bank or paybill (HARD NEGATIVE)
    for _ in range(max(n * D // 12000, 1)):
        h = int(r.integers(0, n)); d = r.uniform(1, D - 3)
        if cr[h] > d: continue
        g = r.choice(n, int(r.integers(12, 45)), replace=False); g = g[(cr[g] < d) & (g != h)]
        amt = round_kes(r, r.lognormal(7.0, 0.8, len(g)))
        ev.add(d * DAY + r.random(len(g)) * 1.5 * DAY, w[g], w[h], amt, "P2P")
        if has_b[h]: ev.add((d + 1.6) * DAY, w[h], bank[h], np.floor(amt.sum() * 0.9), "WALLET_TO_BANK")
        else: ev.add((d + 1.6) * DAY, w[h], bills[pick(bills, 1)[0]]["paybill"], np.floor(amt.sum() * 0.9), "PAYBILL")

    # people also deposit cash at branches (harvest, trade, gifts)
    rate = np.where(has_b, 0.02, 0) * np.where(np.isin(per, ["trader", "farmer"]), 2.5, 1.0)
    i, t = poisson_events(r, rate, cr, D)
    br = np.array([r.choice(pop.branches[pop.rows[bank[x]]["institution"]]) for x in i], int)
    ev.add(t, br, bank[i], round_kes(r, r.lognormal(10.0, 1.1, len(i)) * rel[i]), "CASH_DEPOSIT")

    # informal employers and event committees paying many people from a PERSONAL bank account (HARD NEGATIVE)
    pays = np.where(has_b & np.isin(per, ["trader", "salaried", "farmer"]) & (cr < 0))[0]
    for h in r.choice(pays, max(n // 60, 2), replace=False):
        crew = r.choice(n, int(r.integers(5, 26)), replace=False); crew = crew[crew != h]
        for d in np.arange(r.integers(0, 14), D, r.choice([7, 14, 30])):
            s = crew[(r.random(len(crew)) < 0.85) & (cr[crew] < d)]
            if not len(s): continue
            t0 = d * DAY + day_time(r, 1, 15, 3)[0]
            if r.random() < 0.5: ev.add(t0 - r.uniform(1, 30) * 3600, r.choice(pop.branches[pop.rows[bank[h]]["institution"]]), bank[h],
                                        round_kes(r, np.array([len(s) * 6000.0 * r.lognormal(0, 0.5)])), "CASH_DEPOSIT")
            ev.add(t0 + np.cumsum(r.exponential(r.lognormal(4.5, 0.8), len(s))), bank[h], w[s], round_kes(r, r.lognormal(8.6, 0.8, len(s))), "BANK_TO_WALLET")
            z = r.random(len(s)) < 0.35                                   # some withdraw it the same day
            ev.add(t0 + 3600 + r.exponential(9000, z.sum()), w[s[z]], near[s[z], 0], round_kes(r, r.lognormal(8.2, 0.7, z.sum())), "CASH_OUT")

    # landlords and informal sellers: many people pay into one personal or business bank account (HARD NEGATIVE)
    for h in r.choice(pays, max(n // 80, 2), replace=False):
        ten = r.choice(n, int(r.integers(6, 22)), replace=False); ten = ten[ten != h]; rent = round_kes(r, r.lognormal(8.8, 0.5, 1))[0]
        for d in month_days(int(r.integers(1, 8)), D):
            s = ten[cr[ten] < d]
            if len(s): ev.add(d * DAY + day_time(r, len(s), 13, 4) + r.integers(0, 3, len(s)) * DAY, w[s], bank[h], rent, "WALLET_TO_BANK")
    sellers = by("shop", "wholesaler")
    i, t = poisson_events(r, 0.02 * np.minimum(act, 3), cr, D); f = pick(sellers, n)[i]
    ev.add(t, w[i], np.array([b["bank"] for b in sellers])[f], round_kes(r, r.lognormal(8.4, 0.9, len(i)) * rel[i]), "WALLET_TO_BANK")

    # friends borrow and repay; money also goes round small circles of relatives (HARD NEGATIVE for cycles)
    i, t = poisson_events(r, np.full(n, 0.012), cr, D); amt = round_kes(r, r.lognormal(7.8, 0.9, len(i))); m = r.integers(1, 4, len(i))
    cur, tt, a = i.copy(), t.copy(), amt.copy()
    for hop in range(3):
        go = m > hop; nxt = contacts[cur, r.integers(0, 9, len(cur))]; go &= (nxt != cur) & (nxt != i)
        ev.add(tt[go], w[cur[go]], w[nxt[go]], a[go], "P2P"); cur = np.where(go, nxt, cur); m = np.where(go, m, 0)
        tt = tt + r.lognormal(9.3, 1.5, len(tt)); a = round_kes(r, a * r.uniform(0.85, 1.0, len(a)))
    back = cur != i
    ev.add(tt[back], w[cur[back]], w[i[back]], a[back], "P2P")

    # large one-off payments by ordinary people (land, vehicles, school fees), often topped up and moved quickly
    i, t = poisson_events(r, np.where(has_b, 0.012, 0), cr, D); j = contacts[i, r.integers(0, 9, len(i))]; ok = (j != i) & (t > cr[j] * DAY); i, j, t = i[ok], j[ok], t[ok]
    amt = round_kes(r, np.minimum(r.lognormal(10.3, 0.9, len(i)), 250000)); ev.add(t, bank[i], w[j], amt, "BANK_TO_WALLET")
    t2, a2 = t + r.lognormal(8.2, 1.3, len(i)), round_kes(r, amt * r.uniform(0.6, 1.0, len(i))); z = r.random(len(i)); hb = has_b[j]
    q = (z < 0.4) & hb; ev.add(t2[q], w[j[q]], bank[j[q]], a2[q], "WALLET_TO_BANK")
    q = (z > 0.6); ev.add(t2[q], w[j[q]], near[j[q], 0], a2[q], "CASH_OUT")

    # businesses: paybill sweeps, branch cash, supplier payments
    bb = np.array([b["bank"] for b in pop.biz]); size = np.array([b["size"] for b in pop.biz])
    for x, b in enumerate(pop.biz):
        st = max(b["created"], 0)
        sw = np.arange(st + r.random(), D, r.choice([1, 2, 7], p=[0.5, 0.3, 0.2])) * DAY
        sw = sw + r.normal(0, 1.5 * 3600, len(sw))                          # not to the second every day
        if len(sw) and b["cat"] != "lender": ev.add(sw, b["paybill"], b["bank"], SWEEP, "PAYBILL_TO_BANK")
        k = r.poisson(0.12 * (D - st)); inst = pop.rows[b["bank"]]["institution"]
        if k: ev.add((st + np.floor(r.random(k) * (D - st))) * DAY + day_time(r, k, 12, 2), r.choice(pop.branches[inst], k),
                     b["bank"], round_kes(r, r.lognormal(10.6, 0.9, k) * b["size"]), "CASH_DEPOSIT")
        k = r.poisson(0.15 * (D - st)); s = r.choice(len(bb), 4, p=size / size.sum())
        if k:
            to = bb[s[r.integers(0, 4, k)]]
            keep = to != b["bank"]
            t = (st + np.floor(r.random(k) * (D - st))) * DAY + day_time(r, k, 12, 2)
            if keep.any(): ev.add(t[keep], b["bank"], to[keep], round_kes(r, r.lognormal(10.2, 1.0, k) * b["size"])[keep], "BANK_TRANSFER")
    return ev
