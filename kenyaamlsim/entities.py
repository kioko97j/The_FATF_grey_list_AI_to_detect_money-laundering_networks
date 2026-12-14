"""Step 1 of the simulator: the population of accounts (graph nodes).

Every distribution marked ASSUMPTION is a placeholder to be replaced with values from
FinAccess, CBK or compliance-officer interviews. See docs/typology_catalogue.md.
"""
import numpy as np
import pandas as pd

COUNTIES = ["Nairobi", "Mombasa", "Kisumu", "Nakuru", "Kiambu", "Machakos", "Uasin Gishu", "Kakamega"]
COUNTY_P = [0.28, 0.10, 0.10, 0.13, 0.15, 0.09, 0.08, 0.07]              # ASSUMPTION
PERSONAS = {  # share, median monthly income KES, P(bank account)           # ASSUMPTION
    "salaried": (0.25, 45000, 0.95),
    "trader": (0.25, 35000, 0.60),
    "casual": (0.22, 18000, 0.25),
    "student": (0.13, 9000, 0.35),
    "farmer": (0.15, 16000, 0.35),
}
AGE_BANDS = ["18-25", "26-35", "36-50", "51+"]
BIZ_CATS = ["utility", "school", "lender", "wholesaler", "shop", "sacco", "employer"]
BIZ_P = [0.02, 0.08, 0.03, 0.12, 0.50, 0.05, 0.20]


class Population:
    """Holds the node table plus lookup arrays used by the behaviour modules."""

    def __init__(self, cfg, rng):
        self.cfg, self.rng, self.rows = cfg, rng, []
        self._build()
        self.nodes = pd.DataFrame(self.rows)
        self.nodes.insert(0, "nid", np.arange(len(self.nodes)))

    def add(self, kind, inst, owner, county, created, age_band="", kyc=2, persona="", category=""):
        nid = len(self.rows)
        prefix = {"wallet": "W", "bank_acct": "AC", "agent": "AG", "paybill": "PB", "branch": "BR"}[kind]
        self.rows.append(dict(account_id=f"{inst}:{prefix}{100000 + nid}", kind=kind, institution=inst,
                              inst_type="bank" if inst.startswith("BANK") else "mno", owner=owner,
                              county=county, created=int(created), age_band=age_band, kyc_tier=int(kyc),
                              persona=persona, category=category, role="normal"))
        return nid

    def _created(self, n, new_share):
        """Opening day relative to simulation start. A share opens during or just before it."""
        r, D = self.rng, self.cfg["days"]
        old = -r.integers(60, 3000, n)
        new = r.integers(-45, int(D * 0.8), n)
        return np.where(r.random(n) < new_share, new, old)

    def _build(self):
        r, c = self.rng, self.cfg
        banks, bp = list(c["banks"]), np.array(list(c["banks"].values()))
        mnos, mp = list(c["mnos"]), np.array(list(c["mnos"].values()))
        n, nb = c["customers"], c["businesses"]

        self.branches = {b: [self.add("branch", b, f"{b}_branch", r.choice(COUNTIES, p=COUNTY_P), -3000)
                             for _ in range(4)] for b in banks}
        n_ag = max(int(n / c["customers_per_agent"]), c["agent_floor"])
        cty = np.concatenate([np.arange(8), r.choice(8, n_ag - 8, p=COUNTY_P)])
        self.agents = np.array([self.add("agent", r.choice(mnos, p=mp), f"agent{i}", COUNTIES[k],
                                         -r.integers(30, 2500)) for i, k in enumerate(cty)])
        self.agent_county = cty

        # --- businesses: one bank account and one paybill/till each
        self.biz = []
        cats = list(r.choice(BIZ_CATS, nb, p=BIZ_P))
        cats[:7] = BIZ_CATS                                   # guarantee one of each
        cr = self._created(nb, 0.12)
        for i, cat in enumerate(cats):
            k = r.choice(8, p=COUNTY_P)
            ba = self.add("bank_acct", r.choice(banks, p=bp), f"biz{i}", COUNTIES[k], cr[i], kyc=3,
                          persona="business", category=cat)
            pb = self.add("paybill", r.choice(mnos, p=mp), f"biz{i}", COUNTIES[k], cr[i], kyc=3,
                          persona="business", category=cat)
            self.biz.append(dict(bank=ba, paybill=pb, cat=cat, county=k, size=r.lognormal(0, 0.8), created=cr[i]))

        # --- customers: one wallet each, some with a bank account
        names = list(PERSONAS)
        per = r.choice(len(names), n, p=[PERSONAS[p][0] for p in names])
        self.c_persona = np.array(names)[per]
        self.c_county = r.choice(8, n, p=COUNTY_P)
        self.c_income = np.array([PERSONAS[names[p]][1] for p in per]) * r.lognormal(0, 0.5, n)
        self.c_created = self._created(n, 0.12)
        self.c_wallet, self.c_bank = np.zeros(n, int), np.full(n, -1)
        has_bank = r.random(n) < np.array([PERSONAS[names[p]][2] for p in per])
        for i in range(n):
            ab = "18-25" if self.c_persona[i] == "student" else r.choice(AGE_BANDS, p=[0.22, 0.36, 0.28, 0.14])
            kw = dict(owner=f"cust{i}", county=COUNTIES[self.c_county[i]], age_band=ab, persona=self.c_persona[i])
            self.c_wallet[i] = self.add("wallet", r.choice(mnos, p=mp), created=self.c_created[i],
                                        kyc=r.choice([1, 2, 3], p=[0.25, 0.55, 0.20]), **kw)
            if has_bank[i]:
                self.c_bank[i] = self.add("bank_acct", r.choice(banks, p=bp),
                                          created=max(self.c_created[i] - r.integers(0, 400), -3000)
                                          if self.c_created[i] < 0 else self.c_created[i], kyc=3, **kw)
