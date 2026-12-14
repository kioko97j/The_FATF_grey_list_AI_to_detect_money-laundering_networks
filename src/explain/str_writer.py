"""Draft a suspicious transaction report (STR) from an evidence pack.

Two writers: a deterministic template (default; works offline, cannot invent facts) and an open LLM run LOCALLY through
Hugging Face Transformers, so customer data never leaves the machine. Every draft passes the same grounding check; an LLM
draft that keeps failing is discarded for the template. The software never files anything: a compliance officer decides.
"""
import json, re

SYSTEM = """You are an AML compliance assistant in Kenya. Draft a suspicious transaction report narrative using ONLY the facts in the \
EVIDENCE JSON. Do not invent names, amounts, dates or accounts. Do not calculate new numbers. Do not state that anyone is guilty.
Use these headings: 1) Summary of suspicion 2) Parties and accounts 3) Transaction pattern 4) Red flags observed 5) Recommended action.
Write in clear, formal English."""
HEADINGS = ["1) Summary of suspicion", "2) Parties and accounts", "3) Transaction pattern", "4) Red flags observed", "5) Recommended action"]
BANNER = "DRAFT FOR COMPLIANCE OFFICER REVIEW. NOT FILED.\n\n"
_ID = re.compile(r"\b(?:BANK|MNO)_[A-Z0-9]+:[A-Z]+\d+\b|\bTX\d{6,}\b|\bCASE-\d+\b")
_DT = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2})?\b")
_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def _walk(o):
    if isinstance(o, dict):
        for v in o.values(): yield from _walk(v)
    elif isinstance(o, list):
        for v in o: yield from _walk(v)
    else: yield o


def grounding_check(draft, ev):
    """Every account, transaction id, date and number in the draft must exist in the evidence. Returns (share grounded, problems).
    Limit: this catches INVENTED facts, not true facts attached to the wrong party, hence the human reviewer."""
    vals = list(_walk(ev)); text = " ".join(str(v) for v in vals)
    ids, dts = set(_ID.findall(text)), set(_DT.findall(text)); dts |= {d[:10] for d in dts}
    nums = {round(float(v), 2) for v in vals if isinstance(v, (int, float))} | {round(float(v)) for v in vals if isinstance(v, (int, float))}
    body = draft
    for h in HEADINGS: body = body.replace(h, " ")
    body = re.sub(r"(?m)^\W*[1-5][).]\s", " ", body)
    n, bad = 0, []
    for rx, ok in ((_ID, ids), (_DT, dts)):
        for tok in rx.findall(body): n += 1; bad += [tok] if tok.replace("T", " ") not in ok and tok not in ok else []
        body = rx.sub(" ", body)
    for tok in re.findall(r"\b(?:BANK|MNO)_[A-Z0-9]+\b", body):
        n += 1; bad += [tok] if tok not in text else []
    body = re.sub(r"\b(?:BANK|MNO)_[A-Z0-9]+\b", " ", body)
    for tok in _NUM.findall(body): n += 1; bad += [tok] if round(float(tok.replace(",", "")), 2) not in nums else []
    return (1 - len(bad) / n if n else 0.0), bad


def template_draft(ev):
    s, k = ev["summary"], lambda v: f"KES {v:,.2f}"
    top = sorted((a for a in ev["accounts"] if a["type"] not in ("agent", "branch")), key=lambda a: -(a["sent_kes"] + a["received_kes"]))[:12]
    tx = sorted(ev["transactions"], key=lambda t: -t["amount_kes"])[:8]; tx.sort(key=lambda t: t["time"])
    flags = [f"Pattern matched in the typology catalogue: {ev['pattern_description']}."] if ev["matched_pattern"] != "unclassified" else \
            ["No catalogue pattern matched; the alert rests on the model score and needs closer manual review."]
    if s["n_new_wallets_under_30_days"]: flags.append(f"{s['n_new_wallets_under_30_days']} of {s['n_wallets']} wallets were opened less than a month before the last transaction.")
    if len(s["institutions"]) > 1: flags.append("Funds crossed institutions: " + ", ".join(s["institutions"]) + ".")
    c = s["by_type"].get("CASH_OUT")
    if c: flags.append(f"{c['count']} agent cash-out(s) totalling {k(c['total_kes'])}.")
    flags.append(f"All activity fell within {s['time_span_hours']} hours.")
    L = [HEADINGS[0], f"{ev['case_id']} covers {s['n_transactions']} linked transactions between {s['first']} and {s['last']}, involving "
         f"{s['n_customer_accounts']} customer accounts. The largest single transaction was {k(s['largest_transaction_kes'])}. The detection model gave a highest "
         f"risk score of {ev['risk_score']}. The activity is consistent with {ev['pattern_description']}." if ev["matched_pattern"] != "unclassified" else
         f"{ev['case_id']} covers {s['n_transactions']} linked transactions between {s['first']} and {s['last']}, involving {s['n_customer_accounts']} "
         f"customer accounts. The detection model gave a highest risk score of {ev['risk_score']}.", "",
         HEADINGS[1]] + [f"- {a['id']} ({a['type'].replace('_', ' ')}, open {a['age_days']} days): sent {k(a['sent_kes'])}, received {k(a['received_kes'])}" for a in top]
    if len(ev["accounts"]) > len(top): L.append("- Further accounts are listed in the attached evidence pack.")
    L += ["", HEADINGS[2]] + [f"- {t['time']}: {t['from']} to {t['to']}, {k(t['amount_kes'])}, {t['type'].replace('_', ' ').lower()} ({t['tx_id']})" for t in tx]
    if len(ev["transactions"]) > len(tx): L.append("- The remaining transactions are listed in the attached evidence pack.")
    L += ["", HEADINGS[3]] + [f"- {f}" for f in flags]
    L += ["", HEADINGS[4], "A compliance officer should verify the accounts and source of funds, check for a lawful explanation (wages, savings group, fundraising or trade), "
          "and decide whether to file with the Financial Reporting Centre. Do not alert the customers concerned."]
    return BANNER + "\n".join(L)


class LocalLLM:
    def __init__(self, name="Qwen/Qwen2.5-0.5B-Instruct"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name); self.m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).eval()

    def __call__(self, ev, attempt):
        import torch
        small = {**ev, "accounts": ev["accounts"][:8], "transactions": ev["transactions"][:8]}
        msg = [dict(role="system", content=SYSTEM), dict(role="user", content="EVIDENCE:\n" + json.dumps(small))]
        ids = self.tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt", return_dict=True); torch.manual_seed(attempt)
        kw = dict(do_sample=True, temperature=0.5) if attempt else dict(do_sample=False)
        with torch.no_grad(): out = self.m.generate(**ids, max_new_tokens=450, **kw)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


def draft_str(ev, llm=None, tries=2):
    log = []
    for a in range(tries if llm else 0):
        d = llm(ev, a); g, bad = grounding_check(d, ev); missing = [h for h in HEADINGS if h[3:].lower() not in d.lower()]
        log.append(dict(attempt=a, grounded=round(g, 3), problems=bad[:20], missing_sections=missing, text=d))
        if not bad and not missing: return BANNER + d, "llm", 1.0, log
    d = template_draft(ev); g, bad = grounding_check(d, ev)
    if bad: raise ValueError(f"template produced ungrounded tokens: {bad}")
    return d, "template", g, log
