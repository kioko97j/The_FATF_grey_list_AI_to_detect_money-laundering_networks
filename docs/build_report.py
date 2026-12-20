"""Build docs/Project_Report.pdf from the results files.   python docs/build_report.py [dataset]

Every result in the report is read from results/<dataset>, so run this again after new training runs.
Needs Microsoft Edge or Google Chrome, which prints the page to PDF.
"""
import datetime as dt, html, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; NAME = sys.argv[1] if len(sys.argv) > 1 else "small_hi"; R, D = ROOT / "results" / NAME, ROOT / "data/simulated" / NAME
rd = lambda p: json.loads(p.read_text())
base, gnn, abl, fed, ex = (rd(R / f"{f}.json") for f in ("baselines", "gnn", "ablation", "federated", "explain"))
cal = rd(D / "calibration.json"); df, nodes = pd.read_parquet(D / "transactions.parquet"), pd.read_parquet(D / "nodes.parquet")

vals = lambda runs, k="pr_auc": [r[k] for r in runs]
avg = lambda runs, k="pr_auc": float(np.mean(vals(runs, k)))
pct = lambda v: f"{100 * v:.0f}%"
n_ = lambda v: f"{v:,.0f}"
runs_ = lambda r: f"{len(r)} run" + ("s" if len(r) > 1 else "")
ours, multi, hyb, xg, rules = gnn["MuleGNN"], gnn["Multi-GNN"], gnn["MuleGNN-hybrid"], base["XGBoost + graph features"], base["Rules (any fires)"]
noise = max(max(vals(r)) - min(vals(r)) for r in gnn.values())                      # widest gap between repeats of one model

t = df.t; a, b = t.iloc[int(.6 * len(df))], t.iloc[int(.8 * len(df))]
part = {k: df[m] for k, m in dict(Training=t < a, Validation=(t >= a) & (t < b), Test=t >= b).items()}
grp = {k: set(x[x.is_laundering == 1].group) for k, x in part.items()}; shared = len(grp["Training"] & grp["Test"])


def table(head, rows, num=(), cls=""):
    c = lambda i: ' class="num"' if i in num else ""
    return f'<table class="{cls}"><thead><tr>' + "".join(f"<th{c(i)}>{h}</th>" for i, h in enumerate(head)) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td{c(i)}>{v}</td>" for i, v in enumerate(r)) + "</tr>" for r in rows) + "</tbody></table>"


def bars(items, hi=()):
    return '<div class="bars">' + "".join(f'<div class="{"hi" if k in hi else ""}"><span>{html.escape(k)}</span><i><b style="width:{100 * np.mean(v):.1f}%"></b></i><span class="num">{np.mean(v):.3f}'
        f'<small> {len(v)} run{"s" if len(v) > 1 else ""}</small></span></div>' for k, v in items) + "</div>"


def lines(series):
    W, H, L, B = 640, 210, 34, 26; n = max(len(v) for _, v, _ in series); x = lambda i: L + i * (W - L - 80) / (n - 1); y = lambda v: 8 + (1 - v) * (H - B - 8)
    s = "".join(f'<line x1="{L}" x2="{W - 80}" y1="{y(v)}" y2="{y(v)}" stroke="#d5d9db"/><text x="{L - 6}" y="{y(v) + 4}" text-anchor="end">{v}</text>' for v in (0, .25, .5, .75, 1))
    s += "".join(f'<text x="{x(i)}" y="{H - 6}" text-anchor="middle">{i + 1}</text>' for i in range(n)); last = None
    for name, v, c in sorted(series, key=lambda q: -q[1][-1]):
        ly = y(v[-1]) if last is None else max(y(v[-1]), last + 14); last = ly
        s += f'<polyline fill="none" stroke="{c}" stroke-width="2" points="{" ".join(f"{x(i):.1f},{y(q):.1f}" for i, q in enumerate(v))}"/><line x1="{W - 76}" x2="{W - 64}" y1="{ly}" y2="{ly}" stroke="{c}" stroke-width="2"/><text x="{W - 60}" y="{ly + 4}">{name}</text>'
    return f'<svg viewBox="0 0 {W} {H}">{s}</svg>'


SAMPLE = """<svg viewBox="0 0 640 190"><defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#555c62"/></marker></defs>
<rect x="0" y="6" width="470" height="150" fill="#f1f5f5"/><rect x="478" y="6" width="162" height="150" fill="#fff" stroke="#d5d9db" stroke-dasharray="4 3"/>
<g stroke="#555c62" stroke-width="1.5" marker-end="url(#a)"><path d="M62 45L148 45"/><path d="M62 112L148 112"/><path d="M172 48L288 76"/><path d="M172 109L288 84"/></g><path d="M312 80L408 80" stroke="#dc3c3d" stroke-width="3.5"/>
<path d="M432 76L540 45M432 84L540 112" stroke="#b4bcbf" stroke-width="1.5" stroke-dasharray="5 4"/>
<g fill="#858d92"><circle cx="50" cy="45" r="11"/><circle cx="50" cy="112" r="11"/><circle cx="160" cy="45" r="11"/><circle cx="160" cy="112" r="11"/></g><g fill="#0b5d63"><circle cx="300" cy="80" r="12"/><circle cx="420" cy="80" r="12"/></g><g fill="#fff" stroke="#b4bcbf" stroke-width="1.5"><circle cx="552" cy="45" r="11"/><circle cx="552" cy="112" r="11"/></g>
<text x="300" y="108" text-anchor="middle">sender</text><text x="420" y="108" text-anchor="middle">receiver</text><text x="360" y="68" text-anchor="middle" font-weight="600">scored payment</text><text x="105" y="145" text-anchor="middle">second step back</text><text x="235" y="145" text-anchor="middle">first step back</text><text x="559" y="145" text-anchor="middle">later: never visible</text>
<line x1="0" x2="636" y1="168" y2="168" stroke="#555c62" marker-end="url(#a)"/><text x="0" y="185">earlier</text><text x="636" y="185" text-anchor="end">time</text></svg>"""

steps = [("Simulate", "Kenyan accounts, everyday payments, hidden laundering"), ("Audit", "Look for giveaways and compare with published figures"), ("Build graph", "Accounts are points, payments are arrows"),
         ("Train", "Rules, XGBoost, six graph models"), ("Federate", "Train across institutions without sharing records"), ("Explain", "Group alerts into cases and draft reports"), ("Review", "Web app and officer dashboard")]
PART = {"- reverse": ("Reverse messages", "Separates money received from money sent"), "- ego": ("Ego IDs", "Marks the sender and receiver being scored, so loops can be noticed"), "- port": ("Port numbers", "Tells repeat payments to one person from payments to many"),
        "- edge_update": ("Edge updates", "Refreshes each payment's description after looking around it"), "- node_types": ("Account types", "Tells wallets, bank accounts, agents and tills apart"), "- cross_inst": ("Institution links", "Marks payments that cross institutions"),
        "- temporal": ("Time encoding", "Shows how long before the scored payment each event happened"), "- multitask": ("Account head", "Also learns to recognise mule accounts")}
drops = sorted(((k, avg(ours) - avg(v), v) for k, v in abl.items()), key=lambda q: -q[1])
weak = [PART[k][0].replace("Account", "account") for k, _, v in drops if max(vals(v)) >= min(vals(ours))]      # runs overlap with the full model
main = {**base, **gnn}; show = lambda k: {"Rules (any fires)": "Fixed rules", "XGBoost (transaction only)": "XGBoost, single payments"}.get(k, k)
cols = sorted(ours[0]["recall_by_pattern"]); lo, fa, fp = fed["Local only"], fed["Federated (FedAvg)"], fed["Federated (FedProx)"]
closed = (avg(fa) - avg(lo)) / (avg(hyb) - avg(lo)); same = max(vals(lo)) >= min(vals(fa)); by = lambda i, v: [r["by_institution"][i] for r in v]
up = [i for i in fa[0]["by_institution"] if min(by(i, fa)) > max(by(i, lo))]; down = [i for i in fa[0]["by_institution"] if max(by(i, fa)) < min(by(i, lo))]; ands = lambda v: " and ".join([", ".join(v[:-1]), v[-1]] if len(v) > 1 else v)
once = [k for k, v in gnn.items() if len(v) < 3]; dp = [(k, v) for k, v in fed.items() if "DP" in k]; E = ex["explanation"]
P = lambda s: s.replace("_", " ")

CSS = """@page{size:A4;margin:20mm 18mm 18mm;@bottom-left{content:"Mule network detection: project report";font:8pt Inter;color:#555c62}@bottom-right{content:counter(page);font:8pt Inter;color:#555c62}}
*{box-sizing:border-box}body{margin:0;font:10.2pt/1.52 Inter,"Segoe UI",sans-serif;color:#14161a;-webkit-print-color-adjust:exact}h1,h2{font-family:"Libre Caslon Text",Georgia,serif;font-weight:400;line-height:1.15}
h1{font-size:30pt;margin:0 0 4mm}h2{font-size:18pt;margin:8mm 0 3mm;padding-top:3mm;border-top:2px solid #0b5d63;break-after:avoid}h3{font-size:11pt;margin:5mm 0 1.5mm;break-after:avoid}p{margin:0 0 2.6mm;orphans:3;widows:3}ul,ol{margin:0 0 3mm;padding-left:5mm}li{margin-bottom:1mm}
.sub{color:#555c62;font-size:11pt}.big{display:grid;grid-template-columns:repeat(4,1fr);gap:6mm;margin:7mm 0}.big div{border-top:2px solid #0b5d63;padding-top:2mm;font-size:9pt;color:#555c62}.big b{display:block;font:400 22pt/1.2 "Libre Caslon Text",Georgia,serif;color:#14161a}
table{width:100%;border-collapse:collapse;font-size:8.9pt;margin:2mm 0 4mm}th,td{text-align:left;vertical-align:top;padding:1.5mm 3mm 1.5mm 0;border-bottom:1px solid #d5d9db}thead{display:table-header-group}th{font-weight:600;border-bottom:1.5px solid #14161a;vertical-align:bottom}table,tr,svg,.bars,.flow,.split,.note{break-inside:avoid}.num{text-align:right;font-variant-numeric:tabular-nums}
.tight td,.tight th{padding-right:2mm;font-size:8.3pt}.note{background:#f1f5f5;padding:3mm 4mm;margin:3mm 0 4mm}.note p:last-child{margin:0}.cap{break-before:avoid;font-size:8.6pt;color:#555c62;margin:-1mm 0 4mm}svg{width:100%;display:block;margin:2mm 0}svg text{font:11px Inter;fill:#14161a}
.bars{margin:3mm 0}.bars div{display:grid;grid-template-columns:48mm 1fr 27mm;gap:3mm;align-items:center;margin-bottom:1.1mm;font-size:9pt}.bars i{height:3.6mm;border-left:1px solid #858d92}.bars b{display:block;height:100%;background:#b4bcbf}.bars .hi b{background:#0b5d63}.bars .hi span:first-child{font-weight:600}.bars small{color:#555c62}
.flow{display:grid;grid-template-columns:repeat(7,1fr);gap:2mm;margin:4mm 0}.flow div{background:#f1f5f5;padding:2.5mm;font-size:7.9pt;line-height:1.35}.flow b{display:block;font-size:9.2pt;color:#0b5d63;margin-bottom:1mm}.split{display:grid;grid-template-columns:3fr 1fr 1fr;gap:1mm;margin:3mm 0;font-size:8.6pt;line-height:1.4}.split div{padding:3mm;background:#e3eff0}.split div:nth-child(2){background:#b7d6d8}.split div:nth-child(3){background:#0b5d63;color:#fff}
code{font:8.6pt Consolas,monospace}pre{font:8.6pt/1.5 Consolas,monospace;background:#f1f5f5;padding:3mm 4mm;white-space:pre-wrap;break-inside:avoid}dt{font-weight:600;break-after:avoid}dd{margin:0 0 2mm}"""
FONT = "".join(f'@font-face{{font-family:"{n}";font-weight:{w};src:url("{(ROOT / "frontend/node_modules/@fontsource" / f).as_uri()}")}}' for n, w, f in (
    ("Inter", 400, "inter/files/inter-latin-400-normal.woff2"), ("Inter", 600, "inter/files/inter-latin-600-normal.woff2"), ("Libre Caslon Text", 400, "libre-caslon-text/files/libre-caslon-text-latin-400-normal.woff2")))

body = f"""
<h1>Detecting money mule networks across banks and mobile money in Kenya</h1>
<p class="sub">How the model was designed, how the data was obtained, and how the model was trained, validated and deployed<br>Joseph Kioko Munyao, proposed PhD research in Computer Science (AI) · {dt.date.today():%d %B %Y}</p>
<p>This project builds a system that finds groups of accounts used to move criminal money between banks and mobile wallets. It looks at the network of payments around each transaction instead of checking payments one at a time. It also tests whether institutions can train together without sharing customer records, and it turns alerts into draft reports for a compliance officer.</p>
<div class="big"><div><b>{avg(ours):.2f}</b>ranking quality (PR-AUC) of the proposed model, MuleGNN</div><div><b>{avg(multi):.2f}</b>for Multi-GNN, the published design it extends</div><div><b>{avg(rules):.2f}</b>for fixed rules like those many institutions use</div><div><b>{pct(avg(ours, "network_recall"))}</b>of laundering networks had at least one payment flagged</div></div>
<div class="note"><p><b>Read every result with this in mind.</b> All transactions are simulated. The results show that the method works on the simulator, not on real Kenyan payments, and real performance should be expected to be lower.</p></div>
<h3>The main findings</h3><ul>
<li>MuleGNN flags {pct(avg(ours, "recall"))} of laundering payments, and {pct(avg(ours, "precision"))} of its alerts are right. Fixed rules flag {pct(avg(rules, "recall"))}, and {pct(avg(rules, "precision"))} of their alerts are right.</li>
<li>Federated training closed {pct(closed)} of the gap between institutions working alone and pooling all their data. {"That is within the variation between repeat runs, so it is not a reliable gain." if same else ""}</li>
<li>An early version scored 0.98 because the simulator contained giveaways. Those results were discarded and the simulator was rebuilt. Section 3 explains what happened.</li></ul>

<h3>Five questions in short</h3>{table(["Question", "Short answer", "Section"], [["How was the model designed?", "By extending Multi-GNN, a published graph model for payments, with four additions for Kenya's linked banks and wallets", "5 and 6"], ["How was the data obtained?", "It was generated by a simulator written for this project. No real customer data was accessed", "4"], ["How was it trained?", "On the first 60% of payments by date, using every rare laundering case in each pass", "7"],
 ["How was it validated?", "On later payments the model had not learned from, with repeat runs and automatic tests", "8 and 9"], ["How was it deployed?", "As a working prototype on one laptop. It is not in use at any institution", "12"]])}

<h2>1. The problem</h2>
<p>Kenya has been on the Financial Action Task Force (FATF) grey list since February 2024. Criminals split money across many recruited accounts, called mules, and move it between banks, wallets, agents and tills. Three things make this hard to catch:</p>
<ul><li><b>Rules look at single payments.</b> Small amounts spread over many accounts stay under every limit.</li><li><b>Each institution sees only its part.</b> A bank does not see what happens inside a wallet, and the reverse.</li><li><b>Confirmed cases are rare.</b> Most laundering is never detected, so there are few reliable examples to learn from.</li></ul>
<p>The project follows the five objectives of the concept note: a Kenyan simulator, a graph model, federated learning, explanations with draft reports, and evaluation with real users. The first four have a working first version. The fifth needs a partner institution and has not started.</p>

<h2>2. The system at a glance</h2><div class="flow">{"".join(f"<div><b>{i + 1}. {h}</b>{x}</div>" for i, (h, x) in enumerate(steps))}</div>
<p>Each step is one command, reads the output of the step before it, and saves its results to a file. The code is in Python, using PyTorch and PyTorch Geometric for graph models, XGBoost for the strongest conventional baseline, and Flower for federated learning. The results app is written in React.</p>

<h2>3. How it was developed</h2>
<p>The order of work was: simulator, features and graph, baselines, graph models, federated training, explanations and reports, then the web app. Before any long training run, every step was run on a very small dataset. Several real faults were found this way or by checking results that looked wrong. They are listed because they show how the results were tested.</p>
{table(["What was found", "Why it mattered", "What was done"], [
 ["Digital-lender tills had unlimited balances and swept KES 950 trillion to banks", "Impossible amounts in the data", "Excluded them from sweeps; added a test on maximum amounts"],
 ["Customers paid businesses that had not opened yet", "Impossible order of events", "Payments now require both accounts to be open; covered by a test"],
 ["Only launderers deposited cash into personal accounts, and only their forwarded payments contained cents", "A model could identify criminals without learning any pattern", "Discarded all results, rebuilt the simulator, and wrote an automatic audit"],
 ["Account-level scores were wrong for graph models with negative raw scores", "Federated models all appeared to score 0.047", "Corrected the metric; added a test that scores do not depend on scale"],
 ["The largest operator dominated federated averaging", "Smaller institutions barely influenced the shared model", "Weighted by the examples each institution actually trains on"]])}
<h3>The result that was too good</h3>
<p>The first full run gave MuleGNN a PR-AUC of 0.978. Tests had already ruled out the model seeing the future, so the simulator was examined. An audit grouped payments by simple facts, such as who pays whom and how the amount is written, and measured how many in each group were laundering. All 250 cash deposits into personal accounts were laundering, and so were all 253 wallet payments to business bank accounts that contained cents.</p>
<p>The simulator was changed so that lawful customers also do these things, and more lawful behaviour that resembles laundering was added. The same models then scored much lower, which shows how much the first version had flattered them.</p>
{table(["Model", "First simulator (discarded)", "Current simulator"], [["XGBoost, single payments", "0.561", f"{avg(base['XGBoost (transaction only)']):.3f}"], ["XGBoost + graph features", "0.868", f"{avg(xg):.3f}"], ["Multi-GNN", "0.886", f"{avg(multi):.3f}"], ["MuleGNN", "0.978", f"{avg(ours):.3f}"]], (1, 2))}

<h2>4. How the data was obtained</h2>
<p><b>No real transactions or customer records were accessed for this project.</b> Banks and mobile money operators hold such data privately, and no public dataset was found that covers Kenya's linked bank and mobile money system. The data was generated by a simulator written for this project, KenyaAMLSim. Its main advantage is that the true answer is known for every payment.</p>
{table(["Source", "How it was obtained", "How it is used"], [["Simulated payments", "Generated on the laptop by KenyaAMLSim, with a fixed random seed", "All training, validation and testing"], ["Published Kenyan totals", "News reports of Central Bank of Kenya data, and a web search summary of national statistics", "To check the simulator's scale"],
 ["IBM AMLworld, a public simulated benchmark", "Not downloaded yet. A loader is ready", "Not used in any result"], ["Real institution data", "Not requested yet. It needs ethics approval, a NACOSTI research permit and a data agreement", "Planned for a later stage"]])}
<h3>How the simulator makes the data</h3><ol><li><b>Create the population:</b> customers with an occupation, county, income, bank accounts and wallets, plus businesses, agents and branches.</li><li><b>Create lawful payments</b> for each customer over 60 days.</li><li><b>Add laundering:</b> 14 criminal organisations recruit mules from ordinary customers and run seven patterns.</li><li><b>Settle every payment in time order,</b> refusing those that break a balance or wallet limit.</li><li><b>Check the result</b> against published totals and search it for giveaways.</li></ol>
{table(["What the dataset contains", "Amount"], [["Payments over 60 days", n_(len(df))], ["Accounts", f"{n_(len(nodes))}: " + ", ".join(f"{n_(v)} {dict(wallet='wallets', bank_acct='bank accounts', paybill='tills and paybills', agent='agents', branch='bank branches')[k]}" for k, v in nodes.kind.value_counts().items())],
 ["Institutions", "4 banks and 2 mobile money operators"], ["Laundering payments", f"{n_(df.is_laundering.sum())} ({100 * df.is_laundering.mean():.2f}%), in {df[df.is_laundering == 1].group.nunique()} separate groups"]])}
<h3>Lawful behaviour</h3><p>Customers receive salaries, pay bills, shop, send money to family, use agents, borrow and repay. The simulator deliberately includes lawful behaviour that looks suspicious: weekly wages paid to many wallets, savings groups (chamas), fundraising (harambee), traders who pay a supplier minutes after being paid, rent collection, and loans between friends. Without these, any detector would look better than it is.</p>
<h3>Laundering patterns</h3>{table(["Pattern", "What happens", "Payments"], [[P(k).capitalize(), x, n_((df.pattern == k).sum())] for k, x in dict(
 fan_out="One bank account pays 10 to 29 mule wallets", cashout_smurfing="Mules are paid, then each withdraws cash at several agents", paybill_layering="Mules pay a controlled till, which is swept to a business account", scatter_gather="Money is split across wallets, then collected in one account",
 bank_wallet_pingpong="Money moves repeatedly between bank accounts and wallets", rapid_passthrough="Money passes along a chain of wallets, then is withdrawn", cycle="Money returns to the account it started from").items()], (2,))}
<p>Mules are ordinary simulated customers who also keep making normal payments, so no account is entirely criminal.</p>
<h3>Comparison with published figures</h3>{table(["Check", "Simulated", "Published", "Source"], [[n, f"{v['simulated']:,.0f}", f"{v['published']:,.0f}", html.escape(v["source"])] for n, v in zip(("Agent cash per active customer per month, KES", "Customers per agent"), cal["targets"].values())], (1, 2))}
<p>Small simulations keep extra agents so that every county has some, so the second check is not met. Incomes, activity rates and the details of each laundering pattern are still <b>assumptions</b>. They need to be replaced with survey data, published cases and interviews with compliance officers.</p>

<h2>5. From payments to a graph</h2>
<p>Accounts become points and payments become arrows between them, each with a time. Two accounts can be joined by many arrows. The question asked of the model is: <b>is this payment part of laundering?</b></p>
<h3>The rule against seeing the future</h3><p>A payment is scored using only payments that happened strictly before it. This is how a live system would work. For each payment, the program collects a small network: up to 8 recent incoming and 8 recent outgoing payments for the sender and the receiver, then up to 4 in each direction for the accounts those lead to, going back 14 days at most.</p>
{SAMPLE}<p class="cap">How one payment is scored. Only the shaded part is visible to the model. The second step does not pass through agents or utilities, because they link thousands of unrelated people.</p>
<h3>What describes each payment</h3><ul><li><b>22 basic facts:</b> amount, time of day, weekend or month end, payment type, age of both accounts and their identity-check level.</li><li><b>42 network facts</b>, used by XGBoost and the hybrid model: for example how many people the sender paid in the last 24 hours, whether a similar amount arrived shortly before, and whether the payment closes a loop.</li></ul>
<p>Values are scaled with fixed formulas, not with averages learned from the data, so nothing about the test period can leak into training.</p>

<h2>6. How the model was designed</h2><p>The design started from what makes mule networks hard to see. Each difficulty led to a choice.</p>
{table(["Difficulty", "Design choice"], [["One payment looks normal alone", "Score each payment together with the payments around its sender and receiver"], ["Direction and repetition matter", "Keep every payment as a separate arrow, and treat money in and money out differently"], ["Speed is a warning sign", "Give the model the time between each earlier payment and the scored one"], ["Money crosses banks and wallets", "Tell the model the account types and mark payments between institutions"],
 ["Agents and utilities connect almost everyone", "Do not look through them to other customers"], ["Institutions must be able to train together", "Use a small model, and a scaling method (LayerNorm) that survives averaging"]])}
<h3>Models compared</h3>{table(["Model", "What it is", "Why it is included"], [["Fixed rules", "Six rules, such as large amounts or many payments in a day", "Stands in for current practice"], ["XGBoost, single payments", "Decision trees on the 22 basic facts", "Shows what is possible without the network"], ["XGBoost + graph features", "The same, with the 42 network facts", "The strongest conventional method"],
 ["GIN, GAT, PNA", "Standard graph neural networks", "Show what an ordinary graph model achieves"], ["Multi-GNN", "Published design for payment networks (Egressy et al., 2024), re-implemented here", "The design this work extends"], ["MuleGNN", "Multi-GNN plus four additions", "The proposed model"], ["MuleGNN-hybrid", "MuleGNN plus the 42 network facts", "Tests whether hand-made facts still help"]])}
<p>A graph neural network works by passing messages. Each account gathers information from its neighbours' payments, combines it with its own, and repeats. After two rounds it has a summary of its surroundings up to two steps away. The model then combines the summaries of the sender, the receiver and the payment itself into one score.</p>
{table(["Part of MuleGNN", "What it does", "Origin"], [[PART[k][0], PART[k][1], "Multi-GNN" if k in ("- reverse", "- ego", "- port", "- edge_update") else "Added here"] for k in PART])}
<p>MuleGNN has {n_(ours[0]["params"])} adjustable values, which is small. It trains on an ordinary laptop.</p>

<h2>7. How training worked</h2>
<p>Training means showing the model payments with known answers and adjusting it to reduce its mistakes. One full training run of a graph model goes like this:</p>
<ol><li><b>Choose examples.</b> Only about 1 payment in 100 is laundering, so a model could score 99% by never raising an alert. Each pass therefore uses all {n_(len(part["Training"][part["Training"].is_laundering == 1]))} laundering payments from the training period and five randomly chosen lawful payments for each one. The lawful sample changes every pass. Validation and test data are never rebalanced.</li>
<li><b>Work in batches of 256.</b> For each batch the program builds the small past-only networks, the model scores the payments, and the error is measured.</li><li><b>Adjust.</b> The model's values are changed slightly to reduce the error. MuleGNN's error also includes how well it recognises mule accounts, at 30% weight.</li>
<li><b>Check after every pass.</b> The model is scored on the validation period. The best version so far is kept.</li><li><b>Stop.</b> Training ends after 12 passes, or sooner if five passes in a row bring no improvement. The best version is restored, not the last one.</li></ol>
{table(["Setting", "Value", "Setting", "Value"], [["Graph layers", "2", "Optimiser", "AdamW, weight decay 0.0001"], ["Hidden size", "48", "Learning rate", "0.002, falling to 5% of that"], ["Dropout", "0.1", "Batch size", "256 payments"], ["Passes", "12 at most", "Early stopping", "After 5 passes without improvement"], ["Error measure", "Binary cross-entropy", "Gradient limit", "1.0"]])}
<p>XGBoost used up to 600 trees of depth 6 with a learning rate of 0.05, and stopped after 50 trees without improvement on the validation period.</p>
<h3>Repeat runs</h3><p>Training starts from random values, so results vary from run to run. Models are trained again with different random seeds and the average is reported. The number of runs is {", ".join(f"{k} {runs_(v)}" for k, v in main.items() if k in ("MuleGNN", "Multi-GNN", "GIN", "XGBoost + graph features"))}. The widest gap between two runs of one graph model is {noise:.3f}. {f"{ands(once)} and the privacy tests were run only once, to save time." if once else ""}</p>
<h3>Computer and time</h3><p>Everything ran on a laptop with a 4-core Intel i7 processor, 16 GB of memory and no graphics card. One MuleGNN run takes about {np.mean(vals(ours, "seconds")) / 60:.0f} minutes, including scoring.</p>
<h3>What was not done</h3><p>The settings above were chosen by hand. There was no systematic search for better ones. The number of neighbours and the learning-rate decay were chosen from validation scores on the first simulator. Scores for each training pass were not saved for the pooled models, so this report cannot show their learning curves.</p>

<h2>8. How it was validated and tested</h2><h3>Splitting by time</h3><p>Payments were divided by date (January to March 2026 in the simulation), never at random. The model learns from the past and is judged on the future, as it would be in use.</p>
<div class="split">{"".join(f"<div><b>{k}</b><br>{x.timestamp.min():%d %b} to {x.timestamp.max():%d %b}<br>{n_(len(x))} payments<br>{n_(x.is_laundering.sum())} laundering, {len(grp[k])} groups</div>" for k, x in part.items())}</div>
{table(["Period", "Used for", "Never used for"], [["Training", "Adjusting the model", "Reporting results"], ["Validation", "Choosing the best pass and setting the alert threshold", "Adjusting the model directly"], ["Test", "The results in this report", "Any choice about a model or its threshold"]])}
<p>{"No laundering group appears in both the training and test periods, so the model is not rewarded for remembering a group." if not shared else f"{shared} laundering groups span both the training and test periods."} The criminal organisations behind the groups can appear in both. Test scores were seen during development, including when the first simulator was replaced, so a final evaluation should use a freshly generated dataset.</p>
<h3>Measures</h3>{table(["Measure", "Meaning"], [["PR-AUC", "How well laundering is ranked above lawful payments. 1 is perfect. Random guessing scores about 0.01 here. This is the main measure"], ["Precision", "Of the payments flagged, the share that were laundering"], ["Recall", "Of the laundering payments, the share that were flagged"], ["F1", "One number that balances precision and recall"], ["Networks found", "Share of laundering groups with at least one flagged payment"], ["Precision at 20 a day", "Share of alerts that are right if officers can review only 20 a day"]])}
<p>Accuracy is not reported. With 1% laundering, a model that never raises an alert would be 99% accurate.</p>
<h3>Automatic tests</h3><p>The project has 22 Python tests and 4 for the web app. The most important ones check the method itself:</p><ul><li><b>Deleting the future changes nothing.</b> All later payments are removed, and every feature and model score must stay the same.</li><li><b>Hidden answers stay hidden.</b> The laundering labels are erased, and the model's inputs and scores must stay the same.</li><li><b>No giveaways.</b> No simple description of a single payment may identify laundering in more than 25% of cases.</li><li><b>Institutions stay blind.</b> Changing customer details at other institutions must not change what one institution sees.</li><li><b>Reports contain no invented facts.</b> Invented accounts, amounts and dates must be caught.</li></ul>

<h2>9. Results</h2><h3>Comparison of models</h3><p class="cap" style="margin:0;break-after:avoid">PR-AUC on the test period, averaged over runs. The proposed model and its hybrid version are in teal.</p>{bars([(show(k), vals(v)) for k, v in main.items()], ("MuleGNN", "MuleGNN-hybrid"))}
{table(["Model", "PR-AUC", "F1", "Precision", "Recall", "Networks found", "Precision at 20 a day"], [[show(k)] + [f"{avg(v, m):.2f}" for m in ("pr_auc", "f1", "precision", "recall", "network_recall", "precision_at_budget")] for k, v in main.items()], range(1, 7), "tight")}
<ul><li><b>The network matters.</b> Adding network facts raises XGBoost from {avg(base["XGBoost (transaction only)"]):.2f} to {avg(xg):.2f}.</li><li><b>Ordinary graph models are not enough.</b> GIN, GAT and PNA all score below XGBoost with network facts.</li><li><b>MuleGNN scores highest.</b> Its lead over Multi-GNN is {avg(ours) - avg(multi):.2f}, well above the variation between runs.</li><li><b>Hand-made facts add nothing visible.</b> The hybrid scores {avg(hyb):.2f} against {avg(ours):.2f}.</li></ul>
<h3>By laundering pattern</h3><p class="cap" style="margin:0;break-after:avoid">Share of laundering payments flagged. Some patterns have few payments in the test period, so treat single percentages with care.</p>{table(["Model"] + [P(c).capitalize() for c in cols], [[show(k)] + [pct(np.mean([r["recall_by_pattern"][c] for r in v])) for c in cols] for k, v in main.items() if k in ("Rules (any fires)", "XGBoost + graph features", "Multi-GNN", "MuleGNN")], range(1, 8), "tight")}
<h3>What each part contributes</h3><p>MuleGNN was retrained with one part removed at a time. A larger drop means the part matters more.</p>{table(["Part removed", "PR-AUC", "Drop", "Runs"], [[PART[k][0], f"{avg(v):.3f}", f"{d:.3f}", len(v)] for k, d, v in drops], (1, 2, 3))}
<p>{f"For {ands(weak)}, some runs without the part scored as well as some runs of the full model, so there is no solid evidence yet that {'these parts help' if len(weak) > 1 else 'this part helps'}. For the other parts, every run without the part scored below every run of the full model." if weak else "For every part, all runs without it scored below all runs of the full model."} Three runs each is still a small number.</p>

<h2>10. Training across institutions</h2>
<p>In federated learning, each institution trains on its own payments and sends only the changes to the model, not customer records. A coordinator averages the changes and sends the new model back. Here six simulated institutions did this for 12 rounds. Each sees only payments it sent or received, and it knows nothing about other institutions' customers except the account number and type.</p>
{bars([("Each institution alone", vals(lo)), ("Federated (FedAvg)", vals(fa)), ("Federated (FedProx)", vals(fp)), ("All data pooled", vals(hyb))], ("Federated (FedAvg)", "Federated (FedProx)"))}<p class="cap">PR-AUC on the test period, using the hybrid model. Each payment is scored by the sender's institution.</p>
<p>{"Overall, sharing the model gave no reliable gain: runs of the two approaches overlap." if same else "Sharing the model helped in every run."} The effect differs by institution. {f"{P(ands(up))} did better in every run." if up else ""} {f"{P(ands(down))} did worse in every run." if down else ""} Averaging models does not give any institution the missing half of a network, which is probably the main reason. In most runs the validation score was still rising at the last round, so more rounds may help.</p>
{lines([("FedAvg", fa[0]["history"], "#257de0"), ("FedProx", fp[0]["history"], "#f47230")])}<p class="cap">Validation PR-AUC after each training round, first run.</p>
{table(["Institution", "Training payments", "Alone", "Federated", "Change"], [[P(i), n_(fed["clients"][i]["train_tx"]), f"{(x := np.mean([r['by_institution'][i] for r in lo])):.2f}", f"{(y := np.mean([r['by_institution'][i] for r in fa])):.2f}", f"{y - x:+.2f}"] for i in fa[0]["by_institution"]], (1, 2, 3, 4))}
<p class="cap">PR-AUC by institution, averaged over runs. BANK D is left out because it sent too few laundering payments in the test period.</p>
<h3>Privacy protection</h3><p>Two protections were tested. <b>Secure aggregation</b> hides each institution's update so that only the total can be read. The arithmetic works, but this is a demonstration and lacks the key exchange a real deployment needs. <b>Differential privacy</b> adds random noise to the updates. Its strength is measured by epsilon (ε): smaller is stronger, and useful values are usually below 10.</p>
{table(["Protection", "ε", "PR-AUC"], [["Size limit only, no noise" if v[0]["epsilon"] is None else f"Noise level {k.split('noise ')[1].rstrip(')')}", "none" if v[0]["epsilon"] is None else n_(v[0]["epsilon"]), f"{avg(v):.3f}"] for k, v in dp], (1, 2))}
<p>With only six institutions, noise strong enough to give a real guarantee destroys the model. This noise protects a whole institution's update. Protecting individual customers instead needs a different method and is future work.</p>

<h2>11. From alerts to draft reports</h2><p>These results come from the first MuleGNN-hybrid run.</p><ol><li><b>Group alerts into cases.</b> Alerts that share an account within three days become one case. Agents and utilities never link cases. {ex["alerts"]} alerts became {ex["cases"]} cases, of which {ex["multi_alert_cases"]} had three or more alerts.</li><li><b>Explain the alert.</b> A method called GNNExplainer finds the earlier payments that most influenced the score.</li><li><b>Name the pattern.</b> Simple written rules match the case to a known laundering pattern, so an officer can check why.</li><li><b>Write a draft.</b> A fixed template fills in a suspicious transaction report using only the case evidence.</li><li><b>Check every fact.</b> Each account, date and amount in the draft must exist in the evidence.</li></ol>
{table(["Check", "Result"], [["Alerts belonging to one real network, in cases with three or more alerts", pct(ex["mean_purity_multi"])], ["Pattern named correctly, when at least half the alerts are from a real network", pct(ex["typology_match_accuracy_multi"])], ["Facts in drafts found in the evidence", pct(ex["grounded_share"])], ["Explanation overlap with the true network: GNNExplainer", f"{E['explainer']:.2f}"], ["The same, taking the ten most recent linked payments", f"{E['recent']:.2f}"], ["The same, taking ten at random", f"{E['random']:.2f}"]], (1,))}
<p>{"GNNExplainer did worse than simply listing the most recent linked payments. This was measured on only " + str(ex["explanations_scored"]) + " alerts. Better explanations are an open task." if E["explainer"] < E["recent"] else "GNNExplainer did better than listing the most recent linked payments."} The fact check catches invented facts, but not a true fact attached to the wrong person. The software never files a report. A compliance officer decides.</p>

<h2>12. How the model was deployed</h2>
<div class="note"><p><b>The model is a working prototype on one laptop.</b> It is not running at any bank or mobile money operator, it has never scored a real payment, and it is not hosted online.</p></div>
<h3>What runs today</h3><ol><li><b>The trained model is saved to a file</b> of about {(R / "MuleGNN-hybrid.pt").stat().st_size / 1024:.0f} KB. It holds the model's values, its settings and the alert threshold chosen on the validation period.</li><li><b>A command loads that file,</b> scores the test period in one batch, and writes the cases, evidence and draft reports.</li><li><b>The results app</b> (React) shows the model comparisons, federated results and cases with their money flow. It only reads exported files and opens only on the same computer.</li><li><b>The review dashboard</b> (Streamlit) lets an officer read a case, edit the draft, and escalate or dismiss it. A written reason is required, and each decision is logged.</li></ol>
<p>The code is kept in a GitHub repository, with the exact library versions, so another researcher can set it up.</p>
<h3>What real use would need</h3>{table(["Stage", "What has to happen"], [["1. Permission", "Ethics approval, a NACOSTI permit, a data protection assessment and an agreement with a partner institution"], ["2. Installation at the partner", "Run everything on the partner's own computers, so customer data never leaves"], ["3. Retraining", "Train and set the threshold again on the partner's data, because the simulated threshold will not fit"], ["4. Silent trial", "Score new payments beside the existing system, without acting on the alerts, and have officers judge them"],
 ["5. Live connection", "Build a service that scores payments as they arrive. The present system works only in batches"], ["6. Security", "Add sign-in, access control, encryption and a protected audit log. None of these exist yet"], ["7. Monitoring", "Track false alerts, fairness between groups and changes in behaviour, and retrain when results fall"]])}
<p>At every stage a compliance officer makes the decision. The model should never freeze an account or file a report by itself.</p>

<h2>13. Limits and next steps</h2>{table(["Limit", "What to do next"], [["All data is simulated, and many of its details are assumptions", "Replace them with FinAccess survey values, published cases and 10 to 15 officer interviews"], [f"The test period has only {len(grp['Test'])} laundering groups", "Generate larger datasets on a stronger computer, and test at 0.1% laundering"], ["Results were not checked on a public benchmark", "Run the IBM AMLworld dataset. The loader is written and tested, but the data must be downloaded"],
 ["Settings were chosen by hand", "Run a systematic search using validation data only"], ["Simulated labels are complete, and real ones are not", "Use methods for partly labelled data when partner data arrives"], ["A language model for drafting reports is written but untested", "Test it against the template with the fact check switched on"], ["No real users or real data yet", "Obtain ethics approval, a NACOSTI permit and a partner institution"]])}

<h2>14. Running it again</h2><pre>python run.py simulate                 # create the data
python -m kenyaamlsim.audit small_hi   # check for giveaways
python run.py baselines --seeds 5      # rules and XGBoost
python run.py gnn --seeds 3            # graph models
python run.py ablation --seeds 3       # remove one part at a time
python run.py federated --seeds 3      # training across institutions
python run.py explain                  # cases, explanations, draft reports
python -m pytest                       # automatic tests
streamlit run dashboard/app.py         # officer review dashboard
python docs/build_report.py            # rebuild this report</pre><p>The random seeds are fixed and exact library versions are recorded in <code>requirements.lock.txt</code>. The README explains installation and the design decisions.</p>

<h2>Sources</h2><ul style="font-size:8.3pt;line-height:1.4"><li>Altman, E., et al. (2023). Realistic synthetic financial transactions for anti-money laundering models. <i>NeurIPS 36, Datasets and Benchmarks Track</i>.</li><li>Egressy, B., et al. (2024). Provably powerful graph neural networks for directed multigraphs. <i>AAAI 38</i>(10), 11838–11846.</li><li>McMahan, B., et al. (2017). Communication-efficient learning of deep networks from decentralized data. <i>AISTATS</i>.</li><li>Ying, R., et al. (2019). GNNExplainer: Generating explanations for graph neural networks. <i>NeurIPS 32</i>.</li><li>Business Daily (14 January 2026). Mobile money agents' cash transfers drop by Sh430bn. Reports Central Bank of Kenya data.</li><li>Agent and subscriber counts are attributed to the Kenya National Bureau of Statistics in a web search summary. Confirm them in the original publication before citing.</li></ul>
"""
doc = f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Mule network detection: project report</title><style>{FONT}{CSS}</style><body>{body}</body></html>'
exe = next(p for p in map(Path, (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe")) if p.exists()); out = ROOT / "docs/Project_Report.pdf"
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    src = Path(tmp) / "report.html"; src.write_text(doc, encoding="utf-8"); out.unlink(missing_ok=True)
    subprocess.run([str(exe), "--headless=new", "--disable-gpu", f"--user-data-dir={tmp}/profile", "--no-pdf-header-footer", "--virtual-time-budget=4000", f"--print-to-pdf={out}", src.as_uri()], check=True, capture_output=True, timeout=120)
print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
