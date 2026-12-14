"""Case review dashboard.   streamlit run dashboard/app.py -- --data small_hi

Decisions are logged locally for audit and as future training labels. Nothing is sent or filed from here.
"""
import argparse, csv, datetime as dt, json, sys
from pathlib import Path
import pandas as pd, streamlit as st
from pyvis.network import Network

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--data", default="small_hi"); a, _ = ap.parse_known_args(sys.argv[1:])
OUT = ROOT / "results" / a.data; LOG = OUT / "decisions.csv"
COLOR = {"wallet": "#257de0", "bank_acct": "#f47230", "paybill": "#00b894", "agent": "#9c9c9c", "branch": "#9c9c9c"}
SHAPE = {"wallet": "dot", "bank_acct": "square", "paybill": "diamond", "agent": "triangle", "branch": "triangle"}

st.set_page_config("Mule network cases", layout="wide"); st.title("Mule network cases")
if not (OUT / "cases.parquet").exists(): st.error(f"No cases for '{a.data}'. Run: python run.py explain --data {a.data}"); st.stop()
cases = pd.read_parquet(OUT / "cases.parquet"); done = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=["case_id", "decision"])
state = done.drop_duplicates("case_id", keep="last").set_index("case_id").decision.to_dict()

f1, f2 = st.columns([1, 2])
show = f1.selectbox("Show", ["Not reviewed", "All"]); least = f2.slider("Minimum alerts in case", 1, int(max(cases.n_alerts.max(), 2)), min(3, int(cases.n_alerts.max())))
v = cases[(cases.n_alerts >= least) & ((show == "All") | ~cases.case_id.isin(state))]
if v.empty: st.info("No cases match these filters."); st.stop()
cid = st.selectbox("Case", v.case_id, format_func=lambda c: f"{c}  |  risk {v.set_index('case_id').risk_score[c]:.2f}  |  {v.set_index('case_id').pattern[c].replace('_', ' ')}" + (f"  |  {state[c]}" if c in state else ""))
ev = json.loads((OUT / "cases" / f"{cid}.json").read_text()); s = ev["summary"]
for c, (k, x) in zip(st.columns(5), [("Highest risk score", f"{ev['risk_score']:.2f}"), ("Transactions", s["n_transactions"]), ("Customer accounts", s["n_customer_accounts"]), ("Hours spanned", s["time_span_hours"]), ("Institutions", len(s["institutions"]))]): c.metric(k, x)
st.write(f"**Suspected pattern:** {ev['pattern_description']}")

left, right = st.columns([3, 2])
with left:
    st.subheader("Money flow"); n = Network(height="460px", width="100%", directed=True, cdn_resources="in_line", bgcolor="#ffffff", font_color="#191919")
    for x in ev["accounts"]: n.add_node(x["id"], label=x["id"].split(":")[1], color=COLOR[x["type"]], shape=SHAPE[x["type"]], size=16, title=f"{x['id']} | {x['type']} | open {x['age_days']} days | sent {x['sent_kes']:,.0f} | received {x['received_kes']:,.0f}")
    for t in ev["transactions"]: n.add_edge(t["from"], t["to"], title=f"{t['time']} | KES {t['amount_kes']:,.0f} | {t['type']}", color="#dc3c3d" if t["basis"] == "alert" else "#9c9c9c", dashes=t["basis"] != "alert", width=2)
    st.components.v1.html(n.generate_html(), height=480)
    st.caption("Circle: wallet. Square: bank account. Diamond: paybill or till. Triangle: agent or branch. Solid red: alerted transaction. Dashed grey: context from the explanation.")
with right:
    st.subheader("Draft report"); txt = st.text_area("Edit before use", (OUT / "cases" / f"{cid}.txt").read_text(encoding="utf-8"), height=400, key=f"d_{cid}")
    note = st.text_input("Reason for decision", key=f"n_{cid}"); b1, b2 = st.columns(2)
    for b, lab, dec in ((b1, "Escalate to reporting officer", "escalated"), (b2, "Dismiss as lawful", "dismissed")):
        if b.button(lab, use_container_width=True, disabled=not note.strip()):
            new = not LOG.exists()
            with LOG.open("a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh); new and w.writerow(["time", "case_id", "decision", "reason"]); w.writerow([dt.datetime.now().isoformat(timespec="seconds"), cid, dec, note])
            if dec == "escalated": (OUT / "cases" / f"{cid}_reviewed.txt").write_text(txt, encoding="utf-8")
            st.rerun()
    st.caption("A reason is required. This tool never files a report; the reporting officer does.")
st.subheader("Transactions"); st.dataframe(pd.DataFrame(ev["transactions"]), hide_index=True, use_container_width=True)
