import { useMemo, useState } from "react";
import { useWidth } from "./charts.jsx";
import { f3, kes, layout, num, pct, words } from "./lib.js";

const KIND = {
  wallet: ["Wallet", "var(--k1)"], bank_acct: ["Bank account", "var(--k2)"], paybill: ["Paybill or till", "var(--k3)"],
  agent: ["Agent", "var(--k0)"], branch: ["Bank branch", "var(--k0)"],
};

function Mark({ type, x = 9, y = 9 }) {
  const p = { fill: KIND[type][1], className: "node" };
  if (type === "bank_acct") return <rect x={x - 6.5} y={y - 6.5} width="13" height="13" rx="2" {...p} />;
  if (type === "paybill") return <path d={`M${x} ${y - 8}L${x + 8} ${y}L${x} ${y + 8}L${x - 8} ${y}Z`} {...p} />;
  if (type === "agent" || type === "branch") return <path d={`M${x} ${y - 7}L${x + 7.5} ${y + 6}L${x - 7.5} ${y + 6}Z`} {...p} />;
  return <circle cx={x} cy={y} r="7" {...p} />;
}

function Flow({ ev, pick, setPick }) {
  const [ref, w] = useWidth();
  const { pos, height } = useMemo(() => layout(ev.accounts, ev.transactions, w), [ev, w]);
  const big = Math.max(...ev.transactions.map((t) => t.amount_kes));
  const on = (t) => !pick || t.from === pick || t.to === pick;
  const path = (t) => {
    const a = pos.get(t.from), b = pos.get(t.to), back = b.x <= a.x, dx = back ? 60 : (b.x - a.x) / 2;
    return `M${a.x} ${a.y}C${a.x + dx} ${a.y} ${b.x + (back ? dx : -dx)} ${b.y} ${b.x + (back ? 10 : -10)} ${b.y}`;
  };
  return (
    <div ref={ref}>
      <svg width={w} height={height} className="flow" role="group" aria-label="Money flow between accounts, left to right">
        <defs>
          {["alert", "explanation"].map((b) => (
            <marker key={b} id={`tip-${b}`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L8 4L0 8Z" className={"tip " + b} /></marker>
          ))}
        </defs>
        {ev.transactions.map((t) => (
          <path key={t.tx_id} className={`edge ${t.basis}${on(t) ? "" : " off"}`} markerEnd={`url(#tip-${t.basis})`} strokeWidth={1 + 3 * Math.sqrt(t.amount_kes / big)} d={path(t)}>
            <title>{`${kes(t.amount_kes)}, ${words(t.type).toLowerCase()}\n${t.from} to ${t.to}\n${t.time}`}</title>
          </path>
        ))}
        {ev.accounts.map((a) => {
          const p = pos.get(a.id), toggle = () => setPick(pick === a.id ? null : a.id);
          return (
            <g key={a.id} tabIndex="0" role="button" aria-pressed={pick === a.id} aria-label={`${KIND[a.type][0]} ${a.id}`} className={"acct" + (pick === a.id ? " on" : "")}
              onClick={toggle} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } }}>
              <title>{`${a.id}\nOpen ${num(a.age_days)} days\nSent ${kes(a.sent_kes)}, received ${kes(a.received_kes)}`}</title>
              <rect x={p.x - 13} y={p.y - 13} width="92" height="26" fill="transparent" />
              <Mark type={a.type} x={p.x} y={p.y} />
              <text x={p.x + 12} y={p.y + 4}>{a.id.split(":")[1]}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

const Fact = ({ name, children }) => <div><dt>{name}</dt><dd>{children}</dd></div>;

function Case({ c, showTruth }) {
  const [pick, setPick] = useState(null);
  const ev = c.evidence, s = ev.summary, tx = ev.transactions.filter((t) => !pick || t.from === pick || t.to === pick);
  return (
    <div className="case">
      <h2>{ev.case_id}: {ev.pattern_description}</h2>
      <dl className="facts">
        <Fact name="Payments">{s.n_transactions}</Fact><Fact name="Customer accounts">{s.n_customer_accounts}</Fact><Fact name="Hours spanned">{s.time_span_hours}</Fact>
        <Fact name="Institutions">{s.institutions.length}</Fact><Fact name="Largest payment">{kes(s.largest_transaction_kes)}</Fact>
      </dl>
      {showTruth && (
        <p className="note">{c.truth.true_group
          ? <>True pattern: <b>{words(c.truth.true_pattern)}</b>. {pct(c.truth.purity)} of the alerts belong to this network, and they cover {pct(c.truth.coverage)} of its payments in the test period.</>
          : <>This case is a <b>false alarm</b>: none of its alerts were laundering.</>}</p>
      )}
      <h3>Money flow</h3>
      <p className="legend">
        {["wallet", "bank_acct", "paybill", "agent"].map((k) => <span key={k}><svg width="18" height="18" aria-hidden="true"><Mark type={k} /></svg>{k === "agent" ? "Agent or branch" : KIND[k][0]}</span>)}
        <span><i className="key alert" />Alerted payment</span><span><i className="key explanation" />Context</span>
      </p>
      <Flow ev={ev} pick={pick} setPick={setPick} />
      <p className="hint">{pick ? <>Showing payments of {pick}. <button className="link" onClick={() => setPick(null)}>Show all</button></> : "Select an account to see only its payments. Thicker lines are larger payments."}</p>
      <h3>{tx.length} {tx.length === 1 ? "payment" : "payments"}</h3>
      <div className="scroll tall">
        <table>
          <thead><tr><th>Time</th><th>From</th><th>To</th><th>Type</th><th className="num">Amount (KES)</th><th>Basis</th></tr></thead>
          <tbody>{tx.map((t) => (
            <tr key={t.tx_id}><td className="nowrap">{t.time}</td><td>{t.from}</td><td>{t.to}</td><td>{words(t.type).toLowerCase()}</td><td className="num">{num(Math.round(t.amount_kes))}</td><td>{t.basis === "alert" ? "Alert" : "Context"}</td></tr>
          ))}</tbody>
        </table>
      </div>
      <h3>Draft report</h3>
      <pre className="draft">{c.draft}</pre>
    </div>
  );
}

export default function Cases({ cases, explain }) {
  const [least, setLeast] = useState(3), [pat, setPat] = useState("all"), [id, setId] = useState(null), [truth, setTruth] = useState(false);
  const pats = [...new Set(cases.map((c) => c.evidence.matched_pattern))].sort();
  const list = cases.filter((c) => c.n_alerts >= least && (pat === "all" || c.evidence.matched_pattern === pat));
  const cur = list.find((c) => c.evidence.case_id === id) ?? list[0], x = explain.explanation;
  return (
    <>
      <section className="band">
        <h1>{cases.length} cases built from {explain.alerts} alerts</h1>
        <p className="lead">Alerts that share an account within three days become one case. Each case has its evidence and a draft report for a compliance officer to check.</p>
        <div className="filters">
          <label>Minimum alerts in case<select id="least" value={least} onChange={(e) => setLeast(+e.target.value)}>{[1, 2, 3, 5, 10].map((n) => <option key={n}>{n}</option>)}</select></label>
          <label>Suspected pattern<select id="pattern" value={pat} onChange={(e) => setPat(e.target.value)}><option value="all">All patterns</option>{pats.map((p) => <option key={p} value={p}>{words(p)}</option>)}</select></label>
          <label className="check"><input id="truth" type="checkbox" checked={truth} onChange={(e) => setTruth(e.target.checked)} />Show the simulator's true answer</label>
        </div>
      </section>
      {!cur ? <section className="band"><p>No cases match these filters. Lower the minimum number of alerts or choose all patterns.</p></section> : (
        <section className="band cases"><div className="review">
          <nav aria-label="Cases" className="caselist">
            {list.map((c) => (
              <button key={c.evidence.case_id} aria-current={c === cur} onClick={() => setId(c.evidence.case_id)}>
                <strong>{c.evidence.case_id}</strong><span>{words(c.evidence.matched_pattern)}</span>
                <small>{c.n_alerts} {c.n_alerts === 1 ? "alert" : "alerts"}, risk {c.evidence.risk_score.toFixed(3)}</small>
                {truth && <small>{c.truth.true_group ? `${pct(c.truth.purity)} of alerts in one real network` : "False alarm"}</small>}
              </button>
            ))}
          </nav>
          <Case key={cur.evidence.case_id} c={cur} showTruth={truth} />
        </div></section>
      )}
      <section className="band tint">
        <h2>How good are the cases and explanations?</h2>
        <dl className="facts">
          <Fact name="Alerts in one real network, for cases with three or more">{pct(explain.mean_purity_multi)}</Fact>
          <Fact name="Pattern named correctly, when most alerts are real">{pct(explain.typology_match_accuracy_multi)}</Fact>
          <Fact name="Facts in drafts backed by evidence">{pct(explain.grounded_share)}</Fact>
        </dl>
        <p>The explainer picks ten payments behind each alert. Their overlap with the true network scores {f3(x.explainer)}, where 1 is best. Taking the ten most recent linked payments scores {f3(x.recent)}, and ten at random score {f3(x.random)}.{x.explainer < x.recent && " The explainer does not yet beat the simple method, which is an open problem for Objective 4."}</p>
      </section>
    </>
  );
}
