import { useEffect, useState } from "react";
import Cases from "./Cases.jsx";
import { Bars, Heat, Lines } from "./charts.jsx";
import { f3, mean, METRICS, num, pct, toRows, words } from "./lib.js";

const OURS = ["MuleGNN", "MuleGNN-hybrid"];
const TABS = { overview: "Overview", models: "Models", federated: "Federated", cases: "Cases" };
const CHECKS = { cico_value_per_active_customer_month_kes: "Agent cash per active customer per month (KES)", customers_per_agent: "Customers per agent" };
const PARTS = {
  "- reverse": "Without reverse messages", "- ego": "Without ego IDs", "- port": "Without port numbers", "- edge_update": "Without edge updates",
  "- node_types": "Without account types", "- cross_inst": "Without institution links", "- temporal": "Without time encoding", "- multitask": "Without account head",
};
const avg = (runs, k) => mean(runs.map((r) => r[k] ?? 0));
const tabNow = () => (location.hash.slice(2) in TABS ? location.hash.slice(2) : "overview");

/** Says plainly when results rest on too few training runs. */
function Runs({ of }) {
  const n = Math.min(...Object.values(of).map((r) => r.length));
  return n < 3 ? <p className="note"><b>Preliminary.</b> Some results here come from only {n} training {n === 1 ? "run" : "runs"}, so small differences may be chance.</p> : null;
}

function Overview({ d }) {
  const ours = d.gnn.MuleGNN, rules = d.baselines["Rules (any fires)"], c = d.calibration;
  return (
    <>
      <section className="band">
        <h1>{ours ? `MuleGNN flags ${pct(avg(ours, "recall"))} of laundering payments, and ${pct(avg(ours, "precision"))} of its alerts are right` : "Model results"}</h1>
        {rules && <p className="lead">Fixed rules like those many institutions use flag {pct(avg(rules, "recall"))}, and only {pct(avg(rules, "precision"))} of their alerts are right. All figures come from simulated Kenyan transactions, not real customers.</p>}
        <div className="split">
          <div>
            <h2>Detection quality (PR-AUC)</h2>
            <Bars rows={toRows({ ...d.baselines, ...d.gnn }, "pr_auc", OURS)} label="PR-AUC by model" />
            <p className="hint">{METRICS.pr_auc[1]} Dots show separate training runs. The proposed model is in teal.</p>
          </div>
          <dl className="column">
            {ours && <div><dt>Laundering networks with at least one alert</dt><dd>{pct(avg(ours, "network_recall"))}</dd></div>}
            {d.explain && <div><dt>Cases built for review</dt><dd>{d.explain.cases}</dd></div>}
            {c && <div><dt>Simulated payments</dt><dd>{num(c.untargeted.transactions)}</dd></div>}
            {c && <div><dt>Share that is laundering</dt><dd>{(c.untargeted.laundering_rate * 100).toFixed(1)}%</dd></div>}
          </dl>
        </div>
        {ours && <Runs of={d.gnn} />}
      </section>
      {c && (
        <section className="band tint">
          <h2>Is the simulation realistic?</h2>
          <div className="scroll"><table>
            <thead><tr><th>Check</th><th className="num">Simulated</th><th className="num">Published</th><th>Source</th></tr></thead>
            <tbody>{Object.entries(c.targets).map(([k, v]) => <tr key={k}><td>{CHECKS[k] ?? words(k)}</td><td className="num">{num(v.simulated)}</td><td className="num">{num(v.published)}</td><td>{v.source}</td></tr>)}</tbody>
          </table></div>
          <p>Small simulations keep extra agents so that every county has some. Laundering patterns, incomes and activity rates are still assumptions until checked against FinAccess data and officer interviews. Expect lower scores on real transactions.</p>
        </section>
      )}
    </>
  );
}

function Models({ d }) {
  const [m, setM] = useState("pr_auc");
  const all = { ...d.baselines, ...d.gnn }, cols = Object.keys(Object.values(all)[0][0].recall_by_pattern);
  const heat = Object.entries(all).map(([name, runs]) => ({ name, v: Object.fromEntries(cols.map((c) => [c, avg(runs.map((r) => r.recall_by_pattern), c)])) }));
  const parts = Object.fromEntries(Object.entries(d.ablation).map(([k, v]) => [PARTS[k] ?? k, v]));
  return (
    <>
      <section className="band">
        <h1>How the models compare</h1>
        <div className="filters">
          <label>Measure<select id="metric" value={m} onChange={(e) => setM(e.target.value)}>{Object.entries(METRICS).map(([k, [n]]) => <option key={k} value={k}>{n}</option>)}</select></label>
          <p>{METRICS[m][1]}</p>
        </div>
        <Bars rows={toRows(all, m, OURS)} label={METRICS[m][0]} />
        <Runs of={all} />
      </section>
      <section className="band tint"><h2>Laundering payments caught, by pattern</h2><Heat rows={heat} cols={cols} /></section>
      {Object.keys(parts).length > 0 && d.gnn.MuleGNN && (
        <section className="band">
          <h2>What each part of MuleGNN contributes</h2>
          <p>{METRICS[m][0]} after removing one part at a time. The bigger the drop, the more that part matters.</p>
          <Bars rows={toRows({ "Full model": d.gnn.MuleGNN, ...parts }, m, ["Full model"])} label="Ablation" />
          <Runs of={d.ablation} />
        </section>
      )}
    </>
  );
}

function Federated({ d }) {
  const F = d.federated, lo = F["Local only"], fa = F["Federated (FedAvg)"], fp = F["Federated (FedProx)"], pooled = d.gnn["MuleGNN-hybrid"];
  if (!lo || !fa || !pooled) return <section className="band"><h1>Federated results are not ready</h1><p>Run <code>python run.py federated</code>, export again, then reload.</p></section>;
  const dp = Object.entries(F).filter(([k]) => k.includes("DP")), base = avg(lo, "pr_auc");
  const gain = (avg(fa, "pr_auc") - base) / (avg(pooled, "pr_auc") - base);
  const by = (runs, i) => avg(runs.map((r) => r.by_institution), i);
  const shown = { "Each institution alone": lo, "Federated (FedAvg)": fa, ...(fp && { "Federated (FedProx)": fp }), "All data pooled": pooled };
  return (
    <>
      <section className="band">
        <h1>{gain > 0 ? `Sharing model updates closes ${pct(gain)} of the gap to pooled data` : "Sharing model updates does not yet beat training alone"}</h1>
        <p className="lead">{Object.keys(d.clients).length} simulated institutions train together without exchanging customer records. The measure is PR-AUC on the test period.</p>
        <Bars rows={toRows(shown, "pr_auc", ["Federated (FedAvg)", "Federated (FedProx)"])} label="Federated comparison, PR-AUC" />
        <Runs of={shown} />
      </section>
      <section className="band tint">
        <h2>Progress by training round</h2>
        <p>PR-AUC on the validation period, first run.</p>
        <Lines series={[{ name: "FedAvg", v: fa[0].history, color: "var(--k1)" }, ...(fp ? [{ name: "FedProx", v: fp[0].history, color: "var(--k2)" }] : [])]} />
      </section>
      <section className="band">
        <h2>Who gains from joining?</h2>
        <div className="scroll"><table>
          <thead><tr><th>Institution</th><th className="num">Training payments</th><th className="num">PR-AUC alone</th><th className="num">PR-AUC federated</th><th className="num">Change</th></tr></thead>
          <tbody>{Object.keys(fa[0].by_institution).map((i) => {
            const a = by(lo, i), b = by(fa, i);
            return <tr key={i}><td>{words(i)}</td><td className="num">{num(d.clients[i].train_tx)}</td><td className="num">{f3(a)}</td><td className="num">{f3(b)}</td><td className="num">{b >= a ? "+" : "−"}{f3(Math.abs(b - a))}</td></tr>;
          })}</tbody>
        </table></div>
        <p className="hint">Institutions with fewer than five laundering payments in the test period are left out.</p>
      </section>
      {dp.length > 0 && (
        <section className="band tint">
          <h2>The cost of privacy noise</h2>
          <p>A smaller ε means stronger privacy, and useful guarantees are usually below 10. This noise hides a whole institution's update, not one customer.</p>
          <Bars rows={dp.map(([, r]) => ({ name: r[0].epsilon == null ? "Clipping only, no noise" : `ε ≈ ${num(Math.round(r[0].epsilon))}`, values: r.map((v) => v.pr_auc) }))} label="PR-AUC by privacy level" />
          <Runs of={Object.fromEntries(dp)} />
        </section>
      )}
    </>
  );
}

export default function App() {
  const [tab, setTab] = useState(tabNow), [data, setData] = useState(null), [failed, setFailed] = useState(false);
  useEffect(() => {
    const h = () => { setTab(tabNow()); scrollTo(0, 0); };
    addEventListener("hashchange", h);
    return () => removeEventListener("hashchange", h);
  }, []);
  useEffect(() => {
    const get = async (f) => (await fetch(`./data/${f}.json`, { cache: "no-store" })).json();
    Promise.all([get("results"), get("cases")]).then(([d, cases]) => setData({ d, cases }), () => setFailed(true));
  }, []);
  let view = <section className="band"><p>Loading results…</p></section>;
  if (failed) view = <section className="band"><h1>Results could not be loaded</h1><p>From the project folder run <code>python -m src.utils.export_web small_hi</code>, then reload this page.</p></section>;
  else if (data) {
    const { d, cases } = data;
    view = tab === "models" ? <Models d={d} /> : tab === "federated" ? <Federated d={d} /> : tab === "overview" ? <Overview d={d} />
      : cases.length && d.explain ? <Cases cases={cases} explain={d.explain} /> : <section className="band"><h1>No cases yet</h1><p>Run <code>python run.py explain</code>, then export again.</p></section>;
  }
  return (
    <>
      <header className="band">
        <strong>Mule network detection, Kenya</strong>
        <nav aria-label="Sections">{Object.entries(TABS).map(([k, n]) => <a key={k} href={`#/${k}`} aria-current={tab === k ? "page" : undefined}>{n}</a>)}</nav>
      </header>
      <main>{view}</main>
      {data && <footer className="band">Simulated data, dataset {data.d.dataset}. Exported {data.d.exported.replace("T", " at ")}.</footer>}
    </>
  );
}
