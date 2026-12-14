"""Run the pipeline one step at a time.

  python run.py simulate   --data small_hi            1. generate KenyaAMLSim data + calibration report
  python run.py baselines  --data small_hi            2. rules and XGBoost
  python run.py gnn        --data small_hi            3. standard GNNs, Multi-GNN, proposed model
  python run.py ablation   --data small_hi            4. remove one component at a time
  python run.py federated  --data small_hi            5. local vs federated vs pooled, FedProx, privacy
  python run.py explain    --data small_hi            6. alerts -> cases -> explanations -> draft STRs
  python run.py report     --data small_hi            7. tables and figures
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("step", choices=["simulate", "baselines", "gnn", "ablation", "federated", "explain", "report"])
ap.add_argument("--data", default="small_hi"); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--models", default="GIN,GAT,PNA,Multi-GNN,MuleGNN,MuleGNN-hybrid"); ap.add_argument("--rounds", type=int, default=12)
ap.add_argument("--cases", type=int, default=40); ap.add_argument("--llm", default="", help="Hugging Face model name, run locally")
a = ap.parse_args(); OUT = Path("results") / a.data; OUT.mkdir(parents=True, exist_ok=True)


def log(*x): print(*x, flush=True)
def dump(name, o): (OUT / name).write_text(json.dumps(o, indent=2))
def read(name): return json.loads((OUT / name).read_text()) if (OUT / name).exists() else {}


def load_data():
    from src.graph.features import time_split
    d = Path("data/simulated") / a.data; df, nodes = pd.read_parquet(d / "transactions.parquet"), pd.read_parquet(d / "nodes.parquet")
    tr, va, te = time_split(df.t); log(f"{len(df):,} transactions, {int(df.is_laundering.sum())} laundering; "
        f"positives train/val/test {[int(df.is_laundering[m].sum()) for m in (tr, va, te)]}")
    return df, nodes, tr, va, te


def score(df, nodes, va, te, pv, pt):
    from src.train.metrics import best_f1_threshold, evaluate
    thr = best_f1_threshold(df.is_laundering.to_numpy()[va], pv); m = evaluate(df[te].reset_index(drop=True), nodes, pt, thr); m["threshold"] = thr
    return m


def brief(n, m): log(f"{n:22s} PR-AUC {m['pr_auc']:.3f} F1 {m['f1']:.3f} P {m['precision']:.3f} R {m['recall']:.3f} net-recall {m['network_recall']:.2f} acct PR-AUC {m['account_pr_auc']:.3f}")


def simulate():
    from kenyaamlsim.sim import main; main(f"configs/{a.data}.yaml")


def baselines():
    from src.graph.features import raw_features, graph_features; from src.models.baselines import rule_scores, fit_xgb; from src.train.metrics import evaluate
    df, nodes, tr, va, te = load_data(); t = time.time(); R, G = raw_features(df, nodes), graph_features(df, nodes); log(f"features {time.time() - t:.1f}s")
    y, res = df.is_laundering.to_numpy(), {}; sc, hit = rule_scores(df, nodes, G)
    m = evaluate(df[te].reset_index(drop=True), nodes, sc[te], 1.0); m["rules"] = {k: dict(alerts=int(h[te].sum()), precision=float(y[te][h[te]].mean()) if h[te].any() else 0.0) for k, h in hit.items()}
    res["Rules (any fires)"] = [m]; brief("Rules", m)
    for n, X in (("XGBoost (transaction only)", R), ("XGBoost + graph features", pd.concat([R, G], axis=1))):
        res[n] = []
        for s in range(a.seeds):
            mod = fit_xgb(X, y, tr, va, s); m = score(df, nodes, va, te, mod.predict_proba(X[va])[:, 1], mod.predict_proba(X[te])[:, 1]); res[n].append(m); brief(n, m)
        if X.shape[1] > 30:
            imp = pd.Series(mod.feature_importances_, X.columns).sort_values(ascending=False).head(15); dump("xgb_importance.json", {k: float(v) for k, v in imp.items()})
            mod.save_model(OUT / "xgb_graph.json")
    dump("baselines.json", res)


def run_gnns(cfgs, fname, save_models):
    from src.graph.sampler import TxGraph; from src.train.train_gnn import train, predict; from src.models.gnn import save
    df, nodes, tr, va, te = load_data(); G = TxGraph(df, nodes); res = read(fname); iv, it = np.where(va)[0], np.where(te)[0]
    for s in range(a.seeds):
        for n, c in cfgs.items():
            if len(res.get(n, [])) > s: continue                      # resumable
            t = time.time(); mod, best = train(c, G, tr, va, seed=s, epochs=a.epochs, log=None); pv, pt = predict(mod, G, iv), predict(mod, G, it)
            m = score(df, nodes, va, te, pv, pt); m.update(val_pr_auc=float(best), seconds=time.time() - t, params=sum(p.numel() for p in mod.parameters()))
            res.setdefault(n, []).append(m); brief(f"{n} s{s} {m['seconds']:.0f}s", m); dump(fname, res)
            if save_models and s == 0: save(mod, m["threshold"], OUT / f"{n}.pt"); np.savez_compressed(OUT / f"scores_{n}.npz", val=pv, test=pt)


def gnn():
    from src.models.gnn import PRESETS; run_gnns({k: PRESETS[k] for k in a.models.split(",")}, "gnn.json", True)


def ablation():
    from src.models.gnn import ABLATIONS; run_gnns(ABLATIONS, "ablation.json", False)


def federated():
    from src.federated.fl import make_clients, local_only, federated as fed, collect; from src.federated.privacy import epsilon; from src.models.gnn import PRESETS
    df, nodes, tr, va, te = load_data(); y = df.is_laundering.to_numpy(); t1, t2 = df.t[va].min(), df.t[te].min(); res = read("federated.json"); cfg = PRESETS["MuleGNN-hybrid"]
    for s in range(a.seeds):
        cl = make_clients(df, nodes, t1, t2, cfg, s); init = cl[0].get_parameters()
        if s == 0: res["clients"] = {c.inst: dict(train_tx=len(c.tr), train_laundering=int(c.G.y[c.tr].sum()), test_tx=len(c.own_te), test_laundering=int(c.G.y[c.own_te].sum())) for c in cl}; log(json.dumps(res["clients"]))
        def rec(name, **kw):
            m = score(df, nodes, va, te, collect(cl, len(df), "val")[va], pt := collect(cl, len(df), "test")[te]); m.update(kw)
            ins = df.src_inst[te].to_numpy(); m["by_institution"] = {i: float(__import__("sklearn.metrics", fromlist=["x"]).average_precision_score(y[te][ins == i], pt[ins == i])) for i in sorted(set(ins)) if y[te][ins == i].sum() >= 5}
            res.setdefault(name, []).append(m); brief(f"{name} s{s}", m); dump("federated.json", res)
        jobs = [("Local only", None), ("Federated (FedAvg)", {}), ("Federated (FedProx)", dict(mu=0.01))]
        if s == 0: jobs += [(f"FedAvg + DP (noise {z})", dict(clip_norm=2.0, noise=z)) for z in (0.0, 0.05, 0.2, 1.0)]
        for name, kw in jobs:
            if len(res.get(name, [])) > s: continue
            if kw is None: local_only(cl, init, a.rounds, log); rec(name)
            else:
                h = fed(cl, init, a.rounds, seed=s, log=None, **kw); z = kw.get("noise"); e = epsilon(z, a.rounds) if z else None
                rec(name, **h, **({"epsilon": e} if z is not None else {}))


def explain():
    from src.graph.sampler import TxGraph; from src.models.gnn import load; from src.explain import explain as X, cases as C, str_writer as W; from src.train.train_gnn import predict
    df, nodes, tr, va, te = load_data(); G = TxGraph(df, nodes); mod, thr = load(OUT / "MuleGNN-hybrid.pt"); it = np.where(te)[0]
    p = np.full(len(df), -99.0); p[it] = predict(mod, G, it); al = it[p[it] >= thr]; cs = C.build_cases(df, nodes, al); cs.sort(key=lambda c: -p[c].max())
    prob = 1 / (1 + np.exp(-p)); grp = df.group.to_numpy(); log(f"{len(al)} alerts -> {len(cs)} cases"); rng = np.random.default_rng(0)
    llm = W.LocalLLM(a.llm) if a.llm else None; d = OUT / "cases"; d.mkdir(exist_ok=True); [f.unlink() for f in d.glob("CASE-*")]; rows, q, llm_log = [], [], []
    for n, c in enumerate(cs):
        e = int(c[int(np.argmax(p[c]))]); ids, w = X.explain_alert(mod, G, e) if n < a.cases else (np.zeros(0, int), np.zeros(0)); k = min(10, len(ids)); top = ids[:k]
        if n < a.cases and k and df.is_laundering[e] and (grp[ids] == grp[e]).any():
            same = grp[ids] == grp[e]; full = X.score_without(mod, G, e)
            rnd = rng.permutation(ids)[:k]; b = np.sort(ids)[::-1][:k]; best = min(k, same.sum())
            q.append(dict(explainer=same[:k].sum() / best, random=k * same.mean() / best, recent=(grp[b] == grp[e]).sum() / best,
                          fid_plus=full - X.score_without(mod, G, e, drop=top), fid_plus_random=full - X.score_without(mod, G, e, drop=rnd), fid_minus=full - X.score_without(mod, G, e, only=top)))
        extra = [int(i) for i, wi in zip(top, w) if wi >= 0.5 and df.amount[i] >= 1000 and C.linkable(nodes)[[df.src[i], df.dst[i]]].any()]
        cid = f"CASE-{n + 1:04d}"; ev = C.evidence_pack(cid, df, nodes, list(c) + extra, c, prob[c].max()); g = df.group[c]; tg = g[g != ""].mode()
        true = tg.iat[0] if len(tg) else ""; mine = (df.group == true) & te if true else None
        txt, who, gr, lg = W.draft_str(ev, llm if n < 8 else None); llm_log += [dict(case=cid, **x) for x in lg]
        (d / f"{cid}.json").write_text(json.dumps(ev, indent=1)); (d / f"{cid}.txt").write_text(txt, encoding="utf-8")
        rows.append(dict(case_id=cid, risk_score=ev["risk_score"], pattern=ev["matched_pattern"], n_alerts=len(c), n_transactions=len(ev["transactions"]), writer=who, grounded=gr,
                         true_group=true, true_pattern=df.pattern[df.group == true].iat[0] if true else "", purity=float((g == true).mean()) if true else 0.0,
                         coverage=float(np.isin(np.where(mine)[0], c).mean()) if true else 0.0))
    t = pd.DataFrame(rows); t.to_parquet(OUT / "cases.parquet"); r = t[(t.purity >= 0.5) & (t.n_alerts >= 3)]
    res = dict(alerts=len(al), cases=len(cs), cases_with_laundering=int((t.true_group != "").sum()), multi_alert_cases=int((t.n_alerts >= 3).sum()), mean_purity_multi=float(t[t.n_alerts >= 3].purity.mean()),
               mean_coverage_multi=float(r.coverage.mean()), typology_match_accuracy_multi=float((r.pattern == r.true_pattern).mean()), grounded_share=float(t.grounded.mean()),
               explanations_scored=len(q), explanation=pd.DataFrame(q).mean().round(4).to_dict() if q else {}, llm=a.llm, llm_attempts=len(llm_log), llm_passed=int((t.writer == "llm").sum()))
    al_te = np.isin(it, al); y = df.is_laundering.to_numpy()[it] == 1; cty, ab = nodes.county.to_numpy()[df.src[it]], nodes.age_band.to_numpy()[df.src[it]]
    res["false_alert_rate_by_group"] = {n: {g: round(float(al_te[(v == g) & ~y].mean()), 5) for g in sorted(set(v)) if g} for n, v in (("county", cty), ("age_band", ab))}
    dump("explain.json", res); (OUT / "llm_attempts.json").write_text(json.dumps(llm_log, indent=1)); log(json.dumps(res, indent=1))


def report():
    from src.utils.report import make; make(OUT, Path("data/simulated") / a.data)


if __name__ == "__main__": globals()[a.step]()
