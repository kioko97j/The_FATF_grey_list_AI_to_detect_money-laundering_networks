"""Export results for the React app:   python -m src.utils.export_web small_hi

Writes frontend/public/data/{results,cases}.json. Run it again whenever results change, then reload the page.
Case files contain account-level data. With simulated data that is harmless; with partner data never host them.
"""
import datetime as dt, json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def clean(o):
    """NaN is not valid JSON."""
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list): return [clean(v) for v in o]
    return None if isinstance(o, float) and o != o else o


def export(name, out=ROOT / "frontend/public/data"):
    R, D = ROOT / "results" / name, ROOT / "data/simulated" / name; rd = lambda p: json.loads(p.read_text()) if p.exists() else None
    fed = rd(R / "federated.json") or {}
    res = dict(dataset=name, exported=dt.datetime.now().isoformat(timespec="minutes"), calibration=rd(D / "calibration.json"), baselines=rd(R / "baselines.json") or {}, gnn=rd(R / "gnn.json") or {},
               ablation=rd(R / "ablation.json") or {}, clients=fed.get("clients"), federated={k: v for k, v in fed.items() if k != "clients"}, explain=rd(R / "explain.json"))
    cases = []
    if (R / "cases.parquet").exists():
        for r in pd.read_parquet(R / "cases.parquet").to_dict("records"):
            truth = {k: r[k] for k in ("true_group", "true_pattern", "purity", "coverage")}
            cases.append(dict(evidence=rd(R / "cases" / f"{r['case_id']}.json"), draft=(R / "cases" / f"{r['case_id']}.txt").read_text(encoding="utf-8"), n_alerts=int(r["n_alerts"]), truth=truth))
    out.mkdir(parents=True, exist_ok=True)
    for f, o in (("results", res), ("cases", cases)): (out / f"{f}.json").write_text(json.dumps(clean(o), allow_nan=False), encoding="utf-8")
    print(f"exported {name}: {len(res['gnn'])} GNNs, {len(res['ablation'])} ablations, {len(cases)} cases")


if __name__ == "__main__": export(sys.argv[1] if len(sys.argv) > 1 else "small_hi")
