"""Turn result JSON files into thesis tables (CSV + Markdown) and figures."""
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID, BASE, BLUE, GREY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.edgecolor": BASE, "figure.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight"})
COLS = ["pr_auc", "f1", "precision", "recall", "precision_at_budget", "recall_at_budget", "recall_at_fpr_0.1pct", "network_recall", "median_detection_delay_h", "account_pr_auc"]


def table(res):
    rows = []
    for n, runs in res.items():
        if not isinstance(runs, list): continue
        r = dict(model=n, seeds=len(runs))
        for c in COLS:
            v = np.array([x[c] for x in runs], float); r[c], r[c + "_sd"] = np.nanmean(v), (np.nanstd(v, ddof=1) if len(v) > 1 else np.nan)
        for c in ("epsilon", "megabytes"):
            if runs[0].get(c) is not None: r[c] = runs[0][c]
        rows.append(r)
    return pd.DataFrame(rows)


def md(t):
    f = lambda r, c: f"{r[c]:.3f}" + (f" ± {r[c + '_sd']:.3f}" if r[c + "_sd"] == r[c + "_sd"] else "")
    h = {"pr_auc": "PR-AUC", "f1": "F1", "precision": "Precision", "recall": "Recall", "network_recall": "Networks found", "account_pr_auc": "Account PR-AUC"}
    L = ["| Model | Seeds | " + " | ".join(h.values()) + " |", "|---|---|" + "---|" * len(h)]
    return "\n".join(L + [f"| {r['model']} | {r['seeds']} | " + " | ".join(f(r, c) for c in h) + " |" for _, r in t.iterrows()])


def bars(res, title, path, hi=(), xlabel="PR-AUC on the test period"):
    it = [(n, [x["pr_auc"] for x in r]) for n, r in res.items() if isinstance(r, list)]
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(it) + 1.1)); y = np.arange(len(it))[::-1]
    for yi, (n, v) in zip(y, it):
        ax.barh(yi, np.mean(v), height=0.55, color=BLUE if n in hi else GREY, zorder=2)
        if len(v) > 1: ax.scatter(v, [yi] * len(v), s=14, color=INK, edgecolor="white", linewidth=0.8, zorder=3)
        ax.text(max(v) + 0.015, yi, f"{np.mean(v):.3f}", va="center", color=INK)
    ax.set_yticks(y, [n for n, _ in it]); ax.set_xlim(0, min(max(max(v) for _, v in it) * 1.15, 1.08)); ax.set_xlabel(xlabel + " (dots: individual seeds)")
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0); ax.tick_params(length=0); [ax.spines[s].set_visible(False) for s in ("top", "right", "bottom")]
    ax.set_title(title, loc="left", fontsize=11, fontweight="semibold"); fig.savefig(path); plt.close(fig)


def heat(res, path):
    t = pd.DataFrame({n: pd.DataFrame([x["recall_by_pattern"] for x in r]).mean() for n, r in res.items()}).T
    t.columns = [c.replace("_", " ") for c in t.columns]
    fig, ax = plt.subplots(figsize=(8.4, 0.42 * len(t) + 1.6)); ax.imshow(t, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]): ax.text(j, i, f"{t.iat[i, j]:.2f}", ha="center", va="center", color="white" if t.iat[i, j] > 0.5 else INK)
    ax.set_xticks(range(t.shape[1]), t.columns, rotation=25, ha="right"); ax.set_yticks(range(len(t)), t.index); ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, t.shape[1]), minor=True); ax.set_yticks(np.arange(-.5, len(t)), minor=True); ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    [s.set_visible(False) for s in ax.spines.values()]; ax.set_title("Share of laundering transactions caught, by pattern", loc="left", fontsize=11, fontweight="semibold"); fig.savefig(path); plt.close(fig)


def make(out, data):
    rd = lambda n: json.loads((out / n).read_text()) if (out / n).exists() else {}
    F = out / "figures"; F.mkdir(exist_ok=True); main = {**rd("baselines.json"), **rd("gnn.json")}; abl, fed, doc = rd("ablation.json"), rd("federated.json"), [f"# Results: {out.name}", "", "All data is simulated. Thresholds were chosen on the validation period.", ""]
    ours = ("MuleGNN", "MuleGNN-hybrid")
    if main:
        t = table(main); t.to_csv(out / "table_main.csv", index=False); doc += ["## Main comparison", "", md(t), ""]
        bars(main, "Detection quality by model", F / "main_pr_auc.png", ours); heat(main, F / "recall_by_pattern.png")
    if abl:
        abl = {"MuleGNN (full)": main["MuleGNN"], **abl}; t = table(abl); t.to_csv(out / "table_ablation.csv", index=False); doc += ["## Ablation", "", md(t), ""]
        bars(abl, "Removing one component at a time", F / "ablation.png", ("MuleGNN (full)",))
    if fed:
        f = {k: v for k, v in fed.items() if k != "clients"}; f["Pooled data (upper bound)"] = main["MuleGNN-hybrid"]; t = table(f); t.to_csv(out / "table_federated.csv", index=False); doc += ["## Federated learning", "", md(t), ""]
        bars(f, "Local, federated and pooled training", F / "federated.png", ("Federated (FedAvg)", "Federated (FedProx)"))
    e = rd("explain.json")
    if e: doc += ["## Cases and explanations", "", "```json", json.dumps({k: v for k, v in e.items() if k != "false_alert_rate_by_group"}, indent=1), "```", ""]
    (out / "RESULTS.md").write_text("\n".join(doc), encoding="utf-8"); print("\n".join(doc))
