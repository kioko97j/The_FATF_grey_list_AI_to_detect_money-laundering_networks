export const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
export const sd = (v) => (v.length < 2 ? null : Math.sqrt(v.reduce((a, b) => a + (b - mean(v)) ** 2, 0) / (v.length - 1)));
export const f3 = (v) => (v == null ? "n/a" : v.toFixed(3));
export const pct = (v) => (v == null ? "n/a" : `${Math.round(v * 100)}%`);
export const num = (v) => v.toLocaleString("en-KE");
export const kes = (v) => `KES ${num(Math.round(v))}`;
export const words = (s) => s.replaceAll("_", " ");

export const METRICS = {
  pr_auc: ["PR-AUC", "Ranking quality for rare events. 1 is perfect; random guessing scores about 0.01 here."],
  f1: ["F1", "Balance of precision and recall at the threshold chosen on the validation period."],
  precision: ["Precision", "Of the payments flagged, the share that were laundering."],
  recall: ["Recall", "Of the laundering payments, the share that were flagged."],
  network_recall: ["Networks found", "Share of laundering networks with at least one flagged payment."],
  precision_at_budget: ["Precision at 20 alerts a day", "Share of true alerts when officers can review only 20 a day."],
  account_pr_auc: ["Account PR-AUC", "Ranking quality for accounts instead of single payments."],
};

/** {name: [run, run]} to rows for a bar chart, with one value per training run. */
export const toRows = (res, metric, hi = []) =>
  Object.entries(res)
    .map(([name, runs]) => ({ name, values: runs.map((r) => r[metric]).filter((v) => v != null), hi: hi.includes(name) }))
    .filter((r) => r.values.length);

/** Lay a case out left to right: an account sits one column after the account that first paid it. */
export function layout(accounts, txs, width) {
  const depth = new Map();
  for (const t of [...txs].sort((a, b) => a.time.localeCompare(b.time))) {
    if (!depth.has(t.from)) depth.set(t.from, depth.has(t.to) ? depth.get(t.to) - 1 : 0); // a late funder sits left of the account it pays
    if (!depth.has(t.to)) depth.set(t.to, depth.get(t.from) + 1);
  }
  const cols = [], first = Math.min(0, ...depth.values());
  for (const a of accounts) (cols[(depth.get(a.id) ?? 0) - first] ??= []).push(a);
  const used = cols.filter(Boolean);
  const height = Math.max(240, Math.max(...used.map((c) => c.length), 1) * 26 + 40);
  const pos = new Map();
  used.forEach((c, i) =>
    c.forEach((a, j) =>
      pos.set(a.id, {
        x: used.length < 2 ? width / 2 : 20 + (i * (width - 110)) / (used.length - 1),
        y: 20 + ((j + 0.5) * (height - 40)) / c.length,
      })));
  return { pos, height };
}
