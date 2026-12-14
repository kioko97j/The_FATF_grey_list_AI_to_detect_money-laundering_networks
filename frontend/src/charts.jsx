import { useEffect, useRef, useState } from "react";
import { f3, mean, pct, sd } from "./lib.js";

export function useWidth() {
  const ref = useRef(null);
  const [w, set] = useState(640);
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => set(Math.max(280, e.contentRect.width)));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

/** Horizontal bars with one dot per training run. Every value is printed, so nothing depends on hovering. */
export function Bars({ rows, max = 1, fmt = f3, label }) {
  const x = (v) => `${Math.min((100 * v) / max, 100)}%`;
  return (
    <div className="bars" role="table" aria-label={label}>
      {rows.map((r) => {
        const s = sd(r.values);
        return (
          <div className={"bar" + (r.hi ? " hi" : "")} role="row" key={r.name} title={`${r.name}: ${r.values.map(fmt).join(", ")}`}>
            <span className="bar-name" role="rowheader">{r.name}</span>
            <span className="track" aria-hidden="true">
              <i style={{ width: x(mean(r.values)) }} />
              {r.values.length > 1 && r.values.map((v, i) => <b key={i} style={{ left: x(v) }} />)}
            </span>
            <span className="bar-val" role="cell">{fmt(mean(r.values))}{s != null && <small> ± {f3(s)}</small>}</span>
          </div>
        );
      })}
    </div>
  );
}

const RAMP = ["#e3eff0", "#b7d6d8", "#7fb4b8", "#3f8b91", "#0b5d63"];

export function Heat({ rows, cols }) {
  return (
    <div className="scroll">
      <table className="heat">
        <thead><tr><th>Model</th>{cols.map((c) => <th key={c}>{c.replaceAll("_", " ")}</th>)}</tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name}>
              <th>{r.name}</th>
              {cols.map((c) => {
                const v = r.v[c] ?? 0, k = Math.min(4, Math.floor(v * 5));
                return <td key={c} style={{ background: RAMP[k], color: k > 3 ? "#fff" : "#14161a" }}>{pct(v)}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Line chart with a crosshair that snaps to the nearest round and reads out every series. */
export function Lines({ series }) {
  const [ref, w] = useWidth();
  const [at, setAt] = useState(null);
  const H = 280, L = 40, R = 90, T = 14, B = 34, n = Math.max(...series.map((s) => s.v.length));
  const x = (i) => L + (i * (w - L - R)) / Math.max(n - 1, 1), y = (v) => T + (1 - v) * (H - T - B);
  const move = (e) => {
    const b = e.currentTarget.getBoundingClientRect();
    setAt(Math.max(0, Math.min(n - 1, Math.round(((e.clientX - b.left - L) / (w - L - R)) * (n - 1)))));
  };
  const ends = series.map((s) => ({ ...s, ly: y(s.v.at(-1)) })).sort((a, b) => a.ly - b.ly);
  ends.forEach((s, i) => { if (i && s.ly - ends[i - 1].ly < 18) s.ly = ends[i - 1].ly + 18; });
  return (
    <div ref={ref} className="lines">
      <svg width={w} height={H} role="img" aria-label={series.map((s) => `${s.name} ends at ${f3(s.v.at(-1))}`).join("; ")} onPointerMove={move} onPointerLeave={() => setAt(null)}>
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}><line x1={L} x2={w - R} y1={y(v)} y2={y(v)} className={v ? "grid" : "base"} /><text x={L - 8} y={y(v) + 4} textAnchor="end">{v}</text></g>
        ))}
        {Array.from({ length: n }, (_, i) => (i % 2 === 0 ? <text key={i} x={x(i)} y={H - 12} textAnchor="middle">{i + 1}</text> : null))}
        {at != null && <line x1={x(at)} x2={x(at)} y1={T} y2={H - B} className="cross" />}
        {series.map((s) => (
          <g key={s.name}>
            <polyline points={s.v.map((v, i) => `${x(i)},${y(v)}`).join(" ")} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" />
            {at != null && s.v[at] != null && <circle cx={x(at)} cy={y(s.v[at])} r="4.5" fill={s.color} className="dot" />}
          </g>
        ))}
        {ends.map((s) => (
          <g key={s.name}><line x1={w - R + 6} x2={w - R + 20} y1={s.ly} y2={s.ly} stroke={s.color} strokeWidth="2" /><text x={w - R + 26} y={s.ly + 4} className="ink">{s.name}</text></g>
        ))}
      </svg>
      <p className="readout">
        {at == null ? "Horizontal axis: training round. Point at the chart to read values." : <>Round {at + 1}: {series.map((s) => <span key={s.name}><b>{f3(s.v[at])}</b> {s.name}</span>)}</>}
      </p>
    </div>
  );
}
