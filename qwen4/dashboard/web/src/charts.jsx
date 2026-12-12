// Two hand-drawn SVG charts, no chart library:
//   BarChart   one value per config, horizontal bars (config names are long), value labels at the bar end
//   LineChart  one live series over time, with a crosshair tooltip
// Both use a single series color, so no legend: the bar labels and the chart title carry identity.
// All text goes in as React children (escaped), never as HTML.
import { useRef, useState } from "react";
import { fmt, num } from "./metrics.js";

const BAR_H = 22;
const GAP = 8;
const LABEL_W = 120;
const VALUE_W = 64;

/**
 * Horizontal bars, one per row.
 * @param {{rows: {label: string, value: number|null, detail?: string}[], digits: number, unit: string}} props
 */
export function BarChart({ rows, digits, unit }) {
  const [hover, setHover] = useState(null);
  const width = 640;
  const plotW = width - LABEL_W - VALUE_W;
  const max = Math.max(0, ...rows.map((r) => num(r.value) ?? 0)) || 1;
  const height = rows.length * (BAR_H + GAP) + GAP;
  const barW = (value) => (num(value) === null ? 0 : Math.max(2, (num(value) / max) * plotW));
  return (
    <div className="chart">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="bar chart" className="bars">
        <line x1={LABEL_W} x2={LABEL_W} y1={0} y2={height} className="axis" />
        {rows.map((r, i) => {
          const y = GAP + i * (BAR_H + GAP);
          const v = num(r.value);
          const w = barW(v);
          const on = hover === i;
          return (
            <g
              key={r.label}
              tabIndex={0}
              onPointerEnter={() => setHover(i)}
              onPointerLeave={() => setHover(null)}
              onFocus={() => setHover(i)}
              onBlur={() => setHover(null)}
            >
              <rect x={0} y={y - GAP / 2} width={width} height={BAR_H + GAP} className="hit" />
              <text x={LABEL_W - 8} y={y + BAR_H / 2} className="label" textAnchor="end" dominantBaseline="central">
                {r.label}
              </text>
              {v !== null && (
                <path
                  d={`M${LABEL_W},${y} h${w - 4} a4,4 0 0 1 4,4 v${BAR_H - 8} a4,4 0 0 1 -4,4 h${-(w - 4)} z`}
                  className={on ? "bar on" : "bar"}
                />
              )}
              <text x={LABEL_W + w + 6} y={y + BAR_H / 2} className="value" dominantBaseline="central">
                {v === null ? "no data" : fmt(v, digits)}
              </text>
            </g>
          );
        })}
      </svg>
      {hover !== null && rows[hover] && (
        <div
          className="tip"
          style={{
            // percentages of the drawing, so the tip stays on its bar at any width
            top: `${((GAP + hover * (BAR_H + GAP) + BAR_H / 2) / height) * 100}%`,
            left: `${((LABEL_W + barW(rows[hover].value) + VALUE_W) / width) * 100}%`,
            transform: "translateY(-50%)",
          }}
        >
          <strong>
            {fmt(rows[hover].value, digits)} {unit}
          </strong>
          <span>{rows[hover].label}</span>
          {rows[hover].detail && <span className="muted">{rows[hover].detail}</span>}
        </div>
      )}
    </div>
  );
}

/**
 * One series over time, with min and max on the y axis and a crosshair.
 * @param {{points: {t: number, v: number|null}[], title: string, unit: string, digits: number, max?: number}} props
 */
export function LineChart({ points, title, unit, digits, max: fixedMax }) {
  const ref = useRef(null);
  const [hover, setHover] = useState(null);
  const width = 300;
  const height = 90;
  const pad = { l: 34, r: 6, t: 6, b: 16 };
  const pts = points.filter((p) => num(p.v) !== null);
  const last = pts.length ? pts[pts.length - 1].v : null;
  const header = (
    <div className="line-head">
      <span className="muted">{title}</span>
      <strong>
        {fmt(last, digits)} {unit}
      </strong>
    </div>
  );
  if (pts.length < 2) {
    return (
      <div className="chart small">
        {header}
        <div className="empty">no live readings</div>
      </div>
    );
  }
  const t0 = pts[0].t;
  const t1 = pts[pts.length - 1].t;
  const lo = Math.min(0, ...pts.map((p) => p.v));
  const hi = fixedMax ?? (Math.max(...pts.map((p) => p.v)) * 1.1 || 1);
  const x = (t) => pad.l + ((t - t0) / (t1 - t0 || 1)) * (width - pad.l - pad.r);
  const y = (v) => pad.t + (1 - (v - lo) / (hi - lo || 1)) * (height - pad.t - pad.b);
  const d = pts.map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)},${y(p.v).toFixed(1)}`).join("");
  const onMove = (e) => {
    const box = ref.current.getBoundingClientRect();
    const t = t0 + (((e.clientX - box.left) / box.width) * width - pad.l) / (width - pad.l - pad.r) * (t1 - t0);
    let best = 0;
    for (let i = 1; i < pts.length; i++) if (Math.abs(pts[i].t - t) < Math.abs(pts[best].t - t)) best = i;
    setHover(best);
  };
  const h = hover !== null ? pts[hover] : null;
  return (
    <div className="chart small">
      {header}
      <svg
        ref={ref}
        viewBox={`0 0 ${width} ${height}`}
        className="line"
        role="img"
        aria-label={`${title}, last ${fmt(last, digits)} ${unit}`}
        onPointerMove={onMove}
        onPointerLeave={() => setHover(null)}
      >
        <line x1={pad.l} x2={width - pad.r} y1={y(hi)} y2={y(hi)} className="grid" />
        <line x1={pad.l} x2={width - pad.r} y1={y(lo)} y2={y(lo)} className="axis" />
        <text x={pad.l - 4} y={y(hi)} className="tick" textAnchor="end" dominantBaseline="central">
          {fmt(hi, 0)}
        </text>
        <text x={pad.l - 4} y={y(lo)} className="tick" textAnchor="end" dominantBaseline="central">
          {fmt(lo, 0)}
        </text>
        <text x={width - pad.r} y={height - 2} className="tick" textAnchor="end">
          last {Math.round((t1 - t0) / 60)} min
        </text>
        <path d={d} className="series" />
        {h && (
          <>
            <line x1={x(h.t)} x2={x(h.t)} y1={pad.t} y2={height - pad.b} className="cross" />
            <circle cx={x(h.t)} cy={y(h.v)} r={4} className="dot" />
          </>
        )}
      </svg>
      {h && (
        <div className="tip inline">
          <strong>
            {fmt(h.v, digits)} {unit}
          </strong>
          <span className="muted">{Math.round(t1 - h.t)} s ago</span>
        </div>
      )}
    </div>
  );
}
