// Hand-drawn SVG charts, no chart library:
//   LineChart       one live series over time, with a crosshair tooltip (single color, no legend)
//   SeriesChart     one line per config across a few x positions (concurrency or prompt size), colored by
//                   provider, with dash and marker by speculation mode, a legend that toggles lines, and
//                   a crosshair tooltip listing every line at that x
// All text goes in as React children (escaped), never as HTML.
import { useEffect, useRef, useState } from "react";
import { fmt, num } from "./metrics.js";

/**
 * One series over time, with min and max on the y axis and a crosshair.
 * @param {{points: {t: number, v: number|null}[], title: string, unit: string, digits: number, max?: number}} props
 */
export function LineChart({ points, title, unit, digits, max: fixedMax, span, gap = 10 }) {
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
  // A fixed span (seconds) ends at the newest point; without one, the x axis fits the points.
  const t1 = pts[pts.length - 1].t;
  const t0 = span ? t1 - span : pts[0].t;
  const lo = Math.min(0, ...pts.map((p) => p.v));
  const hi = fixedMax ?? (Math.max(...pts.map((p) => p.v)) * 1.1 || 1);
  const x = (t) => pad.l + ((t - t0) / (t1 - t0 || 1)) * (width - pad.l - pad.r);
  const y = (v) => pad.t + (1 - (v - lo) / (hi - lo || 1)) * (height - pad.t - pad.b);
  // Lift the pen where samples are more than `gap` seconds apart (a unit ended, servers swapped).
  const d = pts
    .map((p, i) => `${i && p.t - pts[i - 1].t <= gap ? "L" : "M"}${x(p.t).toFixed(1)},${y(p.v).toFixed(1)}`)
    .join("");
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

/** Marker shapes, centered on (0, 0), about 8 px across. */
const MARKERS = {
  circle: <circle r={4} />,
  square: <rect x={-3.6} y={-3.6} width={7.2} height={7.2} rx={1} />,
  triangle: <path d="M0,-4.8 L4.4,3.4 L-4.4,3.4 Z" />,
  diamond: <path d="M0,-5 L5,0 L0,5 L-5,0 Z" />,
};

/** A marker's fill and ring: solid with a surface ring, or hollow (surface fill, series-colored ring). */
function markerPaint(style, ring) {
  return style.hollow ? { fill: "var(--surface)", stroke: style.color, strokeWidth: 2 } : { fill: style.color, stroke: "var(--surface)", strokeWidth: ring };
}

/** A short key for a series: its stroke, dash and marker, as in the chart. */
function Key({ style }) {
  return (
    <svg width={28} height={12} viewBox="0 0 28 12" className="key" aria-hidden="true">
      <line x1={1} x2={27} y1={6} y2={6} stroke={style.color} strokeWidth={2} strokeDasharray={style.dash} />
      <g transform="translate(14,6)" {...markerPaint(style, 1.5)}>
        {MARKERS[style.marker]}
      </g>
    </svg>
  );
}

/** "Nice" axis maximum and step, for about 4 gridlines. */
function niceScale(max) {
  if (!(max > 0)) return { top: 1, step: 0.25 };
  const raw = max / 4;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  return { top: Math.ceil(max / step) * step, step };
}

/**
 * One line per series across categorical x positions.
 * @param {{
 *   xs: {key: string, label: string, value: number}[],   value places the point on a linear x scale
 *   series: {name: string, style: {color: string, dash: string, marker: string, hollow?: boolean}, points: Object<string, {v: number|null, detail?: string}>}[],
 *   xTitle: string, unit: string, digits: number,
 * }} props
 */
export function SeriesChart({ xs, series, xTitle, unit, digits }) {
  const ref = useRef(null);
  const [hover, setHover] = useState(null);
  const [hidden, setHidden] = useState(() => new Set());
  // Draw at the card's real width, so the chart fills it and text stays at its CSS size.
  const box = useRef(null);
  const [width, setWidth] = useState(900);
  useEffect(() => {
    const el = box.current;
    if (!el) return undefined;
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(320, Math.round(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const height = Math.round(Math.min(380, Math.max(240, width * 0.36)));
  const pad = { l: 56, r: 20, t: 12, b: 42 };
  const shown = series.filter((s) => !hidden.has(s.name));
  const vals = shown.flatMap((s) => xs.map((x) => num(s.points[x.key]?.v))).filter((v) => v !== null);
  const { top, step } = niceScale(Math.max(0, ...vals));
  // Linear in the real value (concurrency, or prompt size in K), so gaps between points are to scale.
  const x0 = Math.min(...xs.map((x) => x.value));
  const x1 = Math.max(...xs.map((x) => x.value));
  const xAt = (i) => pad.l + (x1 > x0 ? (xs[i].value - x0) / (x1 - x0) : 0.5) * (width - pad.l - pad.r);
  const yAt = (v) => pad.t + (1 - v / top) * (height - pad.t - pad.b);
  const ticks = [];
  for (let v = 0; v <= top + step / 2; v += step) ticks.push(v);

  const path = (s) => {
    let d = "";
    let pen = false;
    xs.forEach((x, i) => {
      const v = num(s.points[x.key]?.v);
      if (v === null) {
        pen = false;
        return;
      }
      d += `${pen ? "L" : "M"}${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  };
  const onMove = (e) => {
    const box = ref.current.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * width;
    let best = 0;
    xs.forEach((_, i) => {
      if (Math.abs(xAt(i) - px) < Math.abs(xAt(best) - px)) best = i;
    });
    setHover(best);
  };
  const toggle = (name) =>
    setHidden((h) => {
      const n = new Set(h);
      n.has(name) ? n.delete(name) : n.add(name);
      return n;
    });
  const hx = hover !== null ? xs[hover] : null;
  const rows = hx
    ? shown
        .map((s) => ({ s, p: s.points[hx.key] }))
        .filter((r) => num(r.p?.v) !== null)
        .sort((a, b) => b.p.v - a.p.v)
    : [];

  return (
    <div className="chart series-chart" ref={box}>
      <div className="legend" role="group" aria-label="lines (click to hide or show)">
        {series.map((s) => (
          <button
            key={s.name}
            className={hidden.has(s.name) ? "legend-item off" : "legend-item"}
            onClick={() => toggle(s.name)}
            aria-pressed={!hidden.has(s.name)}
            title={hidden.has(s.name) ? "show this line" : "hide this line"}
          >
            <Key style={s.style} />
            {s.name}
          </button>
        ))}
      </div>
      <svg
        ref={ref}
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`line chart by ${xTitle}`}
        onPointerMove={onMove}
        onPointerLeave={() => setHover(null)}
      >
        {ticks.map((v) => (
          <g key={v}>
            <line x1={pad.l} x2={width - pad.r} y1={yAt(v)} y2={yAt(v)} className={v === 0 ? "axis" : "grid"} />
            <text x={pad.l - 8} y={yAt(v)} className="tick" textAnchor="end" dominantBaseline="central">
              {fmt(v, step < 1 ? (step < 0.1 ? 2 : 1) : 0)}
            </text>
          </g>
        ))}
        {xs.map((x, i) => (
          <g key={x.key}>
            <line x1={xAt(i)} x2={xAt(i)} y1={pad.t} y2={height - pad.b} className="grid" />
            <text x={xAt(i)} y={height - pad.b + 18} className="tick" textAnchor="middle">
              {x.label}
            </text>
          </g>
        ))}
        <text x={(pad.l + width - pad.r) / 2} y={height - 4} className="tick" textAnchor="middle">
          {xTitle}
        </text>
        {hx && <line x1={xAt(hover)} x2={xAt(hover)} y1={pad.t} y2={height - pad.b} className="cross" />}
        {shown.map((s) => (
          <g key={s.name}>
            <path d={path(s)} fill="none" stroke={s.style.color} strokeWidth={2} strokeDasharray={s.style.dash} strokeLinejoin="round" />
            {xs.map((x, i) => {
              const v = num(s.points[x.key]?.v);
              return v === null ? null : (
                <g key={x.key} transform={`translate(${xAt(i)},${yAt(v)})`} {...markerPaint(s.style, 2)}>
                  {MARKERS[s.style.marker]}
                </g>
              );
            })}
          </g>
        ))}
      </svg>
      {hx && rows.length > 0 && (
        <div
          className="tip"
          style={{
            top: `${(pad.t / height) * 100}%`,
            left: `${(xAt(hover) / width) * 100}%`,
            transform: xAt(hover) > width / 2 ? "translateX(calc(-100% - 12px))" : "translateX(12px)",
          }}
        >
          <span className="muted">
            {xTitle}: {hx.label}
          </span>
          {rows.map(({ s, p }) => (
            <span key={s.name} className="tip-row">
              <Key style={s.style} />
              <strong>{fmt(p.v, digits)}</strong>
              <span>
                {unit} · {s.name}
              </span>
              {p.detail && <span className="muted"> ({p.detail})</span>}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
