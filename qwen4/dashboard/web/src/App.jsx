// The dashboard page: run status, live machine readings, the queue, and results by phase and cell.
// Read-only. Polls /api/status every 3 s, /api/queue every 10 s and /api/results every 30 s.
//
// URL parameters set the starting view, for links and screenshots:
//   only=status|results          show just the run sections (status, live, queue) or just the results
//   phase=, cell=, metric=       the results view's starting picks (metric by key, see metrics.js)
//   smoke=1|0                    start with or without the smoke run's results
//   lines=<preset key>           the results charts' line preset (see LINE_PRESETS in metrics.js)
//   color=phase|provider|none    what the queue chips are colored by
//
// Static mode (`npm run build:static`, VITE_STATIC=1) is the public results-only page on GitHub Pages: it reads
// api/results.json and api/meta.json once (written by dashboard/export.py) and shows no status, live
// readings or queue.
import { useState } from "react";
import { usePoll } from "./api.js";
import { LineChart, SeriesChart } from "./charts.jsx";
import { CONFIG_ORDER, LINE_PRESETS, PHASES, cellOrder, duration, fmt, median, metricsFor, num, parseCell, provider, seriesStyle } from "./metrics.js";

const PARAMS = new URLSearchParams(window.location.search);
const STATIC = import.meta.env.VITE_STATIC === "1";
const REPO = "https://github.com/adityataps/local-qwen-benchmark";

export default function App() {
  return STATIC ? <PublicApp /> : <LiveApp />;
}

/** The public page: results only, from the static snapshot next to the page. */
function PublicApp() {
  const results = usePoll("api/results.json", 0);
  const meta = usePoll("api/meta.json", 0);
  const m = meta.data;
  return (
    <main>
      <header>
        <h1>Qwen4 serving benchmark</h1>
        {results.error && <span className="badge critical">✕ couldn't load the results: {results.error}</span>}
      </header>
      <p className="intro">
        Qwen4-35B-A3B served by oMLX, MTPLX and Ollama on a Mac Studio (M4 Max, 128 GB): prefill, decode and
        agent workloads at 1, 2 and 4 requests at once, each with its speculative decoding. Values are medians of
        three repetitions. Method, configs and code: <a href={`${REPO}/tree/main/qwen4`}>the repository</a>.
        {m?.commit && (
          <span className="muted">
            {" "}
            Snapshot of {m.summaries} unit summaries from commit{" "}
            <a href={`${REPO}/commit/${m.commit}`}>
              <code>{m.commit.slice(0, 7)}</code>
            </a>
            , {new Date(m.generated * 1000).toISOString().slice(0, 10)}.
          </span>
        )}
      </p>
      <Results summaries={results.data?.summaries || []} />
    </main>
  );
}

/** The dashboard on the Mac Studio: run status, live readings, queue and results, polled from the backend. */
function LiveApp() {
  const status = usePoll("/api/status", 3000);
  const queue = usePoll("/api/queue", 10000);
  const results = usePoll("/api/results", 30000);
  const offline = status.error && !status.data;
  return (
    <main>
      <header>
        <h1>qwen4 benchmark</h1>
        {status.error && <span className="badge critical">✕ backend unreachable: {status.error}</span>}
      </header>
      {offline ? null : (
        <>
          {PARAMS.get("only") !== "results" && (
            <>
              <Status s={status.data} q={queue.data} />
              <Live live={status.data?.live} />
              <Queue q={queue.data} />
            </>
          )}
          {PARAMS.get("only") !== "status" && <Results summaries={results.data?.summaries || []} />}
        </>
      )}
    </main>
  );
}

const STATE = {
  running: ["good", "●", "Running"],
  finished: ["good", "✓", "Finished"],
  stopped: ["warning", "■", "Stopped"],
  failed: ["critical", "✕", "Failed"],
};

function Status({ s: raw, q }) {
  if (!raw) return <section className="card">Loading…</section>;
  // The runner writes its totals only when a notebook run starts, so fill in the live values here:
  // units done and time left from the queue's per-line counts and estimates, elapsed from the clock.
  const live = raw.state === "running";
  const s = { ...raw };
  if (q?.lines) s.units_done = q.lines.reduce((a, l) => a + l.units_done, 0);
  if (live && raw.queue_started) s.elapsed_s = raw.now - raw.queue_started;
  if (live && q?.lines) s.left_s = q.lines.filter((l) => l.state !== "done").reduce((a, l) => a + l.estimate_s, 0);
  const [tone, icon, label] = s.stale ? ["serious", "!", "No updates: is the runner alive?"] : STATE[s.state] || ["warning", "?", s.state || "Not started"];
  const pct = s.units_total ? (100 * s.units_done) / s.units_total : 0;
  const unitPct = s.unit_expected ? (100 * (s.unit_requests || 0)) / s.unit_expected : 0;
  const running = s.state === "running";
  return (
    <section className="card">
      <div className="row between">
        <h2>Run</h2>
        <span className={`badge ${tone}`}>
          {icon} {label}
        </span>
      </div>
      <div className="tiles">
        <Tile label="Units done" value={`${s.units_done ?? "–"} / ${s.units_total ?? "–"}`} sub={`${fmt(pct, 0)}%`} />
        <Tile label="Notebook runs" value={`${s.lines_done ?? "–"} / ${s.lines_total ?? "–"}`} />
        <Tile label="Elapsed" value={duration(s.elapsed_s)} />
        <Tile label="Estimated time left" value={running ? duration(s.left_s) : "–"} />
        <Tile label="Failures" value={String((s.failures || []).length)} tone={(s.failures || []).length ? "critical" : null} />
      </div>
      <div className="progress" aria-label={`${fmt(pct, 0)}% of units done`}>
        <div style={{ width: `${pct}%` }} />
      </div>
      {running && (
        <p className="current">
          <span className="muted">Now:</span> <code>{s.unit || s.current}</code>{" "}
          {s.unit_expected ? (
            <span className="muted">
              · request {s.unit_requests || 0} of {s.unit_expected} ({fmt(unitPct, 0)}%) · unit running for{" "}
              {duration(s.now - s.unit_started)}
            </span>
          ) : (
            <span className="muted">· starting a server</span>
          )}
        </p>
      )}
      {(s.failures || []).length > 0 && (
        <ul className="failures">
          {s.failures.map((f) => (
            <li key={f.line + f.at}>
              <span className="badge critical">✕</span> <code>{f.line}</code> exited with {f.exit_code}
            </li>
          ))}
        </ul>
      )}
      {s.queue && <p className="muted small">Queue: {s.queue.split("/").slice(-2).join("/")}</p>}
    </section>
  );
}

function Tile({ label, value, sub, tone }) {
  return (
    <div className="tile">
      <div className="muted small">{label}</div>
      <div className={`big ${tone ? `tone-${tone}` : ""}`}>{value}</div>
      {sub && <div className="muted small">{sub}</div>}
    </div>
  );
}

function Live({ live }) {
  const m = live?.machine || [];
  const series = (k, f = (v) => v) => m.map((r) => ({ t: r.t, v: num(r[k]) === null ? null : f(r[k]) }));
  const gb = (v) => v / 1e9;
  return (
    <section className="card">
      <h2>Machine, live</h2>
      <p className="muted small">
        {live ? (
          <>
            The last {Math.round((live.window_s || 600) / 60)} minutes, across units; gaps are server swaps between units.
            Server memory now: <strong>{fmt(gb(live.process?.server?.footprint_bytes ?? NaN), 1)} GB</strong>
          </>
        ) : (
          "Readings show while a unit runs."
        )}
      </p>
      <div className="lines">
        <LineChart title="System power" unit="W" digits={0} points={series("sys_power")} span={live?.window_s} />
        <LineChart title="GPU temperature" unit="°C" digits={0} points={series("gpu_temp_c")} span={live?.window_s} />
        <LineChart title="Memory pressure" unit="%" digits={0} max={100} points={series("memory_pressure_pct")} span={live?.window_s} />
        <LineChart title="Swap used" unit="GB" digits={1} points={series("swap_used_bytes", gb)} span={live?.window_s} />
      </div>
    </section>
  );
}

const LINE_STATE = {
  done: ["good", "✓"],
  running: ["info", "●"],
  failed: ["critical", "✕"],
  pending: ["muted", "○"],
};

const COLOR_BY = {
  none: { label: "None", groups: [], of: () => null, name: (g) => g },
  phase: { label: "Trial type", groups: PHASES, of: (l) => l.phase, name: (g) => g },
  provider: { label: "Provider", groups: ["omlx", "mtplx", "ollama"], of: (l) => provider(l.config), name: (g) => PROVIDER_NAME[g] },
};
const PROVIDER_NAME = { omlx: "oMLX", mtplx: "MTPLX", ollama: "Ollama" };

function Queue({ q }) {
  const [open, setOpen] = useState(false);
  // Chip color: by trial type (phase), by provider, or none; from ?color=, else the last choice in this browser.
  const [colorBy, setColorByState] = useState(() => {
    const v = PARAMS.get("color") || localStorage.getItem("queueColorBy");
    return v in COLOR_BY ? v : "phase";
  });
  const setColorBy = (v) => {
    setColorByState(v);
    localStorage.setItem("queueColorBy", v);
  };
  if (!q) return null;
  const reps = [...new Set(q.lines.map((l) => l.rep))];
  const mode = COLOR_BY[colorBy];
  return (
    <section className="card">
      <div className="row between">
        <h2>Queue</h2>
        <div className="row">
          <span className="muted small">Color by</span>
          <div className="seg" role="group" aria-label="color chips by">
            {Object.entries(COLOR_BY).map(([k, m]) => (
              <button key={k} className={k === colorBy ? "on" : ""} onClick={() => setColorBy(k)}>
                {m.label}
              </button>
            ))}
          </div>
          <button onClick={() => setOpen(!open)}>{open ? "Hide lines" : "Show lines"}</button>
        </div>
      </div>
      <div className="row small phase-legend" aria-label={`${mode.label} colors`}>
        {mode.groups.map((g) => (
          <span key={g} className={`chip group-${g}`}>
            {mode.name(g)}
          </span>
        ))}
        <span className="muted">{mode.groups.length ? "· " : ""}✓ done · ● running · ✕ failed · ○ to do</span>
      </div>
      <div className="reps">
        {reps.map((rep) => {
          const ls = q.lines.filter((l) => l.rep === rep);
          const done = ls.reduce((a, l) => a + l.units_done, 0);
          const total = ls.reduce((a, l) => a + l.units_total, 0);
          return (
            <div key={rep} className="rep">
              <div className="row between small">
                <strong>Repetition {rep}</strong>
                <span className="muted">
                  {done} / {total} units
                </span>
              </div>
              <div className="cells">
                {ls.map((l) => {
                  const [tone, icon] = LINE_STATE[l.state];
                  // "None": the original state-colored chip (green bar when done, blue and bold while
                  // running, red when failed, faded to do). Otherwise the group color, with state as icon.
                  const cls = colorBy === "none" ? `chip ${tone}` : `chip group-${mode.of(l)} state-${l.state}`;
                  return (
                    <span
                      key={l.name}
                      className={cls}
                      title={`${l.name}: ${l.units_done}/${l.units_total} units, ${l.state}`}
                    >
                      <span className="chip-icon">{icon}</span> {l.config}/{l.phase}
                    </span>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
      {open && (
        <table>
          <thead>
            <tr>
              <th>Line</th>
              <th className="num">Units</th>
              <th>State</th>
              <th className="num">Estimate</th>
            </tr>
          </thead>
          <tbody>
            {q.lines.map((l) => (
              <tr key={l.name}>
                <td>
                  <code>{l.name}</code>
                </td>
                <td className="num">
                  {l.units_done} / {l.units_total}
                </td>
                <td>
                  {LINE_STATE[l.state][1]} {l.state}
                </td>
                <td className="num">{l.state === "done" ? "–" : duration(l.estimate_s)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

/** What the x axis is per phase, and which cell parts are picked with filters instead. */
const AXES = {
  prefill: { x: "size", title: "prompt size (tokens, linear scale)", filters: ["conc"] },
  decode: { x: "conc", title: "concurrent requests (linear scale)", filters: ["think"] },
  agent: { x: "conc", title: "concurrent conversations (linear scale)", filters: ["env", "think"] },
};
const FILTER_LABEL = { conc: (v) => `${v} at once`, think: (v) => `thinking ${v}`, env: (v) => v };
const sizeK = (s) => parseInt(s, 10);

function Results({ summaries }) {
  const hasFull = summaries.some((s) => s.unit.rep > 0);
  const hasSmoke = summaries.some((s) => s.unit.rep === 0);
  const [smoke, setSmoke] = useState(PARAMS.has("smoke") ? PARAMS.get("smoke") === "1" : null);
  const showSmoke = smoke ?? !hasFull;
  const pool = summaries.filter((s) => (showSmoke ? s.unit.rep === 0 : s.unit.rep > 0));
  const [phase, setPhase] = useState(PHASES.includes(PARAMS.get("phase")) ? PARAMS.get("phase") : "decode");
  const metrics = metricsFor(phase);
  const [metricKey, setMetricKey] = useState(PARAMS.get("metric"));
  const metric = metrics.find((m) => m.key === metricKey) || metrics[0];
  // Line preset: from ?lines=, else the last choice in this browser, else all lines.
  const [presetKey, setPresetKey] = useState(() => {
    const v = PARAMS.get("lines") || localStorage.getItem("linePreset");
    return LINE_PRESETS.some((p) => p.key === v) ? v : "all";
  });
  const preset = LINE_PRESETS.find((p) => p.key === presetKey);
  const pickPreset = (k) => {
    setPresetKey(k);
    localStorage.setItem("linePreset", k);
  };
  // Filters start from the URL: a cell= (as the screenshots use) or conc=, think=, env=.
  const [picks, setPicks] = useState(() => {
    const fromCell = PARAMS.get("cell") ? parseCell(PARAMS.get("cell")) : {};
    const out = { ...fromCell };
    for (const k of ["conc", "think", "env"]) if (PARAMS.get(k)) out[k] = k === "conc" ? +PARAMS.get(k) : PARAMS.get(k);
    return out;
  });
  const axis = AXES[phase];
  const phasePool = pool
    .filter((s) => s.unit.phase === phase && preset.has(s.unit.config))
    .map((s) => ({ s, c: parseCell(s.unit.cell) }));

  // Each filter's options, and its value: the pick if that option exists, else the first option.
  const options = {};
  const chosen = {};
  for (const f of axis.filters) {
    options[f] = [...new Set(phasePool.map((r) => r.c[f]))].filter((v) => v !== undefined).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    // Thinking reads off → high, left to right; "high" stays the default view.
    if (f === "think") options[f].sort((a, b) => (a === b ? 0 : a === "off" ? -1 : 1));
    const fallback = f === "think" && options[f].includes("high") ? "high" : options[f][0];
    chosen[f] = options[f].includes(picks[f]) ? picks[f] : fallback;
  }
  const rowsIn = phasePool.filter((r) => axis.filters.every((f) => r.c[f] === chosen[f]));
  const xVals = [...new Set(rowsIn.map((r) => r.c[axis.x]))].sort((a, b) => (axis.x === "size" ? sizeK(a) - sizeK(b) : a - b));
  const xs = xVals.map((v) => ({ key: String(v), label: String(v), value: axis.x === "size" ? sizeK(v) : v }));
  const byConfig = {};
  for (const { s, c } of rowsIn) ((byConfig[s.unit.config] ||= {})[String(c[axis.x])] ||= []).push(metric.get(s));
  const configs = CONFIG_ORDER.filter((c) => c in byConfig).concat(Object.keys(byConfig).filter((c) => !CONFIG_ORDER.includes(c)));
  const series = configs.map((c) => {
    const points = {};
    for (const [x, vals] of Object.entries(byConfig[c])) {
      const ok = vals.filter((v) => num(v) !== null);
      points[x] = { v: median(vals), detail: ok.length > 1 ? `${ok.length} reps: ${ok.map((v) => fmt(v, metric.digits)).join(", ")}` : null };
    }
    return { name: c, style: seriesStyle(c), points };
  });
  const filterText = axis.filters.map((f) => FILTER_LABEL[f](chosen[f])).join(", ");

  return (
    <section className="card">
      <div className="row between">
        <h2>Results</h2>
        {hasSmoke && (
          <label className="small">
            <input type="checkbox" checked={showSmoke} onChange={(e) => setSmoke(e.target.checked)} /> Smoke run (repetition 0)
          </label>
        )}
      </div>
      <div className="filters">
        <div className="seg" role="tablist">
          {PHASES.map((p) => (
            <button key={p} className={p === phase ? "on" : ""} onClick={() => setPhase(p)}>
              {p}
            </button>
          ))}
        </div>
        {axis.filters.map((f) => (
          <div key={f} className="seg" role="group" aria-label={f}>
            {options[f].map((v) => (
              <button key={v} className={v === chosen[f] ? "on" : ""} onClick={() => setPicks({ ...picks, [f]: v })}>
                {FILTER_LABEL[f](v)}
              </button>
            ))}
          </div>
        ))}
        <select value={metric.key} onChange={(e) => setMetricKey(e.target.value)} aria-label="metric">
          {metrics.map((m) => (
            <option key={m.key} value={m.key}>
              {m.label}
            </option>
          ))}
        </select>
        <label className="small preset">
          Lines{" "}
          <select value={presetKey} onChange={(e) => pickPreset(e.target.value)} aria-label="line preset">
            {LINE_PRESETS.filter((p) => !p.group).map((p) => (
              <option key={p.key} value={p.key}>
                {p.label}
              </option>
            ))}
            {[...new Set(LINE_PRESETS.map((p) => p.group).filter(Boolean))].map((g) => (
              <optgroup key={g} label={g}>
                {LINE_PRESETS.filter((p) => p.group === g).map((p) => (
                  <option key={p.key} value={p.key}>
                    {p.label}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </label>
      </div>
      {!xs.length ? (
        <p className="muted">
          No {showSmoke ? "smoke" : "full-run"} results for this phase{presetKey === "all" ? "" : ` in “${preset.label}”`} yet.
        </p>
      ) : (
        <>
          <h3>
            {metric.label}
            {metric.unit && `, ${metric.unit}`} · {phase}, {filterText}
            <span className="muted small"> ({metric.better} is better{showSmoke ? "; smoke run, one sample" : "; median of repetitions"})</span>
          </h3>
          <p className="muted small legend-note">Color: provider (oMLX, MTPLX, Ollama). Line and marker: speculation (dotted ● off, solid ■ MTP, dashed ▲ DFlash, dash-dot ◆ oMLX 0.8.5). Hollow marker: newer runtime version (oMLX 0.8.6rc2, MTPLX 3.0.1).</p>
          <SeriesChart key={presetKey} xs={xs} series={series} xTitle={axis.title} unit={metric.unit} digits={metric.digits} />
          <ResultTable
            filtered={rowsIn.map((r) => r.s)}
            every={phasePool.map((r) => r.s)}
            phase={phase}
            filterText={filterText}
            metrics={metrics}
          />
        </>
      )}
    </section>
  );
}

/** Medians per cell and config. It follows the chart's filters and line preset; a checkbox shows every cell. */
function ResultTable({ filtered, every, phase, filterText, metrics }) {
  const [all, setAll] = useState(false);
  const ss = all ? every : filtered;
  const keys = {};
  for (const s of ss) (keys[`${s.unit.cell}\u0000${s.unit.config}`] ||= []).push(s);
  const rows = Object.entries(keys)
    .map(([k, list]) => {
      const [cell, config] = k.split("\u0000");
      return { cell, config, list };
    })
    .sort((a, b) => cellOrder(a.cell, b.cell) || CONFIG_ORDER.indexOf(a.config) - CONFIG_ORDER.indexOf(b.config));
  return (
    <details className="table-wrap">
      <summary>
        Table: {all ? `every ${phase} cell` : `${phase} cells, ${filterText}`} ({rows.length} rows)
      </summary>
      <label className="small table-all">
        <input type="checkbox" checked={all} onChange={(e) => setAll(e.target.checked)} /> Show every {phase} cell, not only the chart's filters
      </label>
      <table>
        <thead>
          <tr>
            <th>Cell</th>
            <th>Config</th>
            <th className="num">OK</th>
            {metrics.map((m) => (
              <th key={m.key} className="num" title={m.label}>
                {m.label.replace(/, (median|mean|max)$/, "")}
                {m.unit && ` (${m.unit})`}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const ok = r.list.reduce((a, s) => a + (s.counts?.ok || 0), 0);
            const n = r.list.reduce((a, s) => a + (s.counts?.measured || 0), 0);
            return (
              <tr key={r.cell + r.config}>
                <td>{r.cell}</td>
                <td>{r.config}</td>
                <td className={`num ${ok < n ? "tone-critical" : ""}`}>
                  {ok}/{n}
                </td>
                {metrics.map((m) => (
                  <td key={m.key} className="num">
                    {fmt(median(r.list.map(m.get)), m.digits)}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </details>
  );
}
