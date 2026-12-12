// The dashboard page: run status, live machine readings, the queue, and results by phase and cell.
// Read-only. Polls /api/status every 3 s, /api/queue every 10 s and /api/results every 30 s.
//
// URL parameters set the starting view, for links and screenshots:
//   only=status|results          show just the run sections (status, live, queue) or just the results
//   phase=, cell=, metric=       the results view's starting picks (metric by key, see metrics.js)
//   smoke=1|0                    start with or without the smoke run's results
import { useMemo, useState } from "react";
import { usePoll } from "./api.js";
import { BarChart, LineChart } from "./charts.jsx";
import { CONFIG_ORDER, PHASES, cellOrder, duration, fmt, median, metricsFor, num } from "./metrics.js";

const PARAMS = new URLSearchParams(window.location.search);

export default function App() {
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
            From the running unit. Server memory now: <strong>{fmt(gb(live.process?.server?.footprint_bytes ?? NaN), 1)} GB</strong>
          </>
        ) : (
          "Readings show while a unit runs."
        )}
      </p>
      <div className="lines">
        <LineChart title="System power" unit="W" digits={0} points={series("sys_power")} />
        <LineChart title="GPU temperature" unit="°C" digits={0} points={series("gpu_temp_c")} />
        <LineChart title="Memory pressure" unit="%" digits={0} max={100} points={series("memory_pressure_pct")} />
        <LineChart title="Swap used" unit="GB" digits={1} points={series("swap_used_bytes", gb)} />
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

function Queue({ q }) {
  const [open, setOpen] = useState(false);
  if (!q) return null;
  const reps = [...new Set(q.lines.map((l) => l.rep))];
  return (
    <section className="card">
      <div className="row between">
        <h2>Queue</h2>
        <button onClick={() => setOpen(!open)}>{open ? "Hide lines" : "Show lines"}</button>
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
                  return (
                    <span key={l.name} className={`chip ${tone}`} title={`${l.name}: ${l.units_done}/${l.units_total} units, ${l.state}`}>
                      {icon} {l.config}/{l.phase}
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

function Results({ summaries }) {
  const hasFull = summaries.some((s) => s.unit.rep > 0);
  const [smoke, setSmoke] = useState(PARAMS.has("smoke") ? PARAMS.get("smoke") === "1" : null);
  const showSmoke = smoke ?? !hasFull;
  const pool = summaries.filter((s) => (showSmoke ? s.unit.rep === 0 : s.unit.rep > 0));
  const [phase, setPhase] = useState(PHASES.includes(PARAMS.get("phase")) ? PARAMS.get("phase") : "decode");
  const metrics = metricsFor(phase);
  const [metricKey, setMetricKey] = useState(PARAMS.get("metric"));
  const metric = metrics.find((m) => m.key === metricKey) || metrics[0];
  const cells = useMemo(() => [...new Set(pool.filter((s) => s.unit.phase === phase).map((s) => s.unit.cell))].sort(cellOrder), [pool, phase]);
  const [cellPick, setCell] = useState(PARAMS.get("cell"));
  const cell = cells.includes(cellPick) ? cellPick : cells[0];

  const byConfig = (c, m) => {
    const ss = pool.filter((s) => s.unit.phase === phase && s.unit.cell === c);
    const out = {};
    for (const s of ss) (out[s.unit.config] ||= []).push(m.get(s));
    return out;
  };
  const configs = (groups) => CONFIG_ORDER.filter((c) => c in groups).concat(Object.keys(groups).filter((c) => !CONFIG_ORDER.includes(c)));
  const groups = cell ? byConfig(cell, metric) : {};
  const rows = configs(groups).map((c) => {
    const vals = groups[c];
    const okVals = vals.filter((v) => num(v) !== null);
    return {
      label: c,
      value: median(vals),
      detail: okVals.length > 1 ? `${okVals.length} repetitions: ${okVals.map((v) => fmt(v, metric.digits)).join(", ")}` : null,
    };
  });

  return (
    <section className="card">
      <div className="row between">
        <h2>Results</h2>
        <label className="small">
          <input type="checkbox" checked={showSmoke} onChange={(e) => setSmoke(e.target.checked)} /> Smoke run (repetition 0)
        </label>
      </div>
      <div className="filters">
        <div className="seg" role="tablist">
          {PHASES.map((p) => (
            <button key={p} className={p === phase ? "on" : ""} onClick={() => setPhase(p)}>
              {p}
            </button>
          ))}
        </div>
        <select value={cell || ""} onChange={(e) => setCell(e.target.value)} aria-label="cell">
          {cells.map((c) => (
            <option key={c}>{c}</option>
          ))}
        </select>
        <select value={metric.key} onChange={(e) => setMetricKey(e.target.value)} aria-label="metric">
          {metrics.map((m) => (
            <option key={m.key} value={m.key}>
              {m.label}
            </option>
          ))}
        </select>
      </div>
      {!cell ? (
        <p className="muted">No {showSmoke ? "smoke" : "full-run"} results for this phase yet.</p>
      ) : (
        <>
          <h3>
            {metric.label}
            {metric.unit && `, ${metric.unit}`} · {phase} {cell}
            <span className="muted small"> ({metric.better} is better{showSmoke ? "; smoke run, one sample" : "; median of repetitions"})</span>
          </h3>
          <BarChart rows={rows} digits={metric.digits} unit={metric.unit} />
          <ResultTable pool={pool} phase={phase} metrics={metrics} />
        </>
      )}
    </section>
  );
}

function ResultTable({ pool, phase, metrics }) {
  const ss = pool.filter((s) => s.unit.phase === phase);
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
      <summary>Table: every {phase} cell</summary>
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
