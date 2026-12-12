// What the results view can show, and how to read it out of a unit summary (bench/units.py summarize).
// Values from several repetitions of the same config and cell are combined with the median.

/** Fixed config order: oMLX, MTPLX, Ollama, then the 0.8.5 spot check. Bars always follow it. */
export const CONFIG_ORDER = [
  "omlx-off",
  "omlx-lmtp",
  "omlx-dflash",
  "mtplx-off",
  "mtplx-mtp",
  "mtplx-dflash",
  "ollama-mtp",
  "omlx085-lmtp",
];

export const PHASES = ["prefill", "decode", "agent"];

const med = (s, k) => s.latency?.[k]?.median ?? null;

/** Tokens per verify step, from whichever runtime's block the spec stats hold. */
function tokensPerStep(s) {
  for (const v of Object.values(s.spec || {})) {
    if (v && typeof v === "object" && v.tokens_per_step != null) return v.tokens_per_step;
  }
  return null;
}

const SPEED = {
  prefill: [
    { key: "prefill_tps", label: "Prefill throughput", unit: "tok/s", digits: 0, better: "higher", get: (s) => s.totals?.prefill_tps },
    { key: "ttft", label: "Time to first token, median", unit: "s", digits: 1, better: "lower", get: (s) => med(s, "ttft_s") },
  ],
  decode: [
    { key: "decode_tps", label: "Decode speed per request, median", unit: "tok/s", digits: 1, better: "higher", get: (s) => med(s, "decode_tps") },
    { key: "total_tps", label: "Total output throughput", unit: "tok/s", digits: 1, better: "higher", get: (s) => s.totals?.completion_tps },
    { key: "tps", label: "Tokens per verify step", unit: "", digits: 2, better: "higher", get: tokensPerStep },
  ],
  agent: [
    { key: "total_tps", label: "Total output throughput", unit: "tok/s", digits: 1, better: "higher", get: (s) => s.totals?.completion_tps },
    { key: "ttft", label: "Time to first token, median", unit: "s", digits: 1, better: "lower", get: (s) => med(s, "ttft_s") },
    { key: "wall", label: "Time for the whole cell", unit: "min", digits: 1, better: "lower", get: (s) => (s.totals?.wall_s ?? NaN) / 60 },
    { key: "decode_tps", label: "Decode speed per request, median", unit: "tok/s", digits: 1, better: "higher", get: (s) => med(s, "decode_tps") },
    { key: "tps", label: "Tokens per verify step", unit: "", digits: 2, better: "higher", get: tokensPerStep },
  ],
};

const MACHINE = [
  { key: "sys_w", label: "System power, mean", unit: "W", digits: 0, better: "lower", get: (s) => s.machine?.sys_w_mean },
  {
    key: "j_per_tok",
    label: "Energy per output token",
    unit: "J",
    digits: 2,
    better: "lower",
    get: (s) => (s.totals?.completion_tokens > 10 ? s.machine?.sys_energy_j / s.totals.completion_tokens : null),
  },
  { key: "gpu_temp", label: "GPU temperature, max", unit: "°C", digits: 0, better: "lower", get: (s) => s.machine?.gpu_temp_c_max },
  { key: "pressure", label: "Memory pressure, max", unit: "%", digits: 0, better: "lower", get: (s) => s.machine?.memory_pressure_pct_max },
  { key: "server_gb", label: "Server memory, max", unit: "GB", digits: 1, better: "lower", get: (s) => (s.process?.server?.footprint_bytes_max ?? NaN) / 1e9 },
];

/** The metrics offered for a phase: its speed metrics, then the machine ones. */
export function metricsFor(phase) {
  return [...(SPEED[phase] || []), ...MACHINE];
}

/** A finite number, or null. */
export function num(v) {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

/** Median of the finite numbers in xs, or null. */
export function median(xs) {
  const v = xs.filter((x) => num(x) !== null).sort((a, b) => a - b);
  if (!v.length) return null;
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

/** Format a number with fixed digits and thousands separators; "–" for nothing. */
export function fmt(v, digits = 1) {
  return num(v) === null ? "–" : v.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** Seconds as "3 h 05 m", "12 m 30 s" or "45 s". */
export function duration(s) {
  if (num(s) === null) return "–";
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  if (h) return `${h} h ${String(m).padStart(2, "0")} m`;
  if (m) return `${m} m ${String(s % 60).padStart(2, "0")} s`;
  return `${s} s`;
}

/** Sort key for cell names like "8K-c1", "c4-high", "hermes-c4-high": size, then concurrency. */
export function cellOrder(a, b) {
  const key = (c) => {
    const size = /^(\d+)K/.exec(c);
    const conc = /c(\d+)/.exec(c);
    return [c.replace(/\d+K-|c\d+-?/g, ""), size ? +size[1] : 0, conc ? +conc[1] : 0];
  };
  const [ka, kb] = [key(a), key(b)];
  for (let i = 0; i < 3; i++) {
    if (ka[i] < kb[i]) return -1;
    if (ka[i] > kb[i]) return 1;
  }
  return 0;
}
