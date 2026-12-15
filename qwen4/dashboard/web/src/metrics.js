// What the results view can show, and how to read it out of a unit summary (bench/units.py summarize).
// Values from several repetitions of the same config and cell are combined with the median.

/**
 * Fixed config order: oMLX, MTPLX, Ollama, then the 0.8.5 spot check. Bars always follow it. Each newer
 * runtime version added 2026-12-13 (oMLX 0.8.6rc2, MTPLX 3.0.1) sits right after the config it updates.
 */
export const CONFIG_ORDER = [
  "omlx-off",
  "omlx-lmtp",
  "omlx086rc2-lmtp",
  "omlx-dflash",
  "omlx086rc2-dflash",
  "mtplx-off",
  "mtplx-mtp",
  "mtplx301-mtp",
  "mtplx-dflash",
  "mtplx301-dflash",
  "ollama-mtp",
  "ollama-dflash",
  "omlx085-lmtp",
];

/** Configs on a newer runtime version than the first run's (oMLX 0.8.6rc2, MTPLX 3.0.1): hollow markers. */
export const NEWER_VERSION = new Set(["omlx086rc2-lmtp", "omlx086rc2-dflash", "mtplx301-mtp", "mtplx301-dflash"]);

export const PHASES = ["prefill", "decode", "agent"];

/** Each newer-version config and the first-run config it upgrades. */
export const UPGRADE_OF = {
  "omlx086rc2-lmtp": "omlx-lmtp",
  "omlx086rc2-dflash": "omlx-dflash",
  "mtplx301-mtp": "mtplx-mtp",
  "mtplx301-dflash": "mtplx-dflash",
};
/** Configs added on 2026-12-13, after the first run: the upgrades plus Ollama DFlash. */
const ADDED = new Set([...Object.keys(UPGRADE_OF), "ollama-dflash"]);
/** Configs a newer version of the same runtime and speculation replaces (0.8.5 by 0.8.6rc1 by rc2). */
const SUPERSEDED = new Set([...Object.values(UPGRADE_OF), "omlx085-lmtp"]);

/** A config's speculation: "off", "mtp" (oMLX Lightning MTP included) or "dflash". */
export function speculation(config) {
  const variant = config.split("-").slice(1).join("-");
  return variant === "lmtp" ? "mtp" : variant;
}

/**
 * Line presets for the results charts: which configs to show. `group` heads the option group in the menu.
 * A preset only narrows the lines; each line can still be hidden from the legend.
 */
export const LINE_PRESETS = [
  { key: "all", label: "All lines", has: () => true },
  { key: "omlx", group: "Provider", label: "oMLX", has: (c) => provider(c) === "omlx" },
  { key: "mtplx", group: "Provider", label: "MTPLX", has: (c) => provider(c) === "mtplx" },
  { key: "ollama", group: "Provider", label: "Ollama", has: (c) => provider(c) === "ollama" },
  { key: "spec-off", group: "Speculative decoding", label: "Off", has: (c) => speculation(c) === "off" },
  { key: "spec-mtp", group: "Speculative decoding", label: "MTP (incl. oMLX Lightning MTP)", has: (c) => speculation(c) === "mtp" },
  { key: "spec-dflash", group: "Speculative decoding", label: "DFlash", has: (c) => speculation(c) === "dflash" },
  { key: "spec-vs-off", group: "Speculative decoding", label: "oMLX: off vs MTP vs DFlash (rc1)", has: (c) => ["omlx-off", "omlx-lmtp", "omlx-dflash"].includes(c) },
  { key: "first", group: "Runtime version", label: "First run only (Dec 12)", has: (c) => !ADDED.has(c) },
  { key: "upgrades", group: "Runtime version", label: "Upgrades: before vs after", has: (c) => c in UPGRADE_OF || Object.values(UPGRADE_OF).includes(c) },
  { key: "newest", group: "Runtime version", label: "Newest version of each", has: (c) => !SUPERSEDED.has(c) },
  { key: "omlx-lmtp-versions", group: "Runtime version", label: "oMLX Lightning MTP: 0.8.5 vs rc1 vs rc2", has: (c) => ["omlx085-lmtp", "omlx-lmtp", "omlx086rc2-lmtp"].includes(c) },
];

const med = (s, k) => s.latency?.[k]?.median ?? null;

/** Tokens per verify step, from whichever runtime's block the spec stats hold. */
function tokensPerStep(s) {
  for (const v of Object.values(s.spec || {})) {
    if (v && typeof v === "object" && v.tokens_per_step != null) return v.tokens_per_step;
  }
  return null;
}

/**
 * Milliseconds per decode step for one request, derived from the summary: tokens per step over the
 * median decode speed. With speculation off a step is one token. Separates what a step costs (the
 * runtime's execution) from how many tokens it yields (the drafter's acceptance).
 */
function msPerStep(s) {
  const tps = med(s, "decode_tps");
  const k = speculation(s.unit?.config ?? "") === "off" ? 1 : tokensPerStep(s);
  return tps > 0 && k > 0 ? (1000 * k) / tps : null;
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
    { key: "ms_step", label: "Time per decode step", unit: "ms", digits: 1, better: "lower", get: msPerStep },
  ],
  agent: [
    { key: "total_tps", label: "Total output throughput", unit: "tok/s", digits: 1, better: "higher", get: (s) => s.totals?.completion_tps },
    { key: "ttft", label: "Time to first token, median", unit: "s", digits: 1, better: "lower", get: (s) => med(s, "ttft_s") },
    { key: "wall", label: "Time for the whole cell", unit: "min", digits: 1, better: "lower", get: (s) => (s.totals?.wall_s ?? NaN) / 60 },
    { key: "decode_tps", label: "Decode speed per request, median", unit: "tok/s", digits: 1, better: "higher", get: (s) => med(s, "decode_tps") },
    { key: "tps", label: "Tokens per verify step", unit: "", digits: 2, better: "higher", get: tokensPerStep },
    { key: "ms_step", label: "Time per decode step", unit: "ms", digits: 1, better: "lower", get: msPerStep },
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

// ---------------------------------------------------------------- series styles and cell parsing

/**
 * Color by provider (the first three categorical slots, which validate as all-pairs in light and dark),
 * dash and marker by speculation mode, so a line's identity never rests on color alone. A newer runtime
 * version keeps its provider's color and its mode's dash and marker, with the marker hollow.
 */
const PROVIDER_COLOR = { omlx: "var(--provider-omlx)", mtplx: "var(--provider-mtplx)", ollama: "var(--provider-ollama)" };
const VARIANT_STYLE = {
  off: { dash: "2 4", marker: "circle" },
  lmtp: { dash: "", marker: "square" },
  mtp: { dash: "", marker: "square" },
  dflash: { dash: "8 4", marker: "triangle" },
};

/** The provider part of a config name: "omlx", "mtplx" or "ollama" (omlx085-*, omlx086rc2-* and mtplx301-* included). */
export function provider(config) {
  return ["omlx", "mtplx", "ollama"].find((p) => config.startsWith(p)) || config.split("-")[0];
}

/**
 * {color, dash, marker, hollow} for a config's line. The 0.8.5 spot check gets a dash-dot line and a diamond;
 * newer runtime versions get hollow markers.
 */
export function seriesStyle(config) {
  const variant = config.split("-").slice(1).join("-");
  const base = config.startsWith("omlx085") ? { dash: "6 3 1 3", marker: "diamond" } : VARIANT_STYLE[variant] || { dash: "", marker: "circle" };
  return { color: PROVIDER_COLOR[provider(config)] || "var(--ink-2)", ...base, hollow: NEWER_VERSION.has(config) };
}

/** A cell name's parts: "25K-c2" → {size: "25K", conc: 2}; "hermes-c4-high" → {env: "hermes", conc: 4, think: "high"}. */
export function parseCell(cell) {
  const out = {};
  for (const part of String(cell).split("-")) {
    if (/^\d+K$/.test(part)) out.size = part;
    else if (/^c\d+$/.test(part)) out.conc = +part.slice(1);
    else if (part === "high" || part === "off") out.think = part;
    else out.env = part;
  }
  return out;
}
