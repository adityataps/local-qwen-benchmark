// Polling the backend. Each hook re-fetches on an interval and keeps the last good answer while a
// fetch is in flight or fails, so the page never flashes empty.
import { useEffect, useState } from "react";

/**
 * Poll a JSON endpoint.
 * @param {string} path - e.g. "/api/status"
 * @param {number} everyMs - poll interval; 0 fetches once
 * @returns {{data: any, error: string|null, loading: boolean}}
 */
export function usePoll(path, everyMs) {
  const [state, setState] = useState({ data: null, error: null, loading: true });
  useEffect(() => {
    let alive = true;
    let timer;
    const tick = async () => {
      try {
        const r = await fetch(path, { cache: "no-store" });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const data = await r.json();
        if (alive) setState({ data, error: null, loading: false });
      } catch (e) {
        if (alive) setState((s) => ({ ...s, error: String(e.message || e), loading: false }));
      }
      if (alive && everyMs) timer = setTimeout(tick, document.hidden ? everyMs * 4 : everyMs);
    };
    tick();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [path, everyMs]);
  return state;
}
