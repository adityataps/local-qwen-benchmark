"""Export the dashboard's results as static JSON, for the public results-only page on GitHub Pages.

Run it from ``qwen4/`` after building the frontend in static mode (``npm run build:static`` in ``web/``)::

    uv run python -m dashboard.export web/dist-static

It writes ``<out>/api/results.json``, the same answer ``GET /api/results`` gives (every committed unit summary
in ``results/v2/``, without per-request rows, scrubbed of long strings), and ``<out>/api/meta.json`` (when and
from which commit the snapshot was made). Nothing from ``runs/`` or ``private/`` is read: the public page has
no run status, live readings or queue.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from dashboard.server import QWEN4, results, scrub


def commit() -> str | None:
    """The commit the snapshot comes from: ``GITHUB_SHA`` in Actions, else ``git rev-parse HEAD``."""
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=QWEN4, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def export(out: Path) -> dict:
    """Write the snapshot into ``out/api/``. Returns the meta record."""
    api = out / "api"
    api.mkdir(parents=True, exist_ok=True)
    data = scrub(results())
    (api / "results.json").write_text(json.dumps(data, default=str, separators=(",", ":")))
    meta = {"generated": time.time(), "commit": commit(), "summaries": len(data["summaries"])}
    (api / "meta.json").write_text(json.dumps(meta))
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out", type=Path, help="the static build's folder, e.g. web/dist-static")
    meta = export(p.parse_args().out)
    print(f"exported {meta['summaries']} unit summaries (commit {meta['commit']})")


if __name__ == "__main__":
    main()
