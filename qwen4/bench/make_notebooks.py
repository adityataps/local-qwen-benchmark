"""Write the phase notebooks, one per config and phase, from one template.

    uv run python -m bench.make_notebooks          (from qwen4/)

Writes ``notebooks/<config>/<phase>.ipynb`` for every config in ``servers.CONFIGS`` and every phase it runs
(``units.phases_for``): 23 notebooks. Each one has a config cell (CONFIG and PHASE), reads its repetition and
cells from the environment that ``run_queue`` sets, runs ``units.run_phase`` and prints the phase's table.
Rerun this after changing the template; it overwrites the notebooks but never their executed copies in
``out/``. A new config: add it to ``servers.CONFIGS`` and rerun, or copy a folder and edit its config cell.

The notebooks are written without outputs, so nothing from a run is in them until ``run_queue`` saves an
executed copy.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from bench import servers, units

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"

PHASE_NOTES = {
    "prefill": "Cold prompts of 8K, 25K, 50K and 100K tokens, 1, 2 and 4 at once, one-token replies.",
    "decode": "Short prompts, 1024-token replies, thinking high and off, 1, 2 and 4 at once.",
    "agent": "OpenClaw and Hermes conversations, 4 × 3 turns per cell, thinking high and off, 1, 2 and 4 at once.",
}


def notebook(config: str, phase: str) -> dict:
    """The notebook for one config and phase, as nbformat 4 JSON."""
    cfg = servers.CONFIGS[config]
    cells = [
        _md(
            f"# {config}: {phase}\n\n"
            f"{cfg.note}.\n\n"
            f"{PHASE_NOTES[phase]}\n\n"
            "Runs this phase's unfinished units on a freshly started server, then prints the table. "
            "Normally run by `bench/run_queue.py`, which sets the repetition. Production must be down "
            "(`ops/ops.sh down`). Design: `docs/Qwen4 - Benchmark v2 Design.md`, sections 3 and 5."
        ),
        _code(f'CONFIG = "{config}"\nPHASE = "{phase}"', tags=["parameters"]),
        _code(
            "import os\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            "sys.path.insert(0, str(Path.cwd().resolve().parents[1]))  # qwen4/, from notebooks/<config>/\n"
            "from bench import units\n\n"
            'REP = int(os.environ.get("BENCH_REP", "1"))\n'
            'CELLS = [c for c in os.environ.get("BENCH_CELLS", "").split(",") if c] or None\n'
            'QUIET_PRODUCTION = os.environ.get("BENCH_QUIET_PRODUCTION", "1") != "0"\n'
            'print(CONFIG, PHASE, "repetition", REP, "cells", CELLS or "all")'
        ),
        _code(
            "result = units.run_phase(CONFIG, PHASE, REP, CELLS, QUIET_PRODUCTION)\n"
            "print(f\"ran {len(result['done'])}, already done {len(result['skipped'])}, stopped {result['stopped']}\")"
        ),
        _code("print(units.format_table(units.phase_table(CONFIG, PHASE, REP, CELLS)))"),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "id": _id(text), "metadata": {}, "source": text.splitlines(keepends=True)}


def _code(text: str, tags: list[str] | None = None) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": _id(text),
        "metadata": {"tags": tags} if tags else {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def _id(text: str) -> str:
    """A stable cell id, so regenerating a notebook doesn't change it for nothing."""
    return hashlib.sha1(text.encode()).hexdigest()[:8]


def write_all(root: Path = NOTEBOOKS) -> list[Path]:
    """Write every config's phase notebooks under ``root``. Returns the paths written."""
    paths = []
    for config in servers.CONFIGS:
        for phase in units.phases_for(config):
            p = root / config / f"{phase}.ipynb"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(notebook(config, phase), indent=1) + "\n")
            paths.append(p)
    return paths


if __name__ == "__main__":
    for p in write_all():
        print(p.relative_to(NOTEBOOKS.parent))
