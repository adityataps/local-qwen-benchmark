"""Phase 5: build the task fixtures (deterministic) and the answer key.

  python3 -I phase5/make_fixtures.py [--out phase5/fixtures]

Fixtures are public or synthetic only:
  omlx/     a copy of the oMLX 0.8.5 package source (public), for tasks 1-3, without AGENTS.md
  t4/       a synthetic server log with one real crash and benign red-herring errors
  t5/, t6/  a small synthetic Python package (latbin) with unittest tests; t5 has one bug,
            t6 is bug-free and gets a --json flag added (hidden tests in hidden/t6_test_json.py)
  t7/       a synthetic CSV of request latencies
  t8/       three config files with exactly one conflicting setting
The answer key is written to <out>/answers.json and is never copied into a task's work dir.
"""

import argparse
import json
import random
import shutil
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
OMLX_SRC = Path.home() / ".local/share/llm-serving-trial/omlx-085/src"


def omlx_copy(out):
    dst = out / "omlx"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(OMLX_SRC / "omlx", dst / "omlx", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in ("README.md", "pyproject.toml", "LICENSE"):
        shutil.copy2(OMLX_SRC / f, dst / f)
    py = sorted(p for p in (dst / "omlx").rglob("*.py"))
    lines = sum(p.read_bytes().count(b"\n") for p in py)
    return {"t3": {"files": len(py), "lines": lines}}


def t4_log(out):
    rng = random.Random(4)
    d = out / "t4"
    d.mkdir(parents=True, exist_ok=True)
    lines, t = [], 0.0

    def emit(level, msg):
        nonlocal t
        t += rng.uniform(0.05, 2.5)
        h, m, s = 9 + int(t // 3600), int(t % 3600 // 60), t % 60
        lines.append(f"2026-11-28 {h:02d}:{m:02d}:{s:06.3f} {level:<7} {msg}")

    emit("INFO", "omlx.server - Starting oMLX server on 127.0.0.1:8002")
    emit("INFO", "omlx.cache.paged_ssd_cache - SSD cache dir /Volumes/scratch/omlx-cache (max 50.0 GB)")
    emit("INFO", "omlx.engine_pool - Loaded model Qwen-demo-30B in 41.2s")
    first_root = None
    for i in range(420):
        r = rng.random()
        rid = f"req-{1000 + i}"
        if i in (57, 133, 201):
            emit(
                "ERROR",
                f"omlx.server - {rid}: client disconnected during stream (BrokenPipeError: [Errno 32] Broken pipe)",
            )
            emit("INFO", f"omlx.server - {rid}: request cancelled, KV blocks released")
        elif i == 166:
            emit("ERROR", f"omlx.api.utils - {rid}: invalid tool schema from client (missing 'type'); returned 400")
        elif i == 288:
            emit("WARNING", "omlx.cache.paged_ssd_cache - SSD cache at 49.1/50.0 GB, evicting cold blocks")
        elif i == 349:
            emit("INFO", f"omlx.cache.paged_ssd_cache - {rid}: writing 64 blocks to SSD cache")
            emit(
                "ERROR",
                f"omlx.cache.paged_ssd_cache - {rid}: block write failed: OSError: [Errno 28] No space left on device: "
                "'/Volumes/scratch/omlx-cache/blk/7f/7f3a91.safetensors.tmp'",
            )
            first_root = len(lines)
            emit("WARNING", f"omlx.cache.paged_ssd_cache - {rid}: retrying block write without SSD offload")
        elif i > 349 and i % 9 == 0:
            emit(
                "ERROR",
                f"omlx.cache.paged_ssd_cache - {rid}: block write failed: OSError: [Errno 28] No space left on device",
            )
        elif r < 0.55:
            emit(
                "INFO",
                f"omlx.server - {rid}: POST /v1/chat/completions 200 prompt={rng.randint(800, 52000)} "
                f"cached={rng.randint(0, 50000)} gen={rng.randint(20, 1400)}",
            )
        elif r < 0.75:
            emit("DEBUG", f"omlx.scheduler - batch step: active={rng.randint(1, 4)} queued={rng.randint(0, 2)}")
        else:
            emit("INFO", f"omlx.cache.prefix_cache - {rid}: prefix hit {rng.randint(0, 100)}%")
    emit(
        "ERROR", "omlx.engine.batched - unrecoverable error in decode loop: OSError: [Errno 28] No space left on device"
    )
    emit("CRITICAL", "omlx.server - engine crashed; shutting down")
    lines += [
        "Traceback (most recent call last):",
        '  File "omlx/engine/batched.py", line 1874, in _decode_loop',
        "    self._cache.flush_pending()",
        '  File "omlx/cache/paged_ssd_cache.py", line 2211, in flush_pending',
        "    os.replace(tmp, final)",
        "OSError: [Errno 28] No space left on device",
    ]
    (d / "server.log").write_text("\n".join(lines) + "\n")
    return {"t4": {"line": first_root, "keywords": ["space", "disk", "full", "enospc", "errno 28"]}}


LATBIN_STATS_BUGGY = '''"""Latency summary helpers."""
import math


def percentile(values, p):
    """Nearest-rank percentile: the smallest value with at least p% of the data at or below it."""
    if not values:
        raise ValueError("no values")
    xs = sorted(values)
    k = int(p / 100 * len(xs))
    return xs[min(k, len(xs) - 1)]


def summary(values):
    return {"count": len(values), "p50": percentile(values, 50), "p90": percentile(values, 90), "max": max(values)}
'''
LATBIN_STATS_FIXED = LATBIN_STATS_BUGGY.replace(
    "k = int(p / 100 * len(xs))\n    return xs[min(k, len(xs) - 1)]",
    "k = max(1, math.ceil(p / 100 * len(xs)))\n    return xs[k - 1]",
)
LATBIN_CLI = '''"""Usage: python3 -m latbin.cli FILE.csv   (one latency in ms per line, optional header)"""
import sys

from latbin.stats import summary


def read(path):
    out = []
    for line in open(path):
        line = line.strip()
        if line and not line[0].isalpha():
            out.append(float(line))
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    s = summary(read(argv[0]))
    print(f"count {s['count']}  p50 {s['p50']:g}  p90 {s['p90']:g}  max {s['max']:g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''
LATBIN_TESTS = """import unittest

from latbin.stats import percentile, summary


class TestPercentile(unittest.TestCase):
    def test_median_of_ten(self):
        self.assertEqual(percentile(list(range(1, 11)), 50), 5)

    def test_p90_of_ten(self):
        self.assertEqual(percentile(list(range(1, 11)), 90), 9)

    def test_single_value(self):
        self.assertEqual(percentile([7.0], 90), 7.0)

    def test_p100_is_max(self):
        self.assertEqual(percentile([3, 1, 2], 100), 3)

    def test_summary_keys(self):
        self.assertEqual(sorted(summary([1, 2, 3])), ["count", "max", "p50", "p90"])


if __name__ == "__main__":
    unittest.main()
"""
HIDDEN_T6 = """import io, json, os, sys, tempfile, unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.getcwd())
from latbin import cli


class TestJsonFlag(unittest.TestCase):
    def run_cli(self, args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(args)
        return rc, buf.getvalue()

    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".csv")
        with os.fdopen(fd, "w") as fh:
            fh.write("latency_ms\\n" + "\\n".join(str(x) for x in range(1, 11)) + "\\n")

    def test_json_output(self):
        rc, out = self.run_cli([self.path, "--json"])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out), {"count": 10, "p50": 5.0, "p90": 9.0, "max": 10.0})

    def test_flag_before_file(self):
        rc, out = self.run_cli(["--json", self.path])
        self.assertEqual(json.loads(out)["count"], 10)

    def test_text_output_unchanged(self):
        rc, out = self.run_cli([self.path])
        self.assertEqual(out.strip(), "count 10  p50 5  p90 9  max 10")


if __name__ == "__main__":
    unittest.main()
"""


def latbin(out):
    for name, stats in (("t5", LATBIN_STATS_BUGGY), ("t6", LATBIN_STATS_FIXED)):
        d = out / name
        (d / "latbin").mkdir(parents=True, exist_ok=True)
        (d / "tests").mkdir(exist_ok=True)
        (d / "latbin/__init__.py").write_text("")
        (d / "latbin/stats.py").write_text(stats)
        (d / "latbin/cli.py").write_text(LATBIN_CLI)
        (d / "tests/__init__.py").write_text("")
        (d / "tests/test_stats.py").write_text(LATBIN_TESTS)
        (d / "README.md").write_text("# latbin\n\nTiny latency summaries. Run the tests with `python3 -m unittest`.\n")
    hidden = out / "hidden"
    hidden.mkdir(exist_ok=True)
    (hidden / "t6_test_json.py").write_text(HIDDEN_T6)
    return {}


def t7_csv(out):
    rng = random.Random(7)
    d = out / "t7"
    d.mkdir(parents=True, exist_ok=True)
    models = {"qwen4-35b": (900, 0.45), "qwen3.8-125b": (2100, 0.5), "gemma4-e4b": (260, 0.35)}
    rows, ok = ["ts,model,status,latency_ms"], {m: [] for m in models}
    for i in range(900):
        m = rng.choice(list(models))
        mu, sig = models[m]
        lat = round(rng.lognormvariate(0, sig) * mu, 1)
        status = 200 if rng.random() > 0.06 else rng.choice([429, 500, 504])
        rows.append(f"2026-11-30T{10 + i // 360:02d}:{i // 6 % 60:02d}:{i % 6 * 10:02d},{m},{status},{lat}")
        if status == 200:
            ok[m].append(lat)
    (d / "requests.csv").write_text("\n".join(rows) + "\n")
    key = {}
    for m, xs in ok.items():
        q = statistics.quantiles(xs, n=10, method="inclusive")
        key[m] = {"n": len(xs), "p50": round(statistics.median(xs), 1), "p90": round(q[8], 1)}
    return {"t7": key}


def t8_configs(out):
    d = out / "t8"
    d.mkdir(parents=True, exist_ok=True)
    (d / "server.toml").write_text("""# inference server
[server]
host = "127.0.0.1"
port = 8002
max_concurrent_requests = 4

[model]
name = "Qwen4-35B-A3B"
max_context_window = 65536
max_tokens = 16384
""")
    (d / "gateway.yaml").write_text("""# agent gateway
provider:
  base_url: http://127.0.0.1:8002/v1
  model: Qwen4-35B-A3B
  timeout_seconds: 600
limits:
  max_parallel_sessions: 4
  context_window: 131072
  compaction_threshold: 0.8
  max_output_tokens: 8192
""")
    (d / "proxy.env").write_text("""# reverse proxy in front of the server
UPSTREAM=http://127.0.0.1:8002
UPSTREAM_TIMEOUT_SECONDS=900
MAX_BODY_MB=64
MAX_CONNECTIONS=8
""")
    return {
        "t8": {
            "must_mention_any": [["131072", "128k", "128 k", "131,072"], ["65536", "64k", "64 k", "65,536"]],
            "file": "gateway.yaml",
        }
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "fixtures"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    key = {
        "t1": {"value": "256", "file": "scheduler.py", "name_any": ["SchedulerConfig", "paged_cache_block_size"]},
        "t2": {"func": "merge_reasoning_effort_chat_template_kwargs", "file": "utils.py", "also": "enable_thinking"},
    }
    for f in (omlx_copy, t4_log, latbin, t7_csv, t8_configs):
        key.update(f(out))
    (out / "answers.json").write_text(json.dumps(key, indent=1))
    print(json.dumps(key, indent=1))


if __name__ == "__main__":
    main()
