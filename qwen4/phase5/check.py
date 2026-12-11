"""Phase 5: score one task run.

  python3 -I phase5/check.py <task-id> <work-dir> <answer-file>

The answer key is phase5/fixtures/answers.json (from make_fixtures.py). Prints a JSON verdict:
{"task": ..., "pass": bool, "why": "..."}. The work dir is the agent's sandbox copy after the run;
the answer file holds the agent's final reply text. "Do not change any files" tasks also fail if
the fixture was changed.
"""

import filecmp
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures"
KEY = json.loads((FIX / "answers.json").read_text()) if (FIX / "answers.json").exists() else {}
FIXTURE = {"t1": "omlx", "t2": "omlx", "t3": "omlx", "t4": "t4", "t5": "t5", "t6": "t6", "t7": "t7", "t8": "t8"}
READ_ONLY = {"t1", "t2", "t3", "t4"}


def numbers(text):
    return {int(x.replace(",", "")) for x in re.findall(r"(?<![\w.])\d(?:[\d,]*\d)?(?!\w|\.\d)", text)}


def changed(work, fixture, ignore=()):
    """Files added, removed or modified in work relative to the fixture (ignoring caches and the given names)."""
    skip = {"__pycache__", ".DS_Store", *ignore}
    out = []

    def walk(c):
        out.extend(f"+{Path(c.right).name}/{x}" for x in c.right_only if x not in skip)
        out.extend(f"-{Path(c.left).name}/{x}" for x in c.left_only if x not in skip)
        out.extend(f"~{x}" for x in c.diff_files)
        for name, sub in c.subdirs.items():
            if name not in skip:
                walk(sub)

    walk(filecmp.dircmp(fixture, work, ignore=list(skip)))
    return out


def unittest_ok(work, extra=None):
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp) / "w"
        shutil.copytree(work, w, ignore=shutil.ignore_patterns("__pycache__"))
        cmd = [sys.executable, "-m", "unittest", "-q"]
        if extra:
            shutil.copy2(extra, w / "tests" / Path(extra).name)
            cmd = [sys.executable, "-m", "unittest", "-q", f"tests.{Path(extra).stem}"]
        p = subprocess.run(cmd, cwd=w, capture_output=True, text=True, timeout=120)
        return p.returncode == 0, (p.stderr or p.stdout).strip().splitlines()[-1:] or [""]


def check(task, work, answer):
    work, a = Path(work), answer
    al = a.lower()
    k = KEY.get(task, {})
    if task in READ_ONLY:
        diff = changed(work, FIX / FIXTURE[task])
        if diff:
            return False, f"changed files: {diff[:5]}"
    if task == "t1":
        ok = int(k["value"]) in numbers(a) and k["file"] in a and any(n in a for n in k["name_any"])
        return (
            ok,
            "value, file and name"
            if ok
            else "missing value 256, scheduler.py or SchedulerConfig/paged_cache_block_size",
        )
    if task == "t2":
        ok = k["func"] in a and k["file"] in a and k["also"] in a
        return ok, "function, file and setting" if ok else "missing function, utils.py or enable_thinking"
    if task == "t3":
        ns = numbers(a)
        files_ok = k["files"] in ns
        lines_ok = any(abs(n - k["lines"]) <= max(5, k["lines"] * 0.001) for n in ns)
        return (
            files_ok and lines_ok,
            f"files {'ok' if files_ok else 'wrong'} ({k['files']}), lines {'ok' if lines_ok else 'wrong'} ({k['lines']})",
        )
    if task == "t4":
        ok_line = k["line"] in numbers(a)
        ok_cause = any(w in al for w in k["keywords"])
        return (
            ok_line and ok_cause,
            f"line {'ok' if ok_line else 'wrong'} ({k['line']}), cause {'ok' if ok_cause else 'wrong'}",
        )
    if task == "t5":
        tests_changed = changed(work / "tests", FIX / "t5/tests")
        if tests_changed:
            return False, f"tests modified: {tests_changed[:3]}"
        ok, last = unittest_ok(work)
        return ok, f"unittest: {last[0]}"
    if task == "t6":
        ok1, last1 = unittest_ok(work)
        ok2, last2 = unittest_ok(work, FIX / "hidden/t6_test_json.py")
        return ok1 and ok2, f"existing tests: {last1[0]}; hidden tests: {last2[0]}"
    if task == "t7":
        f = work / "out.json"
        if not f.exists():
            return False, "no out.json"
        try:
            got = json.loads(f.read_text())
        except ValueError as e:
            return False, f"out.json not valid JSON: {e}"
        bad = []
        for m, want in k.items():
            g = got.get(m) or {}
            if g.get("n") != want["n"]:
                bad.append(f"{m}.n {g.get('n')} != {want['n']}")
            for q in ("p50", "p90"):
                if not isinstance(g.get(q), (int, float)) or abs(g[q] - want[q]) > 0.11:
                    bad.append(f"{m}.{q} {g.get(q)} != {want[q]}")
        if set(got) != set(k):
            bad.append(f"models {sorted(got)}")
        return not bad, "all values match" if not bad else "; ".join(bad[:4])
    if task == "t8":
        f = work / "NOTE.md"
        if not f.exists():
            return False, "no NOTE.md"
        note = f.read_text().lower()
        cfg = changed(work, FIX / "t8", ignore=("NOTE.md",))
        if cfg:
            return False, f"config files changed: {cfg}"
        ok = all(any(v in note for v in group) for group in k["must_mention_any"]) and k["file"] in note
        return (
            ok,
            "conflict named with both values and the file" if ok else "note misses 131072 vs 65536 or gateway.yaml",
        )
    return False, "unknown task"


def main():
    task, work, ans = sys.argv[1:4]
    answer = Path(ans).read_text() if Path(ans).exists() else ""
    try:
        ok, why = check(task, work, answer)
    except Exception as e:  # a checker crash is a failed run, recorded with its reason
        ok, why = False, f"checker error: {type(e).__name__}: {e}"
    print(json.dumps({"task": task, "pass": bool(ok), "why": why}))


if __name__ == "__main__":
    main()
