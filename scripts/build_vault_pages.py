"""Copy docs/guide/*.md into the Obsidian post folder as wikilinked vault notes.

Repo pages stay canonical; rerun this after editing them. Conversions:
  guide-to-guide links  -> [[Qwen benchmark - X#Heading|text]]
  same-page anchors     -> [[#Heading|text]]
  results images        -> ![[<vault attachment>]] when one exists, else a GitHub link
  any other repo path   -> GitHub URL on main
"""

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GUIDE = REPO / "docs/guide"
POST_NAME = "Two Agents, One Qwen - Batching vs MTP on a Mac Studio"
POST = Path.home() / "Local/Obsidian Vault/Personal/Blog" / POST_NAME
GITHUB = "https://github.com/adityataps/local-qwen-benchmark/blob/main/"

PAGES = {  # repo file -> (vault basename, frontmatter type)
    "README.md": ("Qwen benchmark - Overview", "overview"),
    "findings.md": ("Qwen benchmark - Findings", "findings"),
    "results.md": ("Qwen benchmark - Results tables", "results"),
    "background.md": ("Qwen benchmark - Background", "research"),
}
ATTACHMENTS = {
    "results/2026-11-24-final-comparison/throughput.png": "Qwen benchmark 2026-11-24 - throughput.png",
    "results/2026-11-24-final-comparison/warm-throughput.png": "Qwen benchmark 2026-11-24 - warm-throughput.png",
    "results/2026-11-24-warm-replication/throughput.png": "Qwen benchmark 2026-11-24 - warm-replication.png",
}
ARCHIVED = [
    ("Qwen benchmark - Final comparison", "cold matrix, pairs, quality and counters as exported on Nov 24"),
    ("Qwen benchmark - Warm replications and agent validation", "three-run warm replay and the passed agent rerun"),
    ("Qwen benchmark - Experiment results", "results index and the earlier kernel/repair reports"),
    ("Qwen benchmark - Research", "the Nov 20–24 chronology, including the original short-prompt probe"),
    ("Qwen benchmark - Remaining tests", "completed checklist and optional extensions"),
]
LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]*)\)")
FENCE = re.compile(r"^```.*?^```", re.S | re.M)


def slug(heading: str) -> str:
    text = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return text.replace(" ", "-")


def heading_map(text: str) -> dict[str, str]:
    mapping, seen = {}, {}
    for line in FENCE.sub("", text).splitlines():
        match = re.match(r"#{1,6}\s+(.*)", line)
        if match:
            heading = match.group(1).strip()
            base = slug(heading)
            count = seen.get(base, 0)
            seen[base] = count + 1
            mapping[base if count == 0 else f"{base}-{count}"] = heading
    return mapping


def convert_link(match: re.Match, source: str, headings: dict[str, dict[str, str]]) -> str:
    bang, label, target = match.groups()
    path, _, anchor = target.partition("#")
    if target.startswith(("http://", "https://", "mailto:")):
        return match.group(0)
    if not path or path in PAGES:
        page = path or source
        heading = headings[page].get(anchor, "") if anchor else ""
        if anchor and not heading:
            raise SystemExit(f"{source}: unresolved anchor {target}")
        note = "" if not path else PAGES[page][0]
        heading = re.sub(r"\s+", " ", re.sub(r"[#|^:\[\]]", " ", heading)).strip()  # Obsidian link-safe
        ref = f"{note}#{heading}" if heading else note
        return f"[[{ref}|{label}]]" if label else f"[[{ref}]]"
    repo_path = (GUIDE / path).resolve().relative_to(REPO).as_posix()
    if bang and repo_path in ATTACHMENTS:
        return f"![[{ATTACHMENTS[repo_path]}]]"
    url = GITHUB + repo_path + (f"#{anchor}" if anchor else "")
    return f"[{label or repo_path}]({url})"


def convert(source: str, headings: dict[str, dict[str, str]]) -> str:
    text = (GUIDE / source).read_text()
    parts, last = [], 0
    for fence in FENCE.finditer(text):  # never rewrite inside code fences
        parts.append(LINK.sub(lambda m: convert_link(m, source, headings), text[last : fence.start()]))
        parts.append(fence.group(0))
        last = fence.end()
    parts.append(LINK.sub(lambda m: convert_link(m, source, headings), text[last:]))
    # Inside table rows an alias pipe would split the cell; Obsidian accepts [[note\|alias]].
    body = "\n".join(
        re.sub(r"\[\[([^\]|]+)\|", r"[[\1\\|", line) if line.lstrip().startswith("|") else line
        for line in "".join(parts).split("\n")
    )
    name, kind = PAGES[source]
    title = name.replace("Qwen benchmark - ", "Qwen benchmark — ")
    body = re.sub(r"\A# .*\n", "", body, count=1).lstrip("\n")
    header = (
        f"---\ncreated: '2026-11-24'\nmodified: '2026-11-24'\ntags:\n  - blog\n  - llm\n  - benchmarks\n"
        f"status: guide\ntype: {kind}\npost: \"[[{POST_NAME}]]\"\n---\n\n# {title}\n\n"
        f"Post: [[{POST_NAME}]] · Canonical copy: [docs/guide/{source}]({GITHUB}docs/guide/{source})\n\n"
    )
    if source == "README.md":
        archived = "\n".join(f"- [[{note}]] — {what}" for note, what in ARCHIVED)
        body += (
            "\n## Evidence trail (archived notes)\n\n"
            "The original working notes are preserved unchanged in `Archive/`. They are dense and "
            "chronological; use them to trace a number back to its export.\n\n" + archived + "\n"
        )
    return header + body


def main() -> int:
    headings = {page: heading_map((GUIDE / page).read_text()) for page in PAGES}
    outputs = {PAGES[page][0]: convert(page, headings) for page in PAGES}
    if "--write" not in sys.argv:
        for name, text in outputs.items():
            print(f"{name}: {len(text)} chars, {text.count('[[')} wikilinks")
        return 0
    for name, text in outputs.items():
        (POST / f"{name}.md").write_text(text)
        print(f"wrote {name}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
