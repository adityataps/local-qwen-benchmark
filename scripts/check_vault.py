"""Verify the Qwen post folder in the Obsidian vault after build_vault_pages.py.

Usage: python3 -I scripts/check_vault.py [--hashes FILE]

Checks, for every note in the post folder (recursively) plus Blog Index.md:
  * each [[target]] / ![[target]] resolves to exactly one vault file: `<target>.md` for
    notes, or `<target>` for attachments whose name carries an extension. Alias, ^block
    and fenced code are ignored; a #heading must exist in the target note.
  * no alias pipe is left unescaped inside a table row (it would split the cell).
  * the archived supporting notes live in Archive/, not at the folder top level.
  * with --hashes, each archived note matches a `sha256  filename` line in FILE.
Exit 0 when clean, 1 otherwise. The heading rule matches build_vault_pages.py by
construction; it cannot prove how Obsidian itself normalises headings.
"""

import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

VAULT = Path.home() / "Local/Obsidian Vault"
BLOG = VAULT / "Personal/Blog"
POST = BLOG / "Two Agents, One Qwen - Batching vs MTP on a Mac Studio"
ARCHIVED = [
    "Qwen benchmark - Experiment results.md",
    "Qwen benchmark - Final comparison.md",
    "Qwen benchmark - Remaining tests.md",
    "Qwen benchmark - Research.md",
    "Qwen benchmark - Warm replications and agent validation.md",
]
LINK = re.compile(r"!?\[\[([^\]]+)\]\]")
FENCE = re.compile(r"^```.*?^```", re.S | re.M)
ATTACHMENT_EXT = re.compile(r"\.[A-Za-z0-9]{2,5}$")


def index_vault() -> dict[str, list[Path]]:
    names: dict[str, list[Path]] = defaultdict(list)
    for path in VAULT.rglob("*"):
        if path.is_file() and ".obsidian" not in path.parts and ".trash" not in path.parts:
            names[path.name].append(path)
    return names


def link_target(raw: str) -> str:
    target = re.split(r"\\?[|#^]", raw, maxsplit=1)[0].strip()
    return target.rsplit("/", 1)[-1]


def safe_heading(heading: str) -> str:
    """Heading text as Obsidian links spell it (link-breaking characters become spaces)."""
    return re.sub(r"\s+", " ", re.sub(r"[#|^:\[\]]", " ", heading)).strip()


def headings_of(note: Path) -> set[str]:
    text = FENCE.sub("", note.read_text())
    return {safe_heading(m) for m in re.findall(r"^#{1,6}\s+(.*)$", text, re.M)}


def check_links(names: dict[str, list[Path]]) -> list[str]:
    problems = []
    notes = sorted(POST.rglob("*.md")) + [BLOG / "Blog Index.md"]
    for note in notes:
        text = FENCE.sub("", note.read_text())
        for raw in LINK.findall(text):
            target = link_target(raw)
            if not target:  # same-page [[#Heading]]
                hits = [note]
            else:
                is_attachment = ATTACHMENT_EXT.search(target) and not target.endswith(".md")
                hits = names.get(target if is_attachment else f"{target}.md", [])
            if len(hits) != 1:
                state = "missing" if not hits else f"ambiguous ({len(hits)})"
                problems.append(f"{note.relative_to(BLOG)}: [[{raw}]] {state}")
                continue
            heading = re.split(r"\\?[|^]", raw.partition("#")[2], maxsplit=1)[0].strip() if "#" in raw else ""
            if heading and safe_heading(heading) not in headings_of(hits[0]):
                problems.append(f"{note.relative_to(BLOG)}: [[{raw}]] heading not found")
        for number, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("|") and re.search(r"\[\[[^\]]*(?<!\\)\|", line):
                problems.append(f"{note.relative_to(BLOG)}:{number}: unescaped alias pipe in table row")
    return problems


def check_archive(hashes: Path | None) -> list[str]:
    problems = []
    expected = {}
    if hashes:
        for line in hashes.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            expected[name] = digest
    for name in ARCHIVED:
        path = POST / "Archive" / name
        if not path.is_file():
            problems.append(f"archived note missing: Archive/{name}")
        elif name in expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected[name]:
            problems.append(f"archived note changed: Archive/{name}")
        if (POST / name).exists():
            problems.append(f"note still at top level: {name}")
    return problems


def main(argv: list[str]) -> int:
    hashes = Path(argv[argv.index("--hashes") + 1]) if "--hashes" in argv else None
    problems = check_links(index_vault()) + check_archive(hashes)
    for problem in problems:
        print(problem)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
