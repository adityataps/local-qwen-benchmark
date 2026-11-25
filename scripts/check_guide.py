#!/usr/bin/env python3
"""Check the plain-language results guide.

Usage (from the repo root):
    python3 -I scripts/check_guide.py docs/guide/*.md README.md results/README.md

Exits non-zero when
  (a) a relative Markdown link (or its #anchor, for .md targets) does not resolve;
  (b) a decimal number (one or more decimal places) in a checked file appears in
      none of the sources below and is not in DERIVED (whitelist with derivation);
  (c) a docs/guide/ page contains machine-path text.

Number sources:
  results/**/README.md, results/**/*.json, docs/*.md (as text), JSON numbers
  rounded to the guide number's decimal places (1 or 2 dp only), and the
  author's vault Research note (top-level or Archive/ location).
"""
import json
import re
import sys
from pathlib import Path

REPO = Path.cwd()
VAULT_POST = (Path.home() / 'Local' / 'Obsidian Vault' / 'Personal' / 'Blog'
              / 'Two Agents, One Qwen - Batching vs MTP on a Mac Studio')
RESEARCH_CANDIDATES = [
    VAULT_POST / 'Qwen benchmark - Research.md',
    VAULT_POST / 'Archive' / 'Qwen benchmark - Research.md',
]

# Derived values used in the guide that are not printed in any source.
# Values with >=1 decimal place are enforced; integers are listed for the record.
DERIVED = {
    # Enforced (decimal) entries.
    '1.74': 'warm ratio: 93.43 / 53.56 tok/s = 1.744 (same as 152.95 / 87.68 s)',
    '27.6': 'MTPLX MTP mean single TTFT: (24.75 + 30.36) / 2 = 27.555 s',
    '23.4': 'oMLX AR mean single TTFT: (21.12 + 25.67) / 2 = 23.395 s',
    # Integer / percentage / range entries: not matched by the number regex,
    # listed so every derived figure in the guide has a recorded derivation.
    '441': 'MTPLX MTP cold prefill estimate: 27.555 s x 16 jobs = 440.9 s',
    '374': 'oMLX AR cold prefill estimate: 23.395 s x 16 jobs = 374.3 s',
    '76%': '440.9 / 580.64 s = 0.759',
    '69%': '374.3 / 545.50 s = 0.686',
    '69-76%': 'cold prefill share range from the two estimates above',
    '16%': 'cold oMLX AR C1 -> C4 drop: 1 - 12.60 / 15.01 = 0.161',
    '19%': 'cold oMLX MTP C1 -> C4 drop: 1 - 12.74 / 15.71 = 0.189',
    '24%': 'warm C1 oMLX MTP over AR: 55.49 / 44.64 = 1.243',
    'accept 65%/62%/69% warm': 'oMLX head accepted/examined, warm #4: 3630/5618 = 0.646, 317/508 = 0.624, 97/141 = 0.688',
    'accept ~65% cold': 'oMLX head accepted/examined, cold #4: 10656/16308 = 0.653 (C1), 7474/11567 = 0.646 (C4)',
    'near two-thirds': 'same acceptance ratios, 0.62-0.69',
    '8192': '16 jobs x 512-token cap',
    '12-16 tok/s': 'cold backlog range 12.20 (Ollama C2) to 15.71 (oMLX MTP C1)',
    '39-73 tok/s': 'single-stream decode range 38.72 (MTPLX AR openclaw) to 73.36 (MTPLX MTP plain)',
    '47-51 -> 60-73 tok/s': 'oMLX AR singles 47.38-51.09 vs oMLX MTP singles 60.35-72.51',
    '21-32 s prefill': 'single-request TTFT range 21.12 (oMLX AR hermes) to 31.62 (Ollama openclaw)',
    '8-13 s decode': '512 tokens / 66.84 tok/s = 7.7 s to 512 / 38.72 = 13.2 s',
    'a fifth to a quarter': 'kernel A/B makespan cut: 1 - 646.69/796.74 = 0.19 (C4) to 1 - 542.96/719.54 = 0.25 (C1)',
    'about half the makespan': 'queue-inclusive median TTFT / makespan, e.g. 324.77 / 638.58 = 0.51',
}

NUM = re.compile(r'(?<![\w.])\d[\d,]*(?:\.\d+)+(?![\w])')
LINK = re.compile(r'!?\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)')
HEADING = re.compile(r'^#{1,6}\s+(.*?)\s*#*\s*$', re.M)
FENCE = re.compile(r'```.*?```', re.S)
PRIVATE = [re.compile(p) for p in (r'/Users/', r'~/', r'/private/', r'\.local/share')]


def norm(tok):
    return tok.replace(',', '')


def collect_sources():
    texts, jsons = [], []
    for p in sorted(REPO.glob('results/**/README.md')):
        texts.append(p)
    for p in sorted(REPO.glob('docs/*.md')):
        texts.append(p)
    research = next((p for p in RESEARCH_CANDIDATES if p.exists()), None)
    if research is None:
        sys.exit('Research note not found at: ' + ', '.join(map(str, RESEARCH_CANDIDATES)))
    texts.append(research)
    for p in sorted(REPO.glob('results/**/*.json')):
        jsons.append(p)
    text_tokens = set()
    for p in texts + jsons:
        text_tokens.update(norm(t) for t in NUM.findall(p.read_text(encoding='utf-8')))
    rounded = {1: set(), 2: set()}

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            for k in rounded:
                rounded[k].add(f'{x:.{k}f}')
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for p in jsons:
        walk(json.loads(p.read_text(encoding='utf-8')))
    return text_tokens, rounded, texts + jsons


def slug(heading):
    h = re.sub(r'[`*_]', '', heading).strip().lower()
    h = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', h)
    h = re.sub(r'[^\w\- ]', '', h)
    return h.replace(' ', '-')


def anchors(path):
    text = FENCE.sub('', path.read_text(encoding='utf-8'))
    seen, out = {}, set()
    for h in HEADING.findall(text):
        s = slug(h)
        n = seen.get(s, 0)
        out.add(s if n == 0 else f'{s}-{n}')
        seen[s] = n + 1
    return out


def check_links(path, text, errors):
    for target in LINK.findall(text):
        if re.match(r'^[a-z][a-z0-9+.-]*:', target, re.I):
            continue
        file_part, _, frag = target.partition('#')
        dest = path if not file_part else (path.parent / file_part).resolve()
        if not dest.exists():
            errors.append(f'{path}: broken link -> {target}')
            continue
        if frag and dest.suffix == '.md' and frag not in anchors(dest):
            errors.append(f'{path}: missing anchor -> {target}')


def main(argv):
    files = [Path(a) for a in argv]
    if not files:
        print('no files given')
        return 0
    text_tokens, rounded, sources = collect_sources()
    errors, used_derived, checked = [], set(), 0
    for f in files:
        text = f.read_text(encoding='utf-8')
        check_links(f.resolve(), text, errors)
        # Path check applies to the new guide pages only; the existing root README
        # already names its own checkout path and is not rewritten by this task.
        for pat in (PRIVATE if 'docs/guide/' in str(f.resolve()) else []):
            for m in pat.finditer(text):
                errors.append(f'{f}: machine-path text {m.group(0)!r}')
        for tok in NUM.findall(text):
            n = norm(tok)
            checked += 1
            if n in DERIVED:
                used_derived.add(n)
                continue
            if n in text_tokens:
                continue
            parts = n.split('.')
            if len(parts) == 2 and len(parts[1]) in rounded and n in rounded[len(parts[1])]:
                continue
            errors.append(f'{f}: number {tok} not found in sources and not whitelisted')
    print(f'checked {len(files)} files, {checked} decimal numbers, against {len(sources)} source files')
    print('derived (whitelisted) decimals used:', ', '.join(sorted(used_derived)) or 'none')
    for e in errors:
        print('ERROR', e)
    print('OK' if not errors else f'{len(errors)} problem(s)')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
