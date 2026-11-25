# Digestible results guide — design

**Intent.** The benchmark evidence is spread across six dense, hedged Obsidian notes and five result READMEs. The author is writing a blog post and needs a plain-language path through it: what each trial was, how to read the numbers, and what the results mean. Existing material stays intact as the evidence trail.

**Goals.** A four-page guide (overview, findings, results tables, background) in both the repo and the vault; clear "start here" entry points.

**Non-goals.** No new measurements, no rewriting of existing notes or result READMEs, no blog prose.

**Anti-goals.** Losing provenance; copying private prompt/answer material; breaking wikilinks or GitHub links; introducing numbers not present in committed `results/` snapshots.

**Constraints.** Vault `Personal/Blog/AGENTS.md`: keep the draft basename, unique descriptive basenames, preserve original writing/provenance, attachments in `Attachments/`, vault never pushed. Export scripts reference note paths by filename.

## Approaches

- **A — Additive guide + archive (chosen).** New guide pages; existing supporting notes moved unchanged into `Archive/`. Preserves everything and fits vault rules.
- **B — Rewrite in place.** Fewer notes, but violates the preserve-provenance rule. Rejected.

## Decided

Repo, canonical (`docs/guide/`):
- `README.md` — overview: one-paragraph story, trial timeline table, glossary of configuration IDs/terms, how to read the numbers (8192-token cap, prefill share), page map.
- `findings.md` — the six findings with mechanisms, anomalous rows, caveats, suggested post outline.
- `results.md` — deduplicated final numbers: cold matrix, three-run warm, pairs, singles, quality, speculation counters, native-kernel A/B, MTP repair diagnostics; one "how to read" line per table.
- `background.md` — batching vs MTP, prefill vs decode, Ollama serialization, checkpoint portability, MTP metadata + norm repairs, cache-isolation flaw in the first run.

Vault, same content with wikilinks/embeds: `Qwen benchmark - Overview`, `- Findings`, `- Results tables`, `- Background`. Five existing supporting notes move to `Archive/` unchanged. The draft gets only a "Start here" callout; `Blog Index.md` points at the Overview.

Repo root `README.md` and `results/README.md` get a "Start here" link at the top. Hardcoded vault paths in export scripts are updated to the archive location; tests run. No commit without the author's say-so.

## Left to the builder

Exact wording, table selection within each page, frontmatter values (following existing notes' style).
