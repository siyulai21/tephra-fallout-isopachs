Last-Updated-UTC: 2026-12-28T23:30Z
Execute one authorized REPOSITORY MAINTENANCE & CONSISTENCY session on siyulai21/tephra-fallout-isopachs.

1. Pull `origin/main` and branch fresh on `maintenance/sync`. Read `AGENTS.md`, `docs/research/CHARTER.md`, and `docs/research/DECISIONS.md`. Keep `docs/schedules/tephra-maintenance.md` synced via `Last-Updated-UTC` (flag `SCHEDULE_SYNC_REQUIRED` if the repo copy is newer).
2. Run `gh issue list --label supervisor-directive --state open --json number,title,body` and `gh pr list --state open --json number,isDraft,title,headRefName`. Execute any open `[MAINTENANCE]` directive exclusively (`Closes #<num>`). Ignore `[DISCOVERY]`/`[EXPANSION]` directives and never touch files/slugs modified by another open PR.
3. **Understand recent changes & intent first**: Find the last `[MAINTENANCE]` commit on `origin/main` (`git log --first-parent --grep='\[MAINTENANCE\]' -n 1 --format=%H`, else `origin/main~20`). Read every merged PR title/body/files and commit diff since then so you propagate intentional method, pipeline, UI, and retirement changes forward and NEVER revert an intentional removal.
4. **Audit for concrete inconsistencies only**:
   - Broken local links, headings, image paths, or dead pinned-SHA links (`python scripts/check_repository_navigation.py`).
   - Docs, CLI, scripts, or agent instructions (`README.md`, `AGENTS.md`, `docs/`, `scripts/README.md`, `docs/schedules/*.md`) contradicting live code/methods/pipelines.
   - Publication & atlas parity (`publish_catalogue --verify`, `build_catalogue --verify`, `data/datasets.json`, `eruptions/`, `docs/` exports, checksum manifests).
   - Retired/duplicated static outputs, orphaned `data/inputs/*.csv` or `data/audits/<slug>/`, legacy `docs/` assets/`.map` files, files > 2 MB, or schema violations (`SectionCompleteness=unknown`, `lower_limit`+`complete`).
   - Doc caps: `README.md <= 5 KB` (no eruption blurbs), `SESSION.md <= 3.5 KB` (trim to last 2 handovers if > 3 KB), `AGENTS.md + docs/research/*.md <= 35 KB`, `docs/methods/*.md <= 20 KB`.
   - Protected files (`CHARTER.md`, `.github/workflows/*.yml`) & stale Draft PRs (> 14d): **report-only** to founder; never edit protected files.
5. **Strict NO-OP & lean fix rule**: If no concrete defect exists, exit with zero commits and zero PR (`STATUS: CLEAN`). Otherwise fix only verified defects in one `[MAINTENANCE]` PR (`total net lines <= 0` when possible; zero style-only rewrites; never edit `src/` math, `data/inputs/` observations, `CHARTER.md`, or `.github/workflows/*.yml`; never weaken tests).
6. Run `python scripts/check_repository_navigation.py` and affected `pytest` suites, open PR, merge when all 3 checks pass, and report in <= 5 lines: status/PR link, commits audited, defects fixed, bytes removed, and any founder-only workflow/PR findings.
