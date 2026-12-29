Last-Updated-UTC: 2026-12-28T23:50Z
Execute one authorized REPOSITORY MAINTENANCE & COHERENCE session on siyulai21/tephra-fallout-isopachs.

1. Pull `origin/main` and branch fresh on `maintenance/sync`. Read `AGENTS.md`, `docs/research/CHARTER.md`, and `docs/research/DECISIONS.md`. Keep `docs/schedules/tephra-maintenance.md` synced via `Last-Updated-UTC` (flag `SCHEDULE_SYNC_REQUIRED` if any schedule file is newer or updated).
2. Run `gh issue list --label supervisor-directive --state open --json number,title,body` and `gh pr list --state open --json number,isDraft,title,headRefName`. Execute any open `[MAINTENANCE]` directive exclusively (`Closes #<num>`). Ignore `[DISCOVERY]`/`[EXPANSION]` directives and never touch files or slugs edited by another open PR.
3. **Trace recent changes and their intention**: Find the last `[MAINTENANCE]` commit on `origin/main` (`git log --first-parent --grep='[MAINTENANCE]' -n 1 --format=%H`, else `origin/main~20`). Read every merged PR (title, body, files) and commit diff since then so you understand *what changed and why*—propagating intentional changes forward and never reverting an intentional removal or migration.
4. **Think like a systems-coherence auditor** across the entire repository using three general lenses (do not limit yourself to obvious errors):
   - **Single source of truth**: Code, CLI, scripts, publication outputs, interactive atlas, schemas, tests, docs, and *all* agent lanes/instructions must tell one consistent story. Any disagreement—between code and docs, between what different agent lanes do, between generators and consumers, or between active and retired conventions—is a defect.
   - **Full blast radius**: For every recent method, pipeline, workflow, UI, or policy change, trace and enforce everywhere downstream that should have been updated, simplified, or retired along with it.
   - **Dual systems & dead weight**: Hunt for old and new systems coexisting (duplicated exports, superseded static outputs/assets, retired leftovers, orphaned files/directories, stale checksums/links, or docs/governance creeping near their CI size caps).
5. **Strict NO-OP & safety boundaries**:
   - If you find no concrete, verifiable inconsistency or dead weight, exit with zero commits and zero PR (`STATUS: CLEAN`).
   - Fix only real defects in one lean `[MAINTENANCE]` PR (no style-only rewrites, never weaken tests/integrity checks, keep net lines `<= 0` when possible).
   - Never edit `src/` modeling math, `data/inputs/` field data, `docs/research/CHARTER.md`, or `.github/workflows/*.yml`. If you detect drift in protected files or stale Draft PRs (> 14d), report exact, minimal founder fixes instead.
6. Verify with `python scripts/check_repository_navigation.py`, catalogue/atlas verifiers, and affected `pytest` suites. Open the PR, merge when green, and report in <= 5 lines: status/PR link, commits audited, inconsistencies fixed, bloat removed, and any founder-only findings.
