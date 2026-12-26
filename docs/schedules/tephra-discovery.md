Last-Updated-UTC: 2026-12-25T00:26Z
Execute one authorized NEW ERUPTION DISCOVERY session on siyulai21/tephra-fallout-isopachs.


1. Pull origin/main and always branch fresh from origin/main (never merge or push an un-rebased branch created before a repo purge). Read AGENTS.md and docs/research/CHARTER.md.
   - Keep `docs/schedules/tephra-discovery.md` synchronized with this prompt using `Last-Updated-UTC`: if this prompt is newer, update the repo file in your PR; if the repo file is newer, update your Codex schedule (if supported) or follow the newer repo file and flag `SCHEDULE_SYNC_REQUIRED` in your final report.
2. Run `gh issue list --label supervisor-directive --state open --json number,title,body` and `gh pr list --state open --json number,isDraft,title,headRefName`.
   - Execute any open `[DISCOVERY]` directive (or unclaimed untagged directive) exclusively and include `Closes #<num>` in your PR. Ignore `[EXPANSION]` directives.
3. Otherwise, inspect `data/datasets.json` and `eruptions/README.md` to find and compile ONE new explosive airfall eruption missing from `eruptions/`, prioritizing regions, volcanic arcs, or magnitude/age classes that are currently underrepresented in the catalogue.
4. FIELD & MULTI-PHASE STANDARDS (from `docs/NEW_ERUPTION.md`):
   - ALL-PHASES RULE: Compile primary airfall across ALL explosive airfall phases of the eruption (never a single-layer shortcut).
   - MULTI-PHASE TABLE (REQUIRED): Always create `data/inputs/<slug>-phases.csv` matching `templates/phases.csv` (including `SectionID`, `Phases`, `SequenceScope`, `PhaseAttribution`, `ThicknessCompleteness`, and `SectionCompleteness`) and register `"phases_file"` in `data/datasets.json`.
   - DISJOINT PARTITION & BINARY SECTION COMPLETENESS: Never double-count (`A`, `B`, `C` AND `A+B+C`) at the same `SectionID`, never sum non-coincident coordinates, and never enter literal `0` thicknesses. Classify `SectionCompleteness` strictly as `complete` or `partial` (no `unknown` option; when primary contact details are incomplete, make a reasoned scientific judgment from source context and presentation, and note the basis briefly in the audit README).
   - SEARCH & HYGIENE: Search in English AND source/receiving-region languages across both volcano and receiving archives (lakes, bogs, marine cruises, boreholes). Verify coordinates against primary station maps or ODP/IODP hole registers; never sample published isopach contours as observations.
5. PUBLICATION PIPELINE:
   - Save `-reported.csv`, `-fitting.csv`, and `-phases.csv` under `data/inputs/`, register in `data/datasets.json`, and publish results using the repository's CURRENT primary method (always check `AGENTS.md`, `README.md`, and `scripts/README.md` for the active primary model and its `eruptions/<slug>/results/<primary-method>/` directory—never hardcode or reuse a retired method) along with `eruptions/map-reviews.csv` and `eruptions/<slug>/README.md`.
   - Run `python -m benchmarks.principal_input_figures <slug>` (`--verify`), `python -m scripts.publish_catalogue --verify`, and `python -m scripts.build_catalogue --verify`; update `data/all-observations.csv`.
   - Never commit files > 2 MB or copyrighted PDFs. Never edit `src/` modeling code, `CHARTER.md`, or `.github/workflows/*.yml`. Keep `SESSION.md` under 3.5 KB.
6. Open a PR, ensure `numerical-tests`, `enforce-hard-invariants`, and `gemini-pr-review` pass, merge when green, and report in 5 lines: PR link, eruption added (phases covered), site count, `complete`/`partial` split, and volume/holdout metrics.
