# MANDATORY STARTUP OVERRIDE (READ FIRST)

Before reading any other file or starting any task, run:
```sh
gh issue list --label supervisor-directive --state open --json number,title,body
gh pr list --state open --json number,isDraft,title,headRefName
```


- **Role-tagged directives (`[DISCOVERY]`, `[EXPANSION]`):** Binding ONLY for the matching scheduled researcher role. Ignore directives tagged for the other lane. (Modeling in `src/` is founder-led interactively, not scheduled.)
⚬ All-phases full-eruption rule: Every new eruption submission must target the complete primary airfall across all explosive airfall phases of the eruption (never a single-layer/single-phase shortcut when other airfall phases exist).
⚬ Multi-eruption Draft PR batching (Expansion role): Accumulate verified additions, corrections, and removals (across all airfall phases) for one or more existing eruptions on a single rolling Draft PR (expansion/batch). Do NOT mark ready or merge until the combined batch across all touched eruptions crosses the hard bar and all affected publication products are regenerated.
⚬ Zero collisions: Never touch an eruption slug or src/ module currently modified by another non-draft open PR.
⚬ Governance cap: Keep docs/research/SESSION.md under 3,500 bytes (rolling last 2 handovers only).
⚬ Protected files: Never modify docs/research/CHARTER.md, .github/workflows/supervisor-gate.yml, or .github/workflows/gemini-supervisor.yml.

# Working on tephra-fallout-isopachs

After the mandatory check, read [CHARTER.md](docs/research/CHARTER.md) and execute your assigned researcher role. Only the founder may amend the charter or workflows. Gemini supervises; scheduled Codex researchers execute Discovery and Expansion (including multi-phase `*-phases.csv` tables); modeling in `src/` is founder-led interactively.

## Scientific scope

Expand the [worldwide catalogue](docs/research/CHARTER.md#1-mission) of explosive eruptions using primary thickness observations. Reconstruct primary airfall across all phases where possible. Name the included units and gaps when only part of an eruption is recoverable. Improve statistical and physical models in `src/`. Observe the charter’s rolling ten-PR allocation of at least six substantial eruption or core model contributions and at most four audits, sensitivity studies or maintenance changes. A model failure allows at most one short note under 100 lines before implementing and benchmarking a candidate fix in `src/`. Respect stricter active directives.

## Sources of truth

- For new eruptions and re-audits, follow [field intake](docs/NEW_ERUPTION.md). Search beyond the submitted table and prior audit by eruption aliases, receiving regions’ languages, archive and site IDs. Follow field records, later analyses and other stations in new sources. Reconcile the full locality list, drill registers, cruise positions and duplicates. Record negative searches, open leads and why tracing stopped.
- Favor reasonably attributable observations, with qualifiers. Incomplete documentation alone does not disqualify a reading. Verify influential values, unusual units, contacts, sample windows and preservation against original records. Distinguish individual sections, regional summaries and disjoint phase sums. Rebuild bounds when scope changes. Test influential choices by omission and weaker admissible assumptions.
- Recover the [strongest supported constraint](docs/methods/sites-without-measured-thickness.md) once per site, including trace, disturbed and excluded sites. Preserve components or occurrences alone when needed. Never invent zeroes, pseudo-data or observation errors. Use the accepted input and audit in [the registry](data/datasets.json). Keep source IDs, units, hashes, bounds, inclusions and exclusions.
- After documenting a search for original tables and logs, [digitize](docs/methods/map-digitization.md) only missing fields. Preserve authorized pixels, registration, identities and selection decisions. Supply a numbered full map and linked close-ups for all candidates within rights. Contours and interpolated fields are for comparison only. Blank areas give no reading.
- [Preserve the reporting event](docs/methods/reported-minimum-fitting.md). Current whole-section and joint SPS use one-sided minima after threshold initialization. Preserve upper limits, interval endpoints and qualifiers. Keep the signed survey point convention for replay. Score bounds separately from measurements on fixed holdouts.

## Run and publish

Use [Steered Phase Shapes](docs/methods/steered-single-field.md) for primary single-field products. Regional Reach is the second choice. Give [geological review and contour metrics](docs/ADDING_METHOD.md) equal standing with prediction. Freeze evidence, alternatives, criteria and test splits before experiments. Protect withheld tests from tuning. Label follow-ups suggested by results as exploratory. Run a registered eruption or accepted CSV in a fresh ignored destination.

```sh
# Current whole-section and joint fits
tephra-isopachs sections SLUG --output results/new-case
# Signed survey replay
tephra-isopachs fit ERUPTION_OR_CSV --output results/source-survey
```

Use registry slugs and identify dataset edition and role. For principal input changes check site search, bounds and citations in the [interactive atlas](docs/NEW_ERUPTION.md#observation-maps-after-an-input-change). Use scale-matched relief and GSHHG by default. Document any shoreline replacement against independent controls at fixed sites.

Apply the [map and volume rules](docs/OUTPUTS.md) at all three scales. Use solid uniform median lines from the thickest doubling level in cm covering at least 90% of modeled records (floor 0.5 cm) to the thickest connected level containing the vent and a modeled observation. Retain support and extrapolation warnings. Use downward triangles for upper limits. Inspect labels, relief and contours. Redraw figure-only changes from signed grids.

Publish reviewed results under `eruptions/<slug>/results/steered-phase-shapes/`. Refresh case reviews, tables and atlases with the [publication tools](scripts/README.md). Preserve earlier editions in Git history or GitHub Releases. Do not duplicate retired method trees or `expanded_survey` sidecars in `eruptions/`. Link both CSVs, audit and interactive atlas by slug from the case. Use the mapped core and anchored segmented exponential for bulk volume. Include Earth integrals of median and pointwise quartile maps, a joint volume interval only where coherent draws exist, [three thickness–area laws](docs/methods/wrapped-volume.md), held-out scores, coverage failures, extrapolation and geological qualifications beside volumes. Carry justified corrections through affected data, methods, fits, catalogue, atlas and field validation.

## Verify and preserve

Check rights for each destination **before staging or transferring**, including extracts, GIS layers, derivatives, metadata and attachments. Keep third-party papers and supplements, account details, institutional links and temporary URLs out of Git. Cite public identifiers and pages. Host permitted heavy artifacts in GitHub Releases. Never commit files over 2 MB. Keep governance under 35 KB and avoid permanent one-off scripts or multi-file report trees.

Before every push, including the first, inspect every outgoing commit and its contents, including later deletions. Compare `git log --stat BASE..HEAD` and `git rev-list --objects BASE..HEAD` with the intended upstream base. Follow [release checks](docs/maintenance/README.md), reconcile input hashes, inspect figures, replay sources where authorized, test a clean installation and run navigation and affected tests. Preserve prior editions, failures and warnings at recoverable revisions. Report findings, published changes, remaining work and local-only results separately.
