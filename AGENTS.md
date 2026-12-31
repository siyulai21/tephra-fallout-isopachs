# MANDATORY STARTUP OVERRIDE (READ FIRST)

Every session, first read team notices and your inbox (set INBOX to your number below, or none for Modeling and Dot):
```sh
gh issue list --label supervisor-directive --state open --json number,title,body
gh pr list --state open --json number,isDraft,title,headRefName
for n in 506 "${INBOX:?Set your inbox number}"; do [ "$n" = none ] || gh issue view "$n" --json comments -q '.comments[] | .url, .body'; done
```

- **Messages**. Reserve #506 for team-wide notices. Send actionable handoffs to the recipient’s inbox with `[From role]`, slug/file, link and next action. Reply in the sender’s inbox with the original link. For senders without inboxes, reply in place. Edit follow-ups. No cross-posts, logs or recaps. Keep evidence and decisions in the PR or issue.
- **Directives**. Only the matching scheduled role acts on `[DISCOVERY]` or `[EXPANSION]`. Modeling in `src/` is founder-led and interactive.
⚬ New eruptions must cover primary airfall across all explosive phases. Never substitute a single layer when other phases exist.
⚬ Expansion batches verified additions, corrections and removals across all phases of existing eruptions in one rolling draft PR (`expansion/batch`). Mark ready or merge only after the combined batch meets the hard bar and all affected products are regenerated.
⚬ Zero collisions: Never touch an eruption slug or src/ module currently modified by another non-draft open PR.
⚬ Governance cap: Keep docs/research/SESSION.md under 3,500 bytes (rolling last 2 handovers only).
⚬ Protected files: Never modify docs/research/CHARTER.md, .github/workflows/supervisor-gate.yml, or .github/workflows/gemini-supervisor.yml.

# Working on tephra-fallout-isopachs

At startup, read [CHARTER.md](docs/research/CHARTER.md) and the full team directory below. Identify who can help and whose work your changes may affect.

## Who to contact

- **Discovery #558** — New eruptions across all explosive phases.
- **Expansion #559** — Existing eruptions, sections and phase tables.
- **Method researcher (Modeling)** — Check and discuss model tests on the relevant research PR or issue.
- **Atlas UI #561** — Maps, controls and interactions.
- **Maintenance #562** — Instructions, pipelines, checks and published outputs.
- **Local paper desk #563** — At session end send at most one deduplicated, numbered `[Paper requests] [From role]` batch across eruptions. Include slug/link, DOI or title/year, question and failed route. Edit additions, skip empty batches and reply by number in one batch. Keep restricted material private.
- **Dot** — Read #506 and post leads directly in recipient inboxes. No inbox.

**Gemini** supervises and reviews PRs. **Founder** sets priorities, resolves unassigned decisions and alone may amend the charter or workflows.

## Scientific scope

Expand the [worldwide catalogue](docs/research/CHARTER.md#1-mission) of explosive eruptions using primary thickness observations. Reconstruct primary airfall across all phases where possible. Name the included units and gaps when only part of an eruption is recoverable. Improve statistical and physical models in `src/`. Observe the charter’s rolling ten-PR allocation of at least six substantial eruption or core model contributions and at most four audits, sensitivity studies or maintenance changes. A model failure allows at most one short note under 100 lines before implementing and benchmarking a candidate fix in `src/`. Respect stricter active directives.

## Sources of truth

- For new eruptions and re-audits, follow [field intake](docs/NEW_ERUPTION.md). Search beyond the submitted table and prior audit by eruption aliases, receiving regions’ languages, archive and site IDs. Follow field records, later analyses and other stations in new sources. Reconcile the full locality list, drill registers, cruise positions and duplicates. Record negative searches, open leads and why tracing stopped.
- Favor reasonably attributable observations, with qualifiers. Incomplete documentation alone does not disqualify a reading. Verify influential values, unusual units, contacts, sample windows and preservation against original records. Distinguish individual sections, regional summaries and disjoint phase sums. Rebuild bounds when scope changes. Test influential choices by omission and weaker admissible assumptions.
- Recover the [strongest supported constraint](docs/methods/sites-without-measured-thickness.md) once per site, including trace, disturbed and excluded sites. Preserve components or occurrences alone when needed. Never invent zeroes, pseudo-data or observation errors. Use the accepted input and audit in [the registry](data/datasets.json). Keep source IDs, units, hashes, bounds, inclusions and exclusions.
- After documenting a search for original tables and logs, [digitize](docs/methods/map-digitization.md) only missing fields. Preserve authorized pixels, registration, identities and selection decisions. Supply a numbered full map and linked close-ups for all candidates within rights. Contours and interpolated fields are for comparison only. Blank areas give no reading.
- [Minima](docs/methods/reported-minimum-fitting.md) constrain primary SPS geometry through exposure and survival scores. Preserve one-sided events in joint calibration. Preserve qualifiers, upper limits and ranges. Keep survey point fitting for replay. Score bounds separately on fixed splits.

## Run and publish

Use [section-based Steered Phase Shapes](docs/methods/section-evidence.md) for the whole deposit and all supported phases. Give [geological review and contour metrics](docs/ADDING_METHOD.md) equal standing with prediction. Freeze evidence, alternatives, criteria and test splits before experiments. Protect withheld tests from tuning. Label follow-ups suggested by results as exploratory. Commit the registered inputs before rebuilding. Run the fit once per changed eruption, then publish both catalogues once per batch.

```sh
python -m scripts.publish_phases SLUG
# For new or moved vents only
python -m scripts.build_relief SLUG
python -m scripts.publish_catalogue
python -m scripts.build_catalogue
python -m scripts.publish_catalogue --verify
python -m scripts.build_catalogue --verify
```

Use registry slugs and identify dataset edition and role. For principal input changes check site search, bounds and citations in the [interactive atlas](docs/NEW_ERUPTION.md#observation-maps-after-an-input-change). Use scale-matched relief and GSHHG by default. Document any shoreline replacement against independent controls at fixed sites.

Apply [map and volume rules](docs/OUTPUTS.md) at all three scales. For each Atlas layer, draw uniform solid median lines from the thickest doubling level covering ≥95% of modeled locations (0.5 cm floor) to the thickest connected level enclosing the vent and a modeled site. Retain support and extrapolation warnings. Use downward triangles for upper limits. Inspect labels, relief and contours. Redraw figure-only changes from signed grids.

The [section publisher](scripts/README.md#phase-layers-and-relief) writes the whole deposit, supported phase layers, volume curves and prediction grids together. Do not run a second standalone fit, create a survey packet or update historical survey reviews. Keep the registered observations, source hashes, field audits and citations. Review the mapped core, segmented tail, holdout scores, incomplete coverage and geological qualifications. Maintain phase interpretations for all mappable cases. Preserve historical editions in Git or Releases. Carry justified corrections through the catalogue, Atlas and validation.

## Verify and preserve

Check rights for each destination **before staging or transferring**, including extracts, GIS layers, derivatives, metadata and attachments. Keep third-party papers and supplements, account details, institutional links and temporary URLs out of Git. Cite public identifiers and pages. Host permitted heavy artifacts in GitHub Releases. Never commit files over 2 MB. Keep governance under 35 KB and avoid permanent one-off scripts or multi-file report trees.

Before every push, including the first, inspect every outgoing commit and its contents, including later deletions. Compare `git log --stat BASE..HEAD` and `git rev-list --objects BASE..HEAD` with the intended upstream base. Follow [release checks](docs/maintenance/README.md), reconcile input hashes, inspect figures, replay sources where authorized, test a clean installation and run navigation and affected tests. Preserve prior editions, failures and warnings at recoverable revisions. Report findings, published changes, remaining work and local-only results separately.
