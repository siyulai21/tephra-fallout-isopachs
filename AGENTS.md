# MANDATORY STARTUP OVERRIDE (READ FIRST)

Before reading any other file or starting any task, run:
```sh
gh issue list --label supervisor-directive --state open --json number,title,body
```

⚬ If any supervisor-directive issue is open, it overrides PLAN.md, SESSION.md, and all prior handovers. Execute it immediately and include Closes #<number> in your PR body.
⚬ Never modify docs/research/CHARTER.md, .github/workflows/supervisor-gate.yml, or .github/workflows/gemini-supervisor.yml.
⚬ Do not open audit/comparison-only PRs while supervisor-gate or gemini-pr-review flags a mission quota or src/ deficit.

---

# Working on tephra-fallout-isopachs

**Assigned an independent reading?** Follow the [review instructions](docs/research/REVIEW.md) and only your assignment. General intake can reveal the answer.

**Directing a session?** Start with [open first readings](docs/research/SESSION.md#open-first-readings) before summaries, history or searches. Continue in the same brief for intake, priorities, review dates and handover. A specific assignment takes precedence. Choose and complete the most consequential feasible scientific or maintenance work. Where supported, delegate bounded investigations to specialist agents and evaluate their evidence. Seek counterevidence and independent critique. Preserve findings as you go, label preliminary evidence and integrate reviewed work promptly. Assess the value of substantial investigations and sessions against their cost.

Work only in an authorized session within current resource, access and approval limits. Keep unrelated work intact. The director handles routine research, operations and [scheduling](docs/research/SESSION.md#session-cadence). The founder retains final authority over the mission, resources, permissions and scheduled execution. Only the founder can approve amendments to the [charter](docs/research/CHARTER.md). The repository grants no authority or access.

**Before staging or transferring work**, check rights for the specific contents and destination, including extracts, GIS layers, diagnostics and other derivatives. Keep private sources, account details, institutional links and temporary URLs outside Git. Cite papers by public identifiers and page locators. Inspect [every outgoing commit](docs/research/WORKFLOW.md#inspect-the-commits-that-will-leave-the-workspace) before every push, including the first push of a study branch.

## Scientific scope

Expand the [worldwide catalogue](docs/research/CHARTER.md#0-scientific-scope-and-objectives) of explosive eruptions with recoverable thickness observations. Prefer a reconstruction of primary airfall across all phases of one eruption. If the evidence supports only a narrower target, name the included units and record what is missing. Follow [field intake](docs/NEW_ERUPTION.md) and the [scientific workflow](docs/research/WORKFLOW.md).

The released [wrapped angular covariance model](docs/methods/wrapped-angular-covariance.md) fits every accepted observation, including near-vent records, in one all-bearing likelihood. The [three thickness–area laws](docs/methods/wrapped-volume.md) use this fitted field. Challenge assumptions in separate studies with frozen evidence, criteria and validation targets. Protect withheld tests from tuning.

## Sources of truth

- Use a figure for a site value or position only after documenting a search for the original tables and field records. Digitize only the missing field. Preserve the source pixels in authorized storage and document registration, stable IDs and selection decisions. Publish a numbered full map and linked close-ups for every candidate. Use published contours and interpolated fields to compare results. Never infer site readings from them or from blank map areas. [Map digitization audit](docs/methods/map-digitization.md)
- Use the accepted input and audit in `data/datasets.json`. Preserve original units, row identities, hashes, bounds and reasons for inclusion or exclusion. Never invent evidence, observation errors, pseudo-data or zero deposits.
- Favor inclusion when published measurements, mapped observations or geological correlations reasonably support attribution to the target. Document the working interpretation and any gaps. Scale verification to uncertainty, plausibility and likely influence. Incomplete documentation alone does not disqualify a reading. [Field decisions](docs/NEW_ERUPTION.md#auditing-compilations-and-field-records)
- For every new eruption and re-audit, search for observations beyond the submitted table and the previous audit. Use eruption aliases and receiving regions’ own languages, search by archive and site ID, and follow the original field records and later reanalyses. Check other stations in newly found sources. Document coverage, duplicates and open leads. Stop tracing a lead when the likely scientific gain no longer justifies the effort. [Search beyond the submitted table](docs/NEW_ERUPTION.md#search-beyond-the-submitted-table)
- Reconcile the compiler’s full locality list. Check named drill holes against the operator’s register and cruise layout. Review unusual values using the original records, distinguish site readings from regional summaries and rebuild bounds if the target phases change. Identify preserved component sums and incomplete sections explicitly. [Auditing compilations and field records](docs/NEW_ERUPTION.md#auditing-compilations-and-field-records)
- Recover the strongest site-specific constraint the record supports, including at trace, disturbed and previously excluded sites. Follow contacts, phase logs, sample windows, shard profiles, local units and preservation controls into the primary sources. Include a defensible measurement, range or one-sided bound once in the principal data. Where only a component or an occurrence can be established, preserve the quantity and name the missing evidence. Test influential readings by omission and weaker admissible assumptions. [Extracting thickness constraints from tephra occurrences](docs/methods/sites-without-measured-thickness.md) · [Audit worksheet](templates/SITE_EVIDENCE.md)
- Fit every lower-only thickness as a measurement at its reported minimum, at all distances and bearings. Draw it with the point symbol and preserve the source qualifier. Keep upper limits upper-censored, and use both endpoints of a range. Keep this fitting and map convention separate from validation. Score held-out field minima as one-sided exceedance events and report them separately from measured-bed scores and coverage across all eruptions. Never refit or change splits just to rescore. [Observation and plotting contract](docs/methods/reported-minimum-fitting.md)
- On each new or revised principal input, regenerate the observation overview, numbered detail plates, locator insets and site index. Use scale-matched relief and GSHHG shorelines by default. Document any local shoreline replacement with independent controls, geographic extent, date, transforms, licence and hashes. Keep site coordinates fixed during that comparison. Give crowded near-vent detail boxes their own lettered overview regions and enlarged index. Inspect every scale. [Observation atlas protocol](docs/NEW_ERUPTION.md#observation-maps-after-an-input-change)

## Run and publish

For each consequential finding, [decide what to publish](docs/research/WORKFLOW.md#from-findings-to-published-products). Carry justified changes through the affected data, methods, reconstructions, volume estimates, catalogue and atlas. Show qualifications where readers encounter the result. Check outstanding publication work alongside new research and reserve [dedicated sessions](docs/research/SESSION.md#session-cadence) for it. Report discoveries, actual product changes and unfinished work separately.

Use the registry slug in case directories and the audited edition and table role in dataset filenames. Link current data and results from their catalogues using the shared publication conventions. For figure-only changes, redraw from the signed grids and check the contour labels at all three scales. [Cleanup and map review](docs/maintenance/README.md)

Run a registered eruption or an accepted CSV in a fresh ignored destination.

```sh
tephra-isopachs fit ERUPTION_OR_CSV --output results/new-case
```

Publish the reviewed packet under `eruptions/<slug>/results/wrapped-angular-covariance/`. The case home links the fitting and reported CSVs, audit and observation atlas. Include the median map and both pointwise thickness-quartile integrals over Earth, the conditional interval from coherent volume draws, held-out predictions, fit diagnostics and material geological qualifications. Refresh `eruptions/README.md` and `comparisons/principal-volumes.csv` from the registered case reports, and refresh the field-semantics validation table from the archived holdouts.

Draw solid median isopachs at one line weight. The outermost level is the thickest power-of-two level in centimetres enclosing at least 90% of the modeled records, with a 1 cm minimum. The innermost is the thickest doubling level whose connected footprint contains the vent coordinate and at least one modeled observation. Use these limits at all three scales and record the actual outer coverage and innermost support. Use downward triangles for all upper limits and scale-matched DEM relief as the background. Label the full eruption name, age and mapped fallout from the registry. Inspect all three views and retain the contour support record, including extrapolation in unsampled sectors. Show thickness versus square root of area with whole-Earth integration and the multi-segment exponential, power-law and Weibull alternatives. Preserve contour eligibility, failed extrapolations and identifiable tail warnings. [Map and volume rules](docs/OUTPUTS.md)

## Verify and preserve

Use the [current release checks](benchmarks/README.md). Match each fit to its registered input by checksum. Review the diff, figures, affected tests, source replays and clean installation. Preserve irreplaceable evidence, earlier editions, exclusions and numerical warnings at recoverable revisions. Keep required inputs available and follow the [publication and retention policy](docs/maintenance/README.md).
