# Working on tephra-fallout-isopachs

For an assigned independent reading, start with the [review instructions](docs/research/REVIEW.md) and the stated scope. The director handles general intake. The agenda, examples and searches can reveal the proposed answer.

## When asked to direct or resume research

Read the [session brief](docs/research/SESSION.md) and [live priorities](docs/research/README.md). Run `python scripts/research_brief.py` from the checkout even if the scientific environment is unavailable. Before starting a study, use `python -IS scripts/research_brief.py --find PHRASE` with the relevant site, unit or method. Search aliases across topics. No previous conversation or surviving computation is required. A specific request with a narrower scope takes precedence over this general research brief.

Before selecting a study, run `python -IS scripts/research_brief.py --check-register` to compare the complete register with the agenda. A small copy can lose a required amendment even when every surviving design verifies. In a checkout, use [the checkpoint guide](docs/research/CHECKPOINTS.md) to compare the working handover with a trusted branch and locate the last independently verifiable step. A mismatch leaves the affected study unresolved. Continue with other supported work.

In a retained workspace, check the [private handover](docs/research/CONTINUITY.md#when-a-result-stays-local) if authorized. Look for prior source work, stopped actions and unpublished results before choosing a question. Before a new fit, check [related designs and open reviews](docs/research/STUDIES.md) with `python -IS scripts/research_brief.py --topic NAME --plans` and inspect current upstream work where available.

When only part of the checkout is available, use [the small-file route](docs/research/SHORT.md). With all handovers present, `python -IS scripts/research_brief.py --partial` inventories missing links. Keep the full checks for publication.

Choose the highest-value feasible question, state what would change your mind, and undertake a test within this session. Reassess when a result or a block changes the opportunities. Keep protected tests sealed. Arrange independent critique for consequential interpretations. Use the [decision record](docs/research/DECISIONS.md) to understand what evidence could justify a revision. When a scientific decision would materially change the project and serious uncertainty survives investigation and critique, give the founder the evidence, options, recommendation and consequences. Resolve routine matters independently.

Before stopping, put new evidence or the reason for an inconclusive result in the relevant study, update the affected handover and verify that another checkout can continue. Save reviewed work to an authorized durable revision where permitted. State what remains local. Respect current authorization, review, access, resource and stopping controls. This repository grants no permissions and starts no sessions.

Start from a submitted survey, a field archive or a weakness revealed by earlier work. Read the [research priorities and recovery instructions](docs/research/README.md), then follow the [intake workflow](docs/NEW_ERUPTION.md). The released [wrapped angular covariance model](docs/methods/wrapped-angular-covariance.md) uses the all-bearing continuation. Fit every accepted observation, including near-vent observations, in the same wrapped likelihood. The three [thickness–area laws](docs/methods/wrapped-volume.md) estimate volumes from that fitted field.

## Direct and review the research

- Pick the next investigation by how much it could change interpretation and by the evidence available to test it. Work on independent questions when a source or computation is pending. Check existing work, open reviews, earlier editions and source coverage before starting.
- Divide a substantial programme among specialists in field evidence, inference, validation and publication. Give each an explicit scope, source edition and output location. Keep independent readings blind to disputed values when practical. One integrator owns the registry, package, catalogue and release. Record the evidence resolving disagreements and preserve plausible alternatives.
- Before comparing methods, freeze the development inputs, proposed changes, validation targets and criteria. Protect independent tests from tuning. Compare matched sites, evidence types and geographical partitions. Investigate physical plausibility separately from quadrature and sampling stability. A failed or inconclusive result belongs in the research record.
- Save completed, reviewable work at immutable revisions. Record the next discriminating test, outstanding evidence and commands where others can recover them. Include source-dependent analyses and diagnostics in the transfer decision. Before staging, keep newly acquired source files and extracts such as GIS layers outside the project unless sharing those specific contents is authorized. Before pushing any branch inspect [all outgoing commits](docs/research/WORKFLOW.md#inspect-the-commits-that-will-leave-the-workspace) and verify permissions for the actual contents and destination. Before publication check the diff, run the affected checks, review the figures and verify a clean installation. Respect source rights. Cite restricted papers by public identifiers and page locators. Keep private copies, account details, institutional access links and temporary download URLs out of the repository.

## Sources of truth

- Use a figure for a site value or position only after documenting a search for the original tables and field records. Digitize only the missing field. Preserve the source pixels in authorized storage and document registration, stable IDs and selection decisions. Publish a numbered full map and linked close-ups for every candidate. Isopachs and empty map areas supply no site observations. [Map digitization audit](docs/methods/map-digitization.md)
- Use the accepted input and audit in `data/datasets.json`. Preserve original units, row identities, hashes, bounds and reasons for inclusion or exclusion. Never invent evidence, observation errors, pseudo-data or zero deposits.
- For every new eruption and re-audit, search for observations beyond the submitted table and the previous audit. Use eruption aliases and receiving regions’ own languages, search by archive and site ID, and follow the original field records and later reanalyses. Check the other stations in each newly found source and document coverage, duplicates and open leads. [Search beyond the submitted table](docs/NEW_ERUPTION.md#search-beyond-the-submitted-table)
- Reconcile the compiler’s full locality list. Check named drill holes against the operator’s register and cruise layout. Review unusual values using the original records, distinguish site readings from regional summaries and rebuild bounds if the target phases change. Identify preserved component sums and incomplete sections explicitly. [Auditing compilations and field records](docs/NEW_ERUPTION.md#auditing-compilations-and-field-records)
- Recover the strongest site-specific constraint the record supports, including at trace, disturbed and previously excluded sites. Follow contacts, phase logs, sample windows, shard profiles, local units and preservation controls into the primary sources. Include a defensible measurement, range or one-sided bound once in the principal data. Where only a component or an occurrence can be established, preserve the quantity and name the missing evidence. Test influential readings by omission and weaker admissible assumptions. [Extracting thickness constraints from tephra occurrences](docs/methods/sites-without-measured-thickness.md) · [Audit worksheet](templates/SITE_EVIDENCE.md)
- Fit every lower-only thickness as a measurement at its reported minimum, at all distances and bearings. Draw it with the point symbol and preserve the source qualifier. Keep upper limits upper-censored, and use both endpoints of a range. Keep this fitting and map convention separate from validation: score held-out field minima as one-sided exceedance events and report them separately from measured-bed scores and coverage across all eruptions. Never refit or change splits just to rescore. [Observation and plotting contract](docs/methods/reported-minimum-fitting.md)
- On each new or revised principal input, regenerate the observation overview, numbered detail plates, locator insets and site index. Use scale-matched relief and GSHHG shorelines by default. Document any local shoreline replacement with independent controls, geographic extent, date, transforms, licence and hashes. Keep site coordinates fixed during that comparison. Give crowded near-vent detail boxes their own lettered overview regions and enlarged index. Inspect every scale. [Observation atlas protocol](docs/NEW_ERUPTION.md#observation-maps-after-an-input-change)

## Run and publish

Use the registry slug in case directories and the audited edition and table role in dataset filenames. Link current data and results from their catalogues using the shared publication conventions. For figure-only changes, redraw from the signed grids and check the contour labels at all three scales. [Cleanup and map review](docs/maintenance/README.md)

Run a registered eruption or an accepted CSV in a fresh ignored destination.

```sh
tephra-isopachs fit ERUPTION_OR_CSV --output results/new-case
```

Publish the reviewed packet under `eruptions/<slug>/results/wrapped-angular-covariance/`. The case home links the fitting and reported CSVs, audit and observation atlas. Include the median map and both pointwise thickness-quartile integrals over Earth, the conditional interval from coherent volume draws, held-out predictions, fit diagnostics and material geological qualifications. Refresh `eruptions/README.md` and `comparisons/principal-volumes.csv` from the registered case reports, and refresh the field-semantics validation table from the archived holdouts.

Draw solid median isopachs at one line weight. The outermost level is the thickest power-of-two level in centimetres enclosing at least 90% of the modeled records, with a 1 cm minimum. The innermost is the thickest doubling level whose connected footprint contains the vent coordinate and at least one modeled observation. Use these limits at all three scales and record the actual outer coverage and innermost support. Use downward triangles for all upper limits and scale-matched DEM relief as the background. Label the full eruption name, age and mapped fallout from the registry. Inspect all three views and retain the contour support record, including extrapolation in unsampled sectors. Show thickness versus square root of area with whole-Earth integration and the multi-segment exponential, power-law and Weibull alternatives. Preserve contour eligibility, failed extrapolations and identifiable tail warnings. [Map and volume rules](docs/OUTPUTS.md)

## Verify and preserve

```sh
python -m pytest -q
python scripts/check_repository_navigation.py
python -m benchmarks.verify_sources
python -m benchmarks.wrapped_angular.verify
python -m benchmarks.wrapped_angular.field_validation --verify
python -m benchmarks.wrapped_angular.survey_extent --verify
python -m benchmarks.research_status --verify
```

Run the affected source checks and match the fit to the registered input by checksum. Preserve source data, omitted-site decisions, numerical warnings and earlier editions with immutable revisions. Keep the inputs required by active checks locally and leave unrelated work in progress untouched. [Publication and retention policy](docs/maintenance/README.md)
