# From a question to a defensible change

[One session](SESSION.md) · [Open questions](README.md) · [Why the present choices were made](DECISIONS.md) · [Recovery](CONTINUITY.md)

Choose the relevant path below. Retain the study-specific protocol when it sets a stricter condition. A source audit, a numerical experiment and a catalogue release can each be useful, reviewable outcomes.

## Decide what would count as evidence

Start a short study note in the case audit or comparison directory. Define the mapped event, phase, domain, quantity and units. State the current explanation and the strongest competing one. Specify which observation or diagnostic can discriminate them, how large a change matters and which result would leave the issue undecided. Cite the starting revision and source edition. Prefer a question the available evidence could actually falsify.

For a prospective comparison, commit the protocol and input identities before generating or inspecting outcomes. Include competing methods, exclusions, grouping, scores, precision checks, decision criteria and a plan for failures. Identify who has seen which evidence. Preserve deviations with timing, reason and impact. A second pass over known answers tests reproducibility or guides development. Reserve a new independent test for confirmation.

## Field evidence and new eruptions

1. Inspect [intake](../NEW_ERUPTION.md), [site evidence](../../templates/SITE_EVIDENCE.md), the registry, older editions and pending surveys. Search across aliases, receiving regions, local languages, cruises, station IDs and supplements. Consider archives outside the main dispersal axis. Prefer a new constraint on a consequential gap to more copies of a familiar table. Log what was searched, when, what remained inaccessible and exactly what could reopen the search.
2. Trace each candidate to author, year, stable identifier, table, page, row, native units and position with datum. Preserve original qualifiers and conversions. A compiler and the source it copies do not give independent observations. Reconcile all localities and nearby duplicates across sources. For a missing field in a figure use the [registration and plate audit](../methods/map-digitization.md) only after pursuing underlying data.
3. Test provenance before assigning a number. Check chronology, thickness versus loading, in-place fallout versus current deposits or redistribution, collection windows, completeness and sediment mixing. Keep defensible points, ranges and bounds. Preserve excluded candidates, conflicts and expected bias. Follow [non-measured sites](../methods/sites-without-measured-thickness.md) and the [fit and score conventions](../methods/reported-minimum-fitting.md). A location alone supplies no thickness.
4. Ask another reader to reconstruct consequential joins, units, contacts and positions from the source before seeing the proposed answer where possible. Quantify alternative defensible readings and deletions. Freeze the case edition before fitting. Revise the ledger, fitted and reported tables, registry, linked observation atlas, models and release together when changing the accepted evidence. An incomplete packet belongs in the audit or a separate review branch.

In multi-table archives trace the path from spot to grain, specimen, bed, section and event as far as the evidence permits. Compare independent identifiers before normalizing them. Audit both repeated keys with different values and repeated values with different keys. Test the effect of plausible duplicates on the interpretation. See the [Unalaska analysis](../../data/audits/unalaska-holocene/identities/README.md) and [Veniaminof descriptions](../../data/audits/veniaminof-holocene/README.md). A sample count by itself says little about the number of independent thickness observations.

For a set of fits, record the intended membership before launching calculations. Verify each edition against that list at handover. Use the [field reconstruction roster](FIELDS.md) for proposed principal surveys or a study's own complete registered design. A command that lists finished jobs alone will miss an unstarted case.

Use lawful public or currently authorized private access. Cite stable public identifiers and precise locators even if a licensed copy enabled a reading. Preserve redistributable facts, permitted source files, hashes and replay instructions. Keep restricted works, account details, institutional access paths, credentials and transient links out of public history, logs, figures and metadata. If a required plate cannot be released, document the rights gap and seek an openly licensed table or authorized reconstruction before promoting the site.

Check what will leave the workspace **before publishing any research branch**, including parent commits, attachments and outputs generated from third-party files. Distinguish permission to read a source, its terms for reuse and authorization to share the proposed contents through the chosen service. Check the entire outgoing history, including intermediate or subsequently removed files. For example, review `git log --stat BASE..HEAD` and `git rev-list --objects BASE..HEAD` against the intended upstream base. Inspect contents before relying on file names. Keep source copies in authorized external storage when disclosure is limited. Record public source identifiers and cryptographic hashes, the specific authorized findings, and what could be checked without those copies.

For a [worked example of two verification levels](../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/README.md), the default Calbuco check uses the public feed and a discrepancy record. The optional local check re-reads a separately obtained Table S3. Record which level passed. If a publication is blocked, respect that decision. Preserve the local evidence and prepare only a permitted, independently reviewable subset. A deleted remote reference cannot establish that a provider has erased the object.

## Inference and validation

- Follow [method review](../ADDING_METHOD.md), [validation](../VALIDATION.md) and [the scientific definitions](../methods/wrapped-angular-covariance.md). Isolate one change at a time and use matched sites, event semantics, spatial splits and integration domains. Separate the observation law, latent field, transport and volume assumptions. Compare interactions explicitly when a one-change result depends on the other choices.
- Begin with a manufactured field, limiting case, direct derivation or independent implementation. Challenge the solver, screen, quadrature, tail sampling and floating-point sensitivity separately. Save versions, input and code digests, seeds, settings, tolerances, denominators, missed cases and failures. Replicating an implementation can reproduce its mistakes.
- Define what a predictor could know before observing the test response. For a test of new locations, select groups and buffers without their responses. Fit the observation error, model, tuning rule and local direction on training information. Track repeated stations, systems, phases, dependence between folds and observation types. Report coverage, signed bias, uncertainty and paired differences by group. Distinguish predictions inside the footprint, extrapolation outside it and tests with known volumes. Inspect maps and geological counterexamples. Stable calculations and accurate site forecasts each leave whole-deposit behavior to test.
- Test the whole selection procedure. Perturb a withheld value while keeping the site in the test set. Inspect which *other* sites enter training and which fitted errors or transformations change. Test detection status separately if it is learned at the visit. If the task intentionally conditions on an outcome-dependent selection, name the narrower target, include a response-independent comparison where feasible and avoid claiming performance at unsampled sites. [Calbuco worked example](../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/compiler/README.md)
- Keep a protected experiment sealed until its declared completeness and identity checks pass. Use count-only readers when supplied. No partial scoring, model choice by interim results or replacement of incomplete outcomes with favorable ones. If a protocol is compromised, disclose when and how, label the evidence accordingly and design a genuinely independent follow-up.
- Before changing a general method, assess failures as well as gains across contrasting real surveys and independent known targets. Show the effect on previous conclusions, physics, uncertainty and reproducibility. A conditional improvement on one problematic eruption supports investigation. A change to the default needs evidence at its intended scope and recorded independent critique.

## Review and leave a usable record

Keep the primary record beside the evidence. The following is a compact outline, with fields combined when appropriate. A study's existing protocol, receipt and README can supply most of it by link.

| Record | What another researcher needs |
|---|---|
| Question and alternatives | Target, effect of interest, rival mechanism, predeclared or exploratory status |
| Identity and provenance | Date in UTC, full input or starting Git revision, versions, locators, file hashes, rights and missing evidence |
| Method and replay | Exact command, inputs, settings, output paths, expected counts or checks, observed cost and safe restart unit |
| Evidence | Measured or reported values separate from conversions, assumptions, model estimates, interpretations and speculation |
| Critique | Strongest counterexample, independent reviewer or check, shared dependencies, unresolved disagreements and limits |
| Decision | Retain, revise, reject or defer, effect size and uncertainty, scope, what would reverse it and a link to the superseded result |
| Publication | Checks completed and failed, provisional versus released files, unchanged defaults and remaining obligations |

Run the [relevant checks](../../benchmarks/README.md) and [publication review](../maintenance/README.md). For changes to accepted inputs or defaults, verify the installed wheel outside the checkout as well as the tracked files. Inspect all affected graphics and receipts. Make the next decision easy to find by updating the [handover](README.md#maintain-the-agenda). Record general changes in [the decision history](DECISIONS.md). Git preserves older priorities. Avoid copying the same result into multiple mutable lists.
