# From a question to a defensible change

[One session](SESSION.md) · [Open questions](README.md) · [Why the present choices were made](DECISIONS.md) · [Recovery](CONTINUITY.md)

For an [independent reading](REVIEW.md), the director checks earlier work and prepares the question without revealing the proposed conclusion. Preserve the first answer before any comparison.

Choose the relevant path below. Retain the study-specific protocol when it sets a stricter condition. A source audit, a numerical experiment and a catalogue release can each be useful, reviewable outcomes.

## Decide what would count as evidence

Start a short study note in the case audit or comparison directory. Define the mapped event, phase, domain, quantity and units. State the current explanation and the strongest competing one. Specify which observation or diagnostic can discriminate them, how large a change matters and which result would leave the issue undecided. Cite the starting revision and source edition. Prefer a question the available evidence could actually falsify.

For a prospective comparison, commit the protocol and input identities before generating or inspecting outcomes. Include competing methods, exclusions, grouping, scores, precision checks, decision criteria and a plan for failures. Identify who has seen which evidence. Preserve deviations with timing, reason and impact. A second pass over known answers tests reproducibility or guides development. Reserve a new independent test for confirmation.

## Field evidence and new eruptions

1. Inspect [intake](../NEW_ERUPTION.md), [site evidence](../../templates/SITE_EVIDENCE.md), the registry, older editions and pending surveys. Search across aliases, receiving regions, local languages, cruises, station IDs and supplements. Consider archives outside the main dispersal axis. Prefer a new constraint on a consequential gap to more copies of a familiar table. Log what was searched, when, what remained inaccessible and exactly what could reopen the search.
2. Cite the inspected source for each candidate. Record author, year, stable identifier, table, page, row, native units, position and datum where reported. Identify gaps. Preserve original qualifiers and conversions. A compiler and the source it copies do not give independent observations. Reconcile all localities and nearby duplicates across sources. For a missing field in a figure use the [registration and plate audit](../methods/map-digitization.md) only after pursuing underlying data.
3. Test provenance before assigning a number. Check chronology, thickness versus loading, in-place fallout versus current deposits or redistribution, collection windows, completeness and sediment mixing. Use [the inclusion guidance](../NEW_ERUPTION.md#auditing-compilations-and-field-records) to retain defensible points, ranges and bounds under explicit assumptions. Preserve excluded candidates, conflicts and expected bias. Follow [non-measured sites](../methods/sites-without-measured-thickness.md) and the [fit and score conventions](../methods/reported-minimum-fitting.md). A location alone supplies no thickness.
4. Scale independent review to geological plausibility, uncertainty and potential consequences. Where possible, have a separate reader reconstruct consequential joins, units, contacts or positions before seeing the proposed answer. For influential interpretations, quantify the effects of defensible alternatives and omission. Freeze the case edition before fitting. Revise the ledger, fitted and reported tables, registry, linked observation atlas, models and release together when changing the accepted evidence. An incomplete packet belongs in the audit or a separate review branch.

Record the planned route and actual searches separately. Seek the date, crew, access conditions, surface, depth threshold, unsuccessful searches, result retention and reasons for skipping or adding sites. Did a discovery or a blank change the next stop? A blank on an itinerary could be an omitted limit, a lost observation or a place nobody reached. Treat it as a limit only if the evidence warrants that inference. [A two-site calculation](../methods/paired-visits.md) shows how two search patterns with identical visit rates can reverse a survey ranking. [The comparison rule](../methods/visit-order.md) assumes independent readings and search decisions made without them. If the first result changes the search, [keep each attempt number](../methods/repeat-visits.md) and check how the archive selected a final depth.

In multi-table archives trace the path from spot to grain, specimen, bed, section and event as far as the evidence permits. Compare independent identifiers before normalizing them. Audit both repeated keys with different values and repeated values with different keys. Test the effect of plausible duplicates on the interpretation. See the [Unalaska analysis](../../data/audits/unalaska-holocene/identities/README.md) and [Veniaminof descriptions](../../data/audits/veniaminof-holocene/README.md). A sample count by itself says little about the number of independent thickness observations.

For a set of fits, record the intended membership before launching calculations. Verify each edition against that list at handover. Use the [field reconstruction roster](FIELDS.md) for proposed principal surveys or a study's own complete registered design. A command that lists finished jobs alone will miss an unstarted case.

Use lawful public or currently authorized private access. Cite stable public identifiers and precise locators even if a licensed copy enabled a reading. Preserve redistributable facts, permitted source files, hashes and replay instructions. Keep restricted works, account details, institutional access paths, credentials and transient links out of public history, logs, figures and metadata. If a required plate cannot be released, document the rights gap and seek an openly licensed table or authorized reconstruction before promoting the site.

Choose the storage boundary at intake. For newly acquired third-party material, keep the following separation unless sharing the specific contents at the destination is authorized.

| Item | What another session should be able to do |
| --- | --- |
| Original document, spreadsheet, raster, API response, grid or layer subset | Identify the edition, page, sheet, layer or query and expected digest. Obtain and keep the material separately under its own access conditions. |
| Reportable observation or inference | Follow the citation and the original unit, see the selection and uncertainty, and reproduce the calculation from permitted facts. Check for extensive reproduction of the source when rows accumulate. |
| Software, figures and replay | Test the method with a small constructed example. Reproduce the published findings wherever the evidence permits. For checks needing a local source, document the optional input, identity check and limits of the source-free result. Label a skipped check explicitly. |

Decide the scope of transfer before collecting evidence. Include the planned analysis, numerical diagnostics, figures, manuscript, logs and intermediate files. **The decision must cover derived work too**, including newly generated results even when all inputs are already available elsewhere. A source-free file format cannot resolve a source-dependent permission question. Obtain any required destination-specific review before the first transfer. A pull request may require first publishing a branch.

A reuse licence can permit scientific use without settling the authority of this session to transfer files. A crop, subset, reprojection, base map, attachment or encoded payload may still carry the source. Inspect the proposed outputs themselves. Prefer citation and independently testable findings when authorization is unresolved. Do not switch delivery channels or change the encoding to evade a restriction.

Check what will leave the workspace **before publishing any research branch**, including parent commits, attachments and outputs generated from third-party files. Distinguish permission to read a source, its terms for reuse and authorization to share the proposed contents through the chosen service. Check the entire outgoing history, including intermediate or subsequently removed files. For example, review `git log --stat BASE..HEAD` and `git rev-list --objects BASE..HEAD` against the intended upstream base. Inspect contents before relying on file names. Keep source copies in authorized external storage when disclosure is limited. Record public source identifiers and cryptographic hashes, the specific authorized findings, and what could be checked without those copies.

For a [worked example of two verification levels](../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/README.md), the default Calbuco check uses the public feed and a discrepancy record. The optional local check re-reads a separately obtained Table S3. Record which level passed. If a transfer is blocked, respect the decision for the affected work. Preserve a [local handover](CONTINUITY.md#when-a-result-stays-local) where authorized. Continue with an independent question whose evidence and permissions are clear. Do not assume that a new representation or summary resolves the issue. A deleted remote reference cannot establish that a provider has erased the object.

### Find a station across tables

The agenda search covers handovers, registered designs and selected examples. A locality can be documented elsewhere. For director triage in a trusted checkout, the [station reader](../../scripts/research_sites.py) locates records in one current case without importing the scientific package or opening fit results. Do not use it for a blind reading outside its permitted evidence. Check the case, edition, local changes, restrictions and proposed paths first.

~~~sh
python -IS scripts/research_sites.py --list
python -IS scripts/research_sites.py --case SLUG --files
~~~

Replace `SLUG` with a listed identifier. The second command reads the registry and checks path availability without opening the listed files. Select a case only if the evidence is in scope. Use `--registered-only` with any case command to omit nearby ledgers. In a restricted selection keep the reader with [research_brief.py](../../scripts/research_brief.py), the [registry](../../data/datasets.json) and the authorized files from the same revision. Neither the reader nor the full registry is required in the standard small handover.

~~~sh
python -IS scripts/research_sites.py --case SLUG --id EXACT_IDENTIFIER
python -IS scripts/research_sites.py --case SLUG --find "place name"
~~~

1. Use `--id` for a complete case-sensitive key, with punctuation and leading zeros. It tests only `EvidenceID`, `evidence_id`, `id` and `record_id`. A file with none of them is explicitly skipped in this mode. Check each column's missing and repeated keys, and investigate one-to-many mappings before joining. Repeated entries count appearances after the first.
2. Use `--find` for a source label, site name, profile, variant spelling or reference. This tests each CSV cell separately using the agenda's phrase rules. Accents, case and punctuation are relaxed. A digit block stays intact, so `AB-07` can match `AB07` but neither `AB-7` nor `AB-071`. A mention in a citation or an `accepted_id` cross-reference is a lead. It does not identify the station by itself. Check all variants and both directions of a link.
3. Recover the matching columns at the stated physical lines. The logical CSV record counts the header as 1. A quoted newline changes the line numbers that follow it. Look up the **source's own** row key and unit before going back to its table or plate. Keep separate reported, fitting, pseudo, archive-only, excluded and duplicate records. Do not count matches, sites, samples and independent observations interchangeably.
4. Preserve the query, scope, revision, changed paths, file digests and relevant identifiers with the study. `--json` returns the query, scope, paths, local file identities and hits. Record the revision and any local modifications separately. Keep source-dependent results within the authorized storage boundary. Recover missing files before drawing conclusions from a negative search.

**Coverage.** The registered input and any separate reported table and audit come from `data/datasets.json`. The search includes available `localities.csv`, `sites.csv`, `section-register.csv`, `selection.csv` and `loading/sites.csv` relative to that audit. It lists absent candidates. These names are a discovery aid. Presence alone cannot authenticate a ledger. A newer or earlier audit, a paper, a different spelling, a supplementary table or an unregistered survey can supply other records.

When an audit exists, the reader checks its named case hash against the reported file, or the input if no separate report is registered. It checks a top-level fitting hash when supplied, the recorded principal upper limits when present and the conversion from reported to fitting bytes when both tables exist. A directory exported without Git can still pass these checks. They cannot establish the source revision, coordinate accuracy, calibration, scientific validity or independence. Use the [scientific reader](../../src/empirical_isopach/core/audit.py), the case-specific source replay and the [release checks](../maintenance/README.md) as appropriate.

A matching row can occur in both a published survey and its conversion study. Before testing a calibration, identify who collected the material, what was weighed, which records share an assumed factor and which dates or collection surfaces differ. Test disputed memberships separately. A common multiplier can change absolute prediction errors while leaving ratios between sites unchanged. Relative agreement can coexist with a serious bias in total deposition.

### Inspect the commits that will leave the workspace

The [outgoing history reader](../../scripts/research_outgoing.py) works in a full Git checkout with Python 3.11 or newer and Git supporting `--no-lazy-fetch`. First verify the intended repository, remote ref and current upstream revision. The example assumes this is `origin/main` and it is an ancestor of the proposed head. Record both IDs before review.

~~~bash
base=$(git rev-parse --verify 'origin/main^{commit}')
proposed=$(git rev-parse --verify 'HEAD^{commit}')
python -IS scripts/research_outgoing.py --base "$base" --head "$proposed"
git --no-lazy-fetch --no-replace-objects log --format=fuller --stat "$base..$proposed"
~~~

The reader walks all outgoing commits, compares each tree to its first parent and cross-checks a second inventory of newly reachable Git objects. It follows the other parents through their own histories. A final deletion, a discarded side branch merged into the history and reuse of an existing file under a different path are visible. A root commit has no parent. The reader checks it against an empty tree. Files are inspected from committed blobs without fetching missing objects. The checkout stays unchanged.

Use `--json` for a local manifest of paths, modes, object IDs, hashes, sizes and reasons to inspect particular versions. Keep that manifest private. Names can themselves disclose information. For a change expected to consist of small text files, `--expect-text` exits with code 1 on format flags. This includes possible source material. It flags files in source directories such as `data/sources` even when the file is a short citation. It also flags common spatial JSON records, embedded images and encoded objects, binary files, PDFs, links, unusual names, large files, Git LFS pointers and unfamiliar extensions. Treat each flag as a reason to inspect the specific version, including the contents of an archive where permitted. Record the basis for retaining any flagged version in the local review. These heuristics will also catch some source code and can miss ordinary tables or unfamiliar encodings. Exit 2 indicates that inspection failed. Reconcile divergent branches or use a complete authorized checkout when the comparison cannot be made. Recheck both IDs before publishing the specific reviewed head.

Even with zero flags, read the diff and commit messages and check sources, reuse terms, permissions and the destination. Even a small CSV can contain an entire restricted table. The reader covers a single commit range. Review tags, attachments, notes, submodule contents, uncommitted files, LFS transfers and anything else sent separately. If an object cannot be shared, preserve it in authorized storage and prepare a new reviewable history from the permitted base. Do not rely on deleting it in a later commit. Recheck the entire replacement range.

## Inference and validation

- Follow [method review](../ADDING_METHOD.md), [validation](../VALIDATION.md) and [the scientific definitions](../methods/wrapped-angular-covariance.md). Isolate one change at a time and use matched sites, event semantics, spatial splits and integration domains. Separate the observation law, latent field, transport and volume assumptions. Compare interactions explicitly when a one-change result depends on the other choices.
- Begin with a manufactured field, limiting case, direct derivation or independent implementation. Challenge the solver, screen, quadrature, tail sampling and floating-point sensitivity separately. Save versions, input and code digests, seeds, settings, tolerances, denominators, missed cases and failures. Replicating an implementation can reproduce its mistakes.
- Define what a predictor could know before observing the test response. For a test of new locations, select groups and buffers without their responses. Fit the observation error, model, tuning rule and local direction on training information. Track repeated stations, systems, phases, dependence between folds and observation types. Report coverage, signed bias, uncertainty and paired differences by group. Distinguish predictions inside the footprint, extrapolation outside it and tests with known volumes. Inspect maps and geological counterexamples. Stable calculations and accurate site forecasts each leave whole-deposit behavior to test.
- Test the whole selection procedure. Perturb a withheld value while keeping the site in the test set. Inspect which *other* sites enter training and which fitted errors or transformations change. Test detection status separately if it is learned at the visit. If the task intentionally conditions on an outcome-dependent selection, name the narrower target, include a response-independent comparison where feasible and avoid claiming performance at unsampled sites. [Calbuco worked example](../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/compiler/README.md) · [Which holdouts can change their own training sets?](../../comparisons/wrapped-angular-covariance/fold-independence/README.md)
- For a survey-wide count, retain site identities, the eligible population and the training records behind each forecast. State whether the event names particular sites or counts errors anywhere. Check a single held group separately from the pooled result. A training report for one forecast can be a scored response for another. To simulate a pooled count, repeat the joint survey and all refits together. [Why the count can change](../methods/report-refitting.md)
- Keep a protected experiment sealed until its declared completeness and identity checks pass. Use count-only readers when supplied. No partial scoring, model choice by interim results or replacement of incomplete outcomes with favorable ones. If a protocol is compromised, disclose when and how, label the evidence accordingly and design a genuinely independent follow-up.
- Before changing a general method, assess failures as well as gains across contrasting real surveys and independent known targets. Show the effect on previous conclusions, physics, uncertainty and reproducibility. A conditional improvement on one problematic eruption supports investigation. A change to the default needs evidence at its intended scope and recorded independent critique.

## From findings to published products

Compare each consequential result with the current release. Decide separately for findings that can stand on their own. Record the decision with the affected study or [topic](README.md#maintain-the-agenda), including the evidence, reason and what remains to be done.

| Decision | What follows |
|---|---|
| Adopt | Apply the correction or improvement. Link the revised product and the edition it supersedes. |
| Publish provisionally | Put the qualified result or alternative beside the relevant estimate. State what limits its use and what would justify promotion. |
| Defer | Identify the specific missing evidence, computation or permission, the affected product and the next feasible step. |
| Do not adopt | Preserve the counterevidence, reason and any condition that would reopen the decision. |

The publication specialist traces dependencies and checks the release with the director. Follow changed observations through the registry, fitting and reported tables, observation plates, reconstructions, validation, volumes, case pages, catalogue and atlas. For method changes identify every affected case. Regenerate dependent outputs, inspect maps, verify checksums and test reproducibility. If only interpretation changes, update the relevant products and check that the underlying numbers stayed fixed. Preserve earlier editions and the independence of reserved tests.

During a [dedicated session](SESSION.md#session-cadence), compare past audits and experiments with what a reader can download today. Include older work outside the active agenda. Prioritize consequential errors and ready improvements, implement what is justified and leave unfinished items with the affected topics. A merged investigation can still have publication work outstanding.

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
