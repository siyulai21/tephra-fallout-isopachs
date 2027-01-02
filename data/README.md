# Eruption data and sources

The dataset catalogue pairs each accepted CSV with its source audit and model settings. Use the case home for observation counts and results. [Dataset catalogue](datasets.json) · [Accepted datasets](inputs/README.md) · [Eruption results](../eruptions/README.md)

The source audits explain how published observations became model inputs. An evidence ID identifies a source row, its reported units, any conversion and its use as a thickness measurement, a bound or a contextual record. Use the registered CSV for a new fit. A case can have a newer field audit than its last published fits. The accepted-input index links each current source selection to the table used for fitting. [Source audits](audits/README.md) · [Source material](sources/README.md)

The [accepted datasets index](inputs/README.md) preserves the exact source survey wording required for historical replay. Its point convention applies to the **Fitting CSV**. Select the phase table for the current section method.

For every registered eruption, `reported_file` identifies the geological table and `file` identifies its signed survey fitting table. Both retain the source row order. Keep separate paths even when no reported minima need conversion and the bytes agree. [Preparing source and fitting tables](../docs/methods/reported-minimum-fitting.md)

Set `"wrapped_archive": false` in [the registry](datasets.json) for a new eruption first published with Angular Reach and no historical wrapped fit. Older entries require their original files by default. When revising a wrapped case, mark the original entry in `previous_inputs` with `"wrapped_archive": true` to keep its CSVs, audit and probe inventory tied to the historical fit. The live interactive atlas and master export use the current entry. See the [Shikotsu core corrections](audits/shikotsu-1/README.md#pacific-core-corrections).

Only the current `file`, `reported_file` and `phases_file` entries belong in [inputs](inputs/README.md). The registry’s `previous_inputs` records the historical files for signed comparisons. The [earlier controls](https://github.com/siyulai21/tephra-fallout-isopachs/tree/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay) and [original published filenames](https://github.com/siyulai21/tephra-fallout-isopachs/tree/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions) remain in the last full revision. See the [replay instructions](../docs/methods/model-retirement.md#reproduce-or-retrieve-an-older-result) to recover those files for historical tests. The installed package contains the accepted surveys. Historical controls add no sites to the catalogue.

The primary [single and joint SPS fits](../docs/methods/section-evidence.md) use `phases_file` in `data/datasets.json`, including for a single package. Keep reported bounds in this register. The `file` conversion described here belongs to the source survey. Keep signed earlier reported and fitting files in `previous_inputs` when a survey changes. Promote verified revisions directly to the primary catalogue, including the interactive atlas, current model fit, master export and case page.

Where a survey was rebuilt from phase observations, its earlier source table carries `"phase_baseline": true` inside `previous_inputs`. It may have different positions, station IDs or sampling scope. Use `python -m benchmarks.phase_sources --verify-companions` to replay the field decisions and compare the reported and fitting bytes. The original comparison uses the inputs marked `"wrapped_archive": true`. It may predate even that baseline.

For [Aniakchak](audits/aniakchak-1931/PHASES.md) and [Aira](audits/aira-osumi/PHASES.md) the expanded edition changes the target from opening fall to preserved airborne material across phases. Missing beds can leave only a minimum on the sequence. A ceiling on a single bed cannot cap an unknown total. Compare these surveys with care, especially where few complete measurements are available.

For [Pinatubo](audits/Pinatubo-1991/PHASES.md), the register separates A, B, C1, C2 and D. The expanded field uses a single preserved package per position, with the offshore ash undivided. Cross-map proximity alone cannot establish a sequence.

For [Taupō](audits/taupo-232/PHASES.md), the register covers the opening ash through the Taupō Plinian fall (Y1–Y5). The expanded field uses 248 minima and nine undivided distal beds. The archived Rn-C field describes one bed within Y4.

For [Askja](audits/askja-1875/PHASES.md), anonymous C and D dots keep separate section IDs. Two rim logs support sums. Six pits in Seyðisfjörður preserve undivided distal ash. Only one of those pits gives a measured bed thickness.

For [El Chichón](audits/el-chichon-1982/PHASES.md), the register separates March A1, early April A2, B and C. Grouped A beds stay together. A marsh core in Tabasco records the eruption without resolving the phase. The original Carey survey still measures B alone.

For [Cerro Hudson](audits/hudson-1991/PHASES.md), two port reports record the first fall. Seven southeast columns resolve part of the second fall into beds. The expanded survey also includes three Argentine field areas and revises two Chilean sections. The archived map retains the Phase II input.

For [Fuji](audits/fuji-1707/speedway/README.md) and [Cordón Caulle](audits/cordon-caulle-2011/README.md), the expanded fields use one constraint per section across the recorded airfall phases. Sum disjoint beds only at the same section. A complete stack supplies its measured total. For partial stacks and those without verified top and base, retain the sum of the known lower endpoints as a minimum. The signed survey fits depend heavily on the point convention. The current section fits remain sensitive to their initial scale.

For [Satsuma](audits/Sakurajima-Satsuma/PHASES.md) the expanded field replaces two mixed columns with preserved fall intervals and restores both endpoints of three archaeological ranges. [Bunmei and An-ei](audits/Sakurajima-historical/PHASES.md) share one excavation with different preservation. For [Hunga](audits/hunga-2022/PHASES.md), three Nomuka-iki layers replace a disputed bulk minimum. Two marine ceilings apply only to individual caps. These editions retain independently reported undivided readings even where the original contacts are uncertain.

[Vesuvius 1631](audits/vesuvius-1631/README.md#fall-beds-by-section) separates the main fall and late ash. The [four Mocho-Choshuenco tables](sources/mocho-choshuenco/README.md#airfall-across-phases) recover additional layers and lake sections outside the targets of the original maps.

[Shikotsu](audits/shikotsu-1/PHASES.md) uses the [reassessed Pacific cores](audits/shikotsu-1/README.md#pacific-core-corrections) in both surveys. The expanded field revises the B column at Opoppu and the scope of six basal packages. [Aso-4](audits/Aso-4/occurrence-review/PHASES.md) adds two MD179 sediment bounds and revises the coordinates of SG06, 1150A, U1422D and U1425B. [Tajogaite](audits/tajogaite-2021/PHASES.md) separates interim beds from later totals and includes three additional sites. The phase tables also retain qualified logs outside these fits. Use each edition on its own.

The [Novarupta revision](audits/novarupta-1912/LAYERS.md#kodiak-and-shuyak) adds six island profiles and treats the preserved Lower Mageik Creek stack as a minimum. Two additional local sections enter only the phase register.

The [Calbuco survey](audits/calbuco-2015/TEPU.md) adds two falls at the Tepu tree and five sections from the June transects. Its 211-site primary CSV distinguishes original and preserved thickness in the field workbooks. At CAL112 the surviving 7–8 cm sets a minimum of 7 cm on the full deposit.

## Publishing an expanded survey

Use one primary field per eruption. Register the revised reported and fitting CSVs directly in [datasets.json](datasets.json). Preserve the source evidence, the definition of the mapped fall, both file hashes and the phase register hash in the audit. Link the section decisions and sensitivity tests through `accounts` in that audit. Each physical section contributes at most one constraint to the primary fit.

Run the [section publication procedure](../scripts/README.md#phase-layers-and-relief) once per revised register. Review all three map scales, bounds and held-out predictions. Rebuild and verify both catalogues, the master observations, case pages, citations and web maps.

## Phase table columns
- `SectionID`: Unique ID linking rows demonstrably measured at the exact same physical outcrop/core (never shared across non-coincident nearby coordinates).
- `Phases`: Exact stratigraphic unit set $S_i$ represented by the row (e.g., A, B, A+B, ALL, or undifferentiated; if ambiguous, list candidate sets separated by `|`, e.g., `A|A+B`).
- `SequenceScope`: One of `single_phase`, `phase_subset`, `cumulative_all`, `undifferentiated_distal`.
- `PhaseAttribution`: One of `certain`, `ambiguous`, `unknown`.
- `ThicknessCompleteness` describes the individual bed or package. Use `complete`, `minimum`, `upper_limit` or `range`.
- `SectionCompleteness` follows `ThicknessCompleteness` in the CSV. Repeat the same value (`complete` or `partial`) on every row of a physical `SectionID` within that eruption. A lower limit or `minimum` always requires a `partial` section.
- `DepositType` describes the measured deposit. Use `main_fall` for main pumice, scoria or equivalent fallout, `associated_fall` for co-Plinian or co-ignimbrite fallout, `combined` for a measurement known to include both types and `unknown` where unresolved. The [deposit type standard](../docs/NEW_ERUPTION.md#deposit-type) applies per reading, independently of phase and grain size.

Use the [phase template](../templates/phases.csv) and [section completeness standard](../docs/NEW_ERUPTION.md#section-completeness). A verified intact local deposit is `complete` even if only some eruption phases reached the site. Use `partial` for selected units, interim deposits or probable loss. Where contacts are unclear, judge the coverage from the survey purpose, timing and preservation, and record the inference in the case audit. Phase attribution and deposit type can each be `unknown`. Section coverage must be `complete` or `partial`. Keep only disjoint beds at a section. For example, [St Vincent SVG-55](inputs/soufriere-st-vincent-2021-phases.csv) has U1 and U2 readings of 10 and 1.5 cm. Both carry `complete`. The [11.5 cm survey reading](inputs/soufriere-st-vincent-2021-sequence-reported.csv) checks the sum. Never append the same total or zeroes for unseen units.

Store this decision only in the eruption's registered `phases_file`. Leave cases without phase tables alone. Validate all registered files with `python -m pytest -q tests/test_phases_schema.py`.

## Combined observation table

The [interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/) adds `fit_event` and the full audited `source` to the site and catalogue CSV downloads. Read the site `fit_event` as a source survey event. The section solver restores lower bounds after initialization. Phase downloads include the original citations even for eruptions without a joint map.

[Download all observations](all-observations.csv) as UTF-8 CSV. This export includes each accepted record once, in eruption slug and reported table order. It excludes synthetic points, historical editions and archive-only records. Some rows describe a single phase, a derived constraint or a provisional interpretation. Use the [case catalogue](../eruptions/README.md) to check scope and uncertainty. Use the registered input for fitting.

| Column | Meaning |
|---|---|
| `eruption_slug`, `site_id` | Joint record key. The ID is the evidence ID when supplied, otherwise `row-N` in this edition. Several records can share coordinates. |
| `lat`, `lon` | WGS84 decimal degrees. |
| `qualifier`, `thickness_cm` | A `measurement` gives the adopted thickness. A `lower_limit` or `upper_limit` gives the threshold in the indicated direction. The survey point encoding preserves this qualifier. |
| `lower_cm`, `upper_cm` | Both endpoints for an `interval`. Its single thickness field stays empty. |
| `site_name`, `source_row` | Site label where supplied and record number in the registered reported CSV, counting its header as 1. |
| `source_doi` | One supporting publication, compilation or dataset identifier when established. Blank when unavailable or unresolved. Follow the source row and audit for additional contributors, qualifiers and attribution. |

The [DOI lookup](observation-dois.json) groups evidence IDs by eruption, DOI and supporting repository path. It supplies citations missing from inputs and overrides ambiguous references, including blanks where only an ancillary DOI was available. Other records use the first DOI in the reported citation. Cite the [software](../CITATION.cff), the source studies and the revision used. See the [third-party notices](../THIRD_PARTY_NOTICES.md).

## CSV schema

The required columns are `Lon`, `Lat`, `Thickness`, `Vent Lon` and `Vent Lat`.

- Coordinates: WGS84 decimal degrees. Thickness: centimetres.
- Supply a consistent complete vent pair on at least one row.
- Optional `Pseudo`: blank/No/False/0 = observation; Yes/True/1 = excluded invented value.
- Set `Kind` to `measurement` (default), `upper_limit`, `lower_limit` or `interval`.
- Upper limits and lower bounds require documented, positive `Limit_cm`. A lower bound records minimum recovered thickness in the source table. The signed survey fitting table uses that value as a measurement and preserves its origin in `Reported_lower_limit_cm`. [Fitting and plotting contract](../docs/methods/reported-minimum-fitting.md)
- Optional `LogSD`: known additional standard deviation of natural-log thickness. The fitted residual nugget is separate.

In the reported source table, for a one-sided bound leave `Thickness` blank and put the positive limit in `Limit_cm`. For a two-sided interval, leave both of those fields blank and enter positive, ordered `Lower_cm` and `Upper_cm` on one row. The wrapped angular covariance model fits and scores the probability between a range’s two endpoints. Only in this survey workflow does the point convention persist throughout fitting. An upper-only row contributes the probability of a thickness at or below that limit. Preserve the source range, units and transfer assumptions in the ledger, including for partial or mixed packages. [Extracting thickness constraints from tephra occurrences](../docs/methods/sites-without-measured-thickness.md)

An example row set follows.

```csv
Lon,Lat,Thickness,Vent Lon,Vent Lat,Pseudo,Kind,Limit_cm,LogSD
-122.37,43.05,850,-122.1,42.95,,measurement,,0.10
-124.19,42.03,,,,,upper_limit,0.5,0.20
-129.96,55.43,0.01,,,Yes,measurement,,
```

The upper-limit example is not geological evidence. Missing, eroded or unsampled deposits are not zero original deposition. Invalid coordinates, zero/missing measurement thicknesses, unsupported traces and ambiguous flags raise errors. Every run records the input SHA-256 and accepted CSV row identifiers.
