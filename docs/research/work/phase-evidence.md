# Which observations cover every fallout phase of an eruption?

Reviewed 2026-12-17 UTC at `a5d71676cb7877dbe5a11e6d1aced6be358ed41a`.

> The Hōei drawings suggest two section links, but the phase boundaries conflict. Reopen with keyed logs or revised correlations. Test Pinatubo survey dates and layer D next, or the earlier Tambora units if blocked.

## Evidence

The [source inventory](../../../comparisons/phase-fields/sources/README.md) checks reported roles across [31 fitted targets](../../../comparisons/phase-fields/sources/catalogue.csv). It reviews selected joins and identifies leads for other eruptions. Treat the remaining cases as open. A complete record of opening fallout can coexist with little information on the rest of the eruption. Conversely, beds from a precursor eruption may fall outside a climactic target. The [joint modelling question](exposure.md) can progress separately.

* **Fuji 1707 Hōei.** The [17-unit survey](../../../data/audits/fuji-hoei-revision/magill-review/README.md) pairs [phase measurements](../../../data/audits/fuji-hoei-revision/magill-review/phase-marks.csv) with [supposed totals](../../../data/audits/fuji-hoei-revision/magill-review/whole-sequence.csv). DND and SBS03 agree at plot precision. See the [grouped labels](../../../data/audits/fuji-1707/layer-table.csv), [source plots and survey](../../../data/sources/fuji-1707/) and [opening-unit study](japan.md).
* **Scoped Hōei check, 17 December 2026 UTC, `17c3ce6102aa90754295cf875adb3a2bdddbeab6`.** The [comparison](../../../data/audits/fuji-hoei-revision/whole-check/README.md) and [source readings](../../../data/audits/fuji-hoei-revision/whole-check/READINGS.md) find close [ordered matches](../../../data/audits/fuji-hoei-revision/whole-check/profiles.csv) to the [1984 drawings](../../../data/audits/fuji-hoei-revision/miyaji-columns/sections.csv). TKGH01's apparent F falls above II and ASAH02's apparent K–M group falls in IV. Even [permuting the first 32 totals](../../../data/audits/fuji-hoei-revision/whole-check/capacity.csv) cannot cover every phase minimum. Extending the roster defeats this argument. The two apparent totals remain unresolved. Defer until logs, original inversion inputs or the earlier bed key resolve coverage. This check leaves the other archives unreviewed.
* **Mazama and Pinatubo.** [Young](../../../comparisons/phase-fields/sources/young.csv) has 100 sections with separate positive lower and upper pumice readings. Test the precursor interpretation and whether distal records include these beds. [Koyaguchi](../../../comparisons/phase-fields/sources/koyaguchi.csv) gives four positive same-season A, B and measured C matches. Check D, erosion and [overlapping survey records](../../../data/audits/Pinatubo-1991/other-phases/README.md).
* **Tambora, Aira and Kikai–Akahoya.** Follow [station records for F-1 through F-5](tambora.md), [later AT units](../../../comparisons/phase-fields/sources/aira.csv) and [Miyawaki and later Akahoya ash](../../../data/audits/kikai-akahoya/README.md). Current deposits, nested sublayers and redistributed ash can inflate a sum. For the Millennium Eruption, Ilopango TBJ and the Minoan eruption start with the [field leads](../../../comparisons/phase-fields/FIELD.md).

## Next test

At Pinatubo, which repeated June and December measurements identify one section with a known fallout window?

Start with K-28, K-31, K-38 and K-42. Trace the dates of A, B and C to the original reports. Look for Koyaguchi and Paladio-Melosantos repeats, original measurement dates, D accumulation after the climax, erosion and changes in exposure. Check the rest of each source. Distinguish airborne beds through the climax from later fallout before treating any sum as complete. Seek a fresh reading before showing a proposed match. Agreement between publications using the same survey cannot validate a total.

For any selected eruption, define the event window and included airborne units first. Search across all phases and distances, including local archives, co-ignimbrite ash, mixed beds, exposure limits and the ends of cores. Follow [field intake](../../NEW_ERUPTION.md) and the [site worksheet](../../../templates/SITE_EVIDENCE.md). Prioritize a missing phase, spatial gap or ambiguous cumulative record that could change the estimate. Record negative searches and the evidence needed to reopen them.

## Decision

Keep a phase, a subset, a verified complete deposit and an undifferentiated bed distinct. Preserve attribution alternatives, ranges, minima, shared contacts and repeated measurements. A nearby exposure, a survey blank or an isopach cannot supply the missing thickness. Require credible local deposition and preservation before using a lower bound. Keep unit-specific estimates labelled as such. A new full-deposit reconstruction needs its own source decisions, uncertainty analysis and comparisons before any release change.

## Recovery

For the scoped check run `python -m benchmarks.pacific_hoei_totals --verify`, `python -m benchmarks.pacific_hoei_contacts --verify` and `python -m pytest -q tests/test_pacific_hoei_totals.py`. The study links both designs and the optional original scan replay.

At the reviewed revision run `python -IS benchmarks/phase_sources.py` for five tables (31, 138, 24, 12 and 52 rows), `python -m benchmarks.pacific_hoei_magill --verify` for the Hōei plot recovery and `python -m pytest -q tests/test_phase_sources.py tests/test_pacific_hoei_magill.py`. The [inventory design](../../../comparisons/phase-fields/sources/PLAN.md) covers the completed check. A new field audit or spatial experiment needs its own scope. No station has been added by this inventory.
