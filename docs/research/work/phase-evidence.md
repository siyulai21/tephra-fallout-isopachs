# Which observations cover every fallout phase of an eruption?

Reviewed 2026-12-17 UTC at `a5d71676cb7877dbe5a11e6d1aced6be358ed41a`.

> The Pinatubo road section spans A–D but ends during ashfall. Seek a dated revisit or the original column keys. Check Mazama’s lower pumice and distal eruption window next, or earlier Tambora units if blocked.

## Evidence

The [source inventory](../../../comparisons/phase-fields/sources/README.md) checks reported roles across [31 fitted targets](../../../comparisons/phase-fields/sources/catalogue.csv). It reviews selected joins and identifies leads for other eruptions. Treat the remaining cases as open. A complete record of opening fallout can coexist with little information on the rest of the eruption. Conversely, beds from a precursor eruption may fall outside a climactic target. The [joint modelling question](exposure.md) can progress separately.

* **Fuji 1707 Hōei.** The [17-unit survey](../../../data/audits/fuji-hoei-revision/magill-review/README.md) pairs [phase measurements](../../../data/audits/fuji-hoei-revision/magill-review/phase-marks.csv) with [supposed totals](../../../data/audits/fuji-hoei-revision/magill-review/whole-sequence.csv). DND and SBS03 agree at plot precision. See the [grouped labels](../../../data/audits/fuji-1707/layer-table.csv), [source plots and survey](../../../data/sources/fuji-1707/) and [opening-unit study](japan.md).
* **Scoped Hōei check, 17 December 2026 UTC, `17c3ce6102aa90754295cf875adb3a2bdddbeab6`.** The [comparison](../../../data/audits/fuji-hoei-revision/whole-check/README.md) and [source readings](../../../data/audits/fuji-hoei-revision/whole-check/READINGS.md) find close [ordered matches](../../../data/audits/fuji-hoei-revision/whole-check/profiles.csv) to the [1984 drawings](../../../data/audits/fuji-hoei-revision/miyaji-columns/sections.csv). TKGH01's apparent F falls above II and ASAH02's apparent K–M group falls in IV. Even [permuting the first 32 totals](../../../data/audits/fuji-hoei-revision/whole-check/capacity.csv) cannot cover every phase minimum. Extending the roster defeats this argument. The two apparent totals remain unresolved. Defer until logs, original inversion inputs or the earlier bed key resolve coverage. This check leaves the other archives unreviewed.
* **Scoped Pinatubo check, 17 December 2026 UTC, `7ddbb3ab705a50b291c406e3ff848805cfdb33cc`.** The [section audit](../../../comparisons/phase-fields/pinatubo/README.md) and [separate readings](../../../comparisons/phase-fields/pinatubo/READINGS.md) trace [four photos](../../../comparisons/phase-fields/pinatubo/photo-links.csv) and [52 survey markers](../../../comparisons/phase-fields/pinatubo/seasons.csv). The [Marella layout](../../../comparisons/phase-fields/pinatubo/marella.svg) suggests P7-096. The photo gives [about 45.5–50 cm](../../../comparisons/phase-fields/pinatubo/subtotals.csv) including two early D beds and excluding reworked ash. A possible 5 cm D map label conflicts with those 6–8 cm. None of the four positive same-season K markers has a verified D. K-31 B probably reads 15 mm. The [San Felipe link](../../../comparisons/phase-fields/pinatubo/san-felipe.csv) reverses under local registration. Seek the dated WES-91-14-3 revisit, linked logs for P7-093 and P7-094, or the 1101 and KAK columns. Do not repeat the proximity search alone. This check leaves offshore records and other archives unreviewed.
* **Mazama.** [Young](../../../comparisons/phase-fields/sources/young.csv) has 100 sections with separate positive lower and upper pumice readings. Test the precursor interpretation and whether distal records include these beds.
* **Tambora, Aira and Kikai–Akahoya.** Follow [station records for F-1 through F-5](tambora.md), [later AT units](../../../comparisons/phase-fields/sources/aira.csv) and [Miyawaki and later Akahoya ash](../../../data/audits/kikai-akahoya/README.md). Current deposits, nested sublayers and redistributed ash can inflate a sum. For the Millennium Eruption, Ilopango TBJ and the Minoan eruption start with the [field leads](../../../comparisons/phase-fields/FIELD.md).

## Next test

Which Mazama sections distinguish an earlier eruption from another phase of the climactic fallout?

Check the [Mazama leads](../../../comparisons/phase-fields/sources/README.md#mazama) against measured contacts, possible time breaks, correlations and regional records. Trace the distal reports to their actual sampled horizons. Seek a fresh stratigraphic reading before showing an interpretation. A source that revisits the same sections cannot independently validate the sum.

For any selected eruption, define the event window and included airborne units first. Search across all phases and distances, including local archives, co-ignimbrite ash, mixed beds, exposure limits and the ends of cores. Follow [field intake](../../NEW_ERUPTION.md) and the [site worksheet](../../../templates/SITE_EVIDENCE.md). Prioritize a missing phase, spatial gap or ambiguous cumulative record that could change the estimate. Record negative searches and the evidence needed to reopen them.

## Decision

Keep a phase, a subset, a verified complete deposit and an undifferentiated bed distinct. Preserve attribution alternatives, ranges, minima, shared contacts and repeated measurements. A nearby exposure, a survey blank or an isopach cannot supply the missing thickness. Require credible local deposition and preservation before using a lower bound. Keep unit-specific estimates labelled as such. A new full-deposit reconstruction needs its own source decisions, uncertainty analysis and comparisons before any release change.

## Recovery

For Pinatubo run `python -m benchmarks.pinatubo_sections --verify` for eight tables, `python -m benchmarks.pinatubo_layout` for the diagram and `python -m pytest -q tests/test_pinatubo_sections.py`. The [design](../../../comparisons/phase-fields/pinatubo/PLAN.md) separates the frozen screen from follow-up tests. Keep the named layers and the earlier partial survey distinct from a final section.

For the scoped check run `python -m benchmarks.pacific_hoei_totals --verify`, `python -m benchmarks.pacific_hoei_contacts --verify` and `python -m pytest -q tests/test_pacific_hoei_totals.py`. The study links both designs and the optional original scan replay.

At the reviewed revision run `python -IS benchmarks/phase_sources.py` for five tables (31, 138, 24, 12 and 52 rows), `python -m benchmarks.pacific_hoei_magill --verify` for the Hōei plot recovery and `python -m pytest -q tests/test_phase_sources.py tests/test_pacific_hoei_magill.py`. The [inventory design](../../../comparisons/phase-fields/sources/PLAN.md) covers the completed check. A new field audit or spatial experiment needs its own scope. No station has been added by this inventory.
