# Which observations cover every fallout phase of an eruption?

Reviewed 2026-12-17 UTC at `832cab01df6ae3354708e09fcddd714e44f2740a`.

> A fitted unit can omit entire phases, and an archive labelled whole sequence can contain subtotals. Seek original section logs that distinguish both. If the Hōei station keys remain unavailable, follow the Pinatubo repeat surveys or the earlier Tambora units.

## Evidence

The [source inventory](../../../comparisons/phase-fields/sources/README.md) checks reported roles across [31 fitted targets](../../../comparisons/phase-fields/sources/catalogue.csv). It reviews selected joins and identifies leads for other eruptions. Treat the remaining cases as open. A complete record of opening fallout can coexist with little information on the rest of the eruption. Conversely, beds from a precursor eruption may fall outside a climactic target. The [joint modelling question](exposure.md) can progress separately.

* **Fuji 1707 Hōei.** The [17-unit survey](../../../data/audits/fuji-hoei-revision/magill-review/README.md) pairs [phase measurements](../../../data/audits/fuji-hoei-revision/magill-review/phase-marks.csv) with [supposed totals](../../../data/audits/fuji-hoei-revision/magill-review/whole-sequence.csv). DND and SBS03 agree at plot precision. At TKGH01 a subset already exceeds the apparent total. At ASAH02 [grouped labels](../../../data/audits/fuji-1707/layer-table.csv) are unresolved. Check the [source plots and survey](../../../data/sources/fuji-1707/) and the [opening-unit study](japan.md) before assigning the early beds.
* **Mazama and Pinatubo.** [Young](../../../comparisons/phase-fields/sources/young.csv) has 100 sections with separate positive lower and upper pumice readings. Test the precursor interpretation and whether distal records include these beds. [Koyaguchi](../../../comparisons/phase-fields/sources/koyaguchi.csv) gives four positive same-season A, B and measured C matches. Check D, erosion and [overlapping survey records](../../../data/audits/Pinatubo-1991/other-phases/README.md).
* **Tambora, Aira and Kikai–Akahoya.** Follow [station records for F-1 through F-5](tambora.md), [later AT units](../../../comparisons/phase-fields/sources/aira.csv) and [Miyawaki and later Akahoya ash](../../../data/audits/kikai-akahoya/README.md). Current deposits, nested sublayers and redistributed ash can inflate a sum. For the Millennium Eruption, Ilopango TBJ and the Minoan eruption start with the [field leads](../../../comparisons/phase-fields/FIELD.md).

## Next test

Can the original Hōei station records identify the missing beds and explain the contradictory totals?

Trace each record to the field section, units and observer. Search Japanese archives and local reports by station, date and alias. Check other sites in each new source. Seek a fresh reading before showing the discrepancy where possible. Independently trace the contacts, conversion to loading and relation between grouped and individual measurements. Agreement between publications using the same survey cannot validate a total.

For any selected eruption, define the event window and included airborne units first. Search across all phases and distances, including local archives, co-ignimbrite ash, mixed beds, exposure limits and the ends of cores. Follow [field intake](../../NEW_ERUPTION.md) and the [site worksheet](../../../templates/SITE_EVIDENCE.md). Prioritize a missing phase, spatial gap or ambiguous cumulative record that could change the estimate. Record negative searches and the evidence needed to reopen them.

## Decision

Keep a phase, a subset, a verified complete deposit and an undifferentiated bed distinct. Preserve attribution alternatives, ranges, minima, shared contacts and repeated measurements. A nearby exposure, a survey blank or an isopach cannot supply the missing thickness. Require credible local deposition and preservation before using a lower bound. Keep unit-specific estimates labelled as such. A new full-deposit reconstruction needs its own source decisions, uncertainty analysis and comparisons before any release change.

## Recovery

At the reviewed revision run `python -IS benchmarks/phase_sources.py` for five tables (31, 138, 24, 12 and 52 rows), `python -m benchmarks.pacific_hoei_magill --verify` for the Hōei plot recovery and `python -m pytest -q tests/test_phase_sources.py tests/test_pacific_hoei_magill.py`. The [inventory design](../../../comparisons/phase-fields/sources/PLAN.md) covers the completed check. A new field audit or spatial experiment needs its own scope. No station has been added by this inventory.
