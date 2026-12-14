# Can the Salak Orange Tuff maps be linked to independent field sections?

Reviewed 2026-12-14 UTC at `5f2ca04a99011c8e36bb5a99dc7cdb0154033ffd`.

> Access to the original release was blocked. Reopen the search after a new listing, mirror, field citation or access change. If geological evidence is inaccessible, check the printed volume units.

## Evidence

[Inventory](../../../data/audits/salak-orange-tuff/README.md) · [Plate and sources](../../../data/sources/salak-orange-tuff/README.md) · [All visual checks](../../../data/audits/salak-orange-tuff/visual/index.md) · [Geographic registration](../../../data/audits/salak-orange-tuff/registration/README.md) · [Candidate ledger](../../../data/audits/salak-orange-tuff/marks/localities.csv) · [Chronology](../../../data/audits/salak-orange-tuff/dates/README.md) · [Geothermal sections](../../../data/audits/salak-orange-tuff/awibengkok/README.md)

The chart yielded 69 point readings, 29 minima and four upper limits on deposit thickness. Cross-panel position checks favour the terrain registration. A close match to a lithic sample cannot establish a unique exposure or thickness. The younger age limit relies on a debris avalanche and the age of the wood it buried. The evidence does not select an eruption date. The 13 m engineering maximum does not establish an intact fall thickness. In the central terrain registration the midpoint of the source segment proposed in 2000 is 281 m from the 2019 Cibeureum symbol and over 7 km from the southwestern crater. Source proximity alone does not identify a vent. No field model has been adopted.

## Next test

Test whether independent records distinguish Cibeureum from the southwestern crater after shared map shifts.

Keep the two source hypotheses separate. Check the control geometry and topographic setting before comparing distances or plume directions. A close symbol alone cannot select a vent. For a volume question check the [registered Weibull bounds](https://github.com/siyulai21/tephra-fallout-isopachs/blob/727699cc02d8782e4377f7a12f6745a4cfb6d94d/data/audits/salak-orange-tuff/weibull-bounds/PROTOCOL.md) before repeating a fit.

The [discovery record](discovery.md) gives the stop on the [original table release](https://doi.org/10.5066/F7SJ1JJF). On new evidence or changed access, record the version and author IDs for parent item `59cadabee4b017cf3140959e` and its children, including thickness, lithic and area tables. Check the author IDs, units, limits and comments on disturbance before proximity. In particular test whether A045/A046 (`>230`, 300) and A061/A062 (500 twice) denote separate exposures. The paper reports 170 sites. Document table-only, plot-only and unmatched cases. Retain all IDs in a crosswalk. Check whether the reported contour areas and the thickness observations come from the same survey before using either as evidence.

## Decision

Revise a reading only on an attributable table or direct field record. A separate marker, geochemical analysis or useful engineering log need not identify primary fallout. If the source ranking changes with the joint map shift, retain both source regions. If the geological test is blocked, check the printed Weibull scale units against Figure 7. Save the competing location and vent scenarios before comparing fitted outcomes.

## Recovery

Run `python -m pytest -q tests/test_pacific_salak_*.py`. Start with the [replay commands](../../../data/audits/salak-orange-tuff/README.md#reproduce). They check the public plate, controls, positions and archived chronology. Full reruns use the original paper, five geothermal publications, the signed terrain tile and four signed radiocarbon curves. If only the plate survives, the ink and its limits can be reviewed without treating a registration or age as settled.
