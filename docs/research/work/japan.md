# Which Fuji localities preserve the opening Ho-Ia layer in 1707?

Reviewed 2026-12-14 UTC at `213cefa5f1558daf8d22789a8350749520d1c097`.

> The western evidence includes a layer and a clast with the same numerical size. Verify the gully and basal contact. If identification fails, vary the placement and test how much it could influence the opening deposit.

## Evidence

**Publication check, 18 December 2026 UTC, `5e86bbd168290157a71577ca4e365d4b4b815959`.** The [case page](../../../eruptions/fuji-1707/README.md) now distinguishes the [3.5 cm Speedway measurement](../../../data/audits/fuji-hoei-revision/nihon-review/README.md) from the 4 cm label used at HO-A-028. The [existing sensitivity refit](../../../data/audits/fuji-1707/wrapped-sensitivity.csv) changes the median integral by about +0.00032 km³. The assumed vent and station selection have much larger effects. This check covers the Speedway reading and presentation of these contrasts. It leaves the wider station review open.

[Accepted 1707 audit](../../../data/audits/fuji-1707/README.md) · [Hōei source review](../../../data/audits/fuji-hoei-revision/EVIDENCE.md) · [Makuiwa sections](../../../data/audits/fuji-hoei-revision/makuiwa/README.md) · [2022 reinterpretation](../../../data/audits/fuji-hoei-revision/baba-2022/README.md) · [Opening location](../../../data/audits/fuji-hoei-revision/opening-relief/README.md) · [Grouped measurements](../../../data/audits/fuji-hoei-revision/grouped-labels/README.md) · [Other Fuji surveys](../../../data/sources/fuji-holocene/README.md) · [Their field reconstruction roster](../FIELDS.md)

The incumbent 69 readings target the opening fallout. MK-2, MK-4 and MK-5 probably preserve Ho-Ib where the opening bed was assumed. Pumice colour and individual clast chemistry overlap. The [Midono section](../../../data/audits/fuji-hoei-revision/midono-1986/README.md) and [33 historical records](../../../data/audits/fuji-hoei-revision/tsuya-1955/README.md) give no isolated thickness of Ho-Ia. Two terrain matches place the opening symbol 4.7 m apart. Geological uncertainty is larger. The nearest crater centre is roughly 224 m away. These checks leave the signed survey unchanged.

The [98-site candidate](../../../data/audits/fuji-hoei-revision/opening-candidate/README.md) adds 23 earlier map marks and eight measured sections. It omits two later-layer readings, revises one depth and moves one location. Use the [panel guide](../../../data/audits/fuji-hoei-revision/miyaji-visual/README.md) to check readings. [The column study](../../../data/audits/fuji-hoei-revision/miyaji-columns/README.md) supplies no additional stations. The earlier ledger’s B067 → MK-2 link is disputed by the [assignment study](../../../data/audits/fuji-hoei-revision/makuiwa-assignment/README.md). A 50 cm match does not identify a particular pit. Retain the named MK-1 and MK-3 observations provisionally.

[Paired forecasts](../../../data/audits/fuji-hoei-revision/opening-study/README.md) cover 63 unchanged target sites. Relative to the release, the 93-site core reduces mean loss by 0.481. Moving only the vent for the original 69 reduces it by 0.492. With that origin fixed the ranking [changes under regional omissions](../../../data/audits/fuji-hoei-revision/opening-study/REGIONS.md). In the [93-site profile](../../../data/audits/fuji-hoei-revision/opening-profiles/README.md), 0.197 of 0.339 km³ lies inside the nearest station at 2.42 km. The inferred 385 m centre is unsupported. This is the integral of a pointwise median under a development model.

## Next test

Can independent western sections constrain the amount of basal fall inside the unsurveyed core?

Begin with [Tsuya 3, Baba 1 and 2](../../../data/audits/fuji-hoei-revision/opening-profiles/README.md#preserved-beds-and-physical-limits) and [the original figure locators](../../../data/sources/fuji-hoei-revision/opening-profiles/README.md). Tsuya’s 10 cm layer and separate 10 cm clast are different observations. Verify the photographed gully and whether the acidic layer includes more than A. Seek an independently positioned section recording pre-eruption ground and the first contact. Distinguish erosion and excavation from primary thinning. For the separate sensitivity question compare the [original surveys](https://github.com/siyulai21/tephra-fallout-isopachs/blob/21a4e2de68fad9c449ab5779307bd7f97b9d69e4/comparisons/wrapped-angular-covariance/proximal-surveys/PROTOCOL.md), [dilution design](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0a4d2df5595a8930e96ebffac410d9f25176afbe/comparisons/wrapped-angular-covariance/proximal-dilution/PROTOCOL.md) and [alignment correction](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0c775ac9955757451c7bd375fc757dd16655a19a/comparisons/wrapped-angular-covariance/proximal-dilution/ALIGNMENT.md). Use the archived Fuji edition as a diagnostic. Require zero added adjustment at each training station and keep the original continuation.

## Decision

Prefer the tabulated 3.5 cm for SPEED. The published 69-site fit still uses 4 cm. Carry the correction into a versioned input and regenerated release, checking both tables, observation plates, fit, holdouts, maps, volume estimates, catalogue and atlas against the current edition. Reuse the sensitivity result as a cross-check. The measurement can be corrected independently of the vent and Makuiwa decisions. Keep the larger candidate surveys in development while their volume estimates remain so sensitive to the source geometry.

A probable later layer does not supply a zero for the opening layer. Where the exposure cannot be identified, bound its influence separately from the evidence for retaining it. Record the prior assignment, new reasoning and downstream consequences before releasing a revision. If the full section cannot be recovered, test a duplicate in the regional station ledger or recheck another Fuji plate. The S-18, S-22 and Ōsawa surveys describe different deposits.

## Recovery

For the separate S-22 investigation, run `python -IS benchmarks/field_candidates.py --case fuji-s22`. The 134-site edition is distinct from the 110- and 128-site fits. An identically named output directory is insufficient. Ōsawa and S-18 have 122 and 86 sites respectively.

With only three files, [replay the paired comparisons](../../../data/audits/fuji-hoei-revision/opening-study/REGIONS.md#reproduce-with-three-files) using standard Python. Run `python -m pytest -q tests/test_pacific_hoei*.py tests/test_pacific_opening_relief.py` and the [offline replay](../../../data/audits/fuji-hoei-revision/EVIDENCE.md#offline-replay). Re-estimating placement from native imagery needs authorized sources. Check for a more recent signed case or explicit disposition before starting a new fit.
