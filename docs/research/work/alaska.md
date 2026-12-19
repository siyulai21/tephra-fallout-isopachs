# Which forecast tests can sparse Alaskan surveys support?

Reviewed 2026-12-18 UTC at `f8a75ce66628b250f79f56bb618107c5d55526d0`.

> The June distal test repeats a geographic block with no measured point target. Use the separate location masks. If those are unavailable, seek a continuous basal section near Aniakchak AC-05.

## Evidence

**Novarupta sectors, 19 December 2026 UTC, `4be5ee7857d1a4a251d6258560f440bcfc3b936e`.** [Isolated layer tests](../../../comparisons/phase-fields/novarupta/README.md) expose the geographic imbalance of the chemical sample set. Seven of ten H locations lie in one quadrant. The [K-series and 99-P-2 check](../../../data/audits/novarupta-1912/LAYERS.md) corrected one ledger link. The regenerated 20 map images and site index matched. The [atlas receipt](../../../eruptions/novarupta-1912/observations/manifest.json) records the new ledger. Seek sections with both a full thickness and markers across the southeastern gap.

**Katmai 1912, 18 December 2026 UTC, `428a2a12036cc5f214032843652b98a5210c56dc`.** [Printed station check](../../../data/audits/novarupta-1912/README.md#the-printed-stations). Hidden Harbor has a 26 cm entry beside a sample from the top of FGH. Omitting it predicts 70.6 cm. Seek its complete profile before interpreting the error. [Offshore coverage](../../../comparisons/novarupta-1912/README.md) within 643 km now has priority for distinguishing competing volume estimates. No recovered log yet changes a principal input.

**Novarupta, 18 December 2026 UTC, `a67cb299ca27cfd6d77d9fb4fd6d100d259a7ccf`.** [New 1912 case](../../../eruptions/novarupta-1912/README.md). The [marine joins](../../../data/audits/novarupta-1912/README.md#shelikof-strait) match duplicate cruise records without duplicating stations. Including 7 cm at BB20 as a measurement moves the 1 cm contour toward that core from 638 to 790 km. A no-loss upper limit gives 620 km. Keep the bed out until local deposition, recovery and concentration can be distinguished. Seek the original Nayudu logs and reconcile Menard C-7 and Yaquina casts 37 and 39.

[Field reconstruction roster](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/FIELDS.md) · [Crater Peak June, August and September](../../../data/audits/spurr-1992/README.md) · [Fixed masks and forecast rules](../../../data/audits/spurr-1992/FORECAST-PLAN.md) · [Redoubt event audit](../../../data/audits/redoubt-2009/README.md) · [Aniakchak T1 evidence](../../../data/audits/aniakchak-1931/README.md) · [Prefit protocol](../../../data/audits/aniakchak-1931/PROTOCOL.md) · [T2 review](../../../data/audits/aniakchak-1931/T2.md)

Crater Peak has 12, 24 and 32 observations. Each gap exceeds 300°. The [actual training counts in nested masks](../../../data/audits/spurr-1992/SPLIT-DESIGN.md) fail the usual validation guard. Redoubt includes repeated mass aliquots and mixtures of events. Aniakchak has 37 T1 observations comprising 24 single readings, seven ranges and six minima. The [registered geometry comparison](../../../data/audits/aniakchak-1931/plan.csv) identifies a change of mode when using the generic vent.

The [Aniakchak ash comparison](../../../data/audits/aniakchak-1931/ash/README.md) widens the largest gap from 53.07° to 142.51° when five disputed assignments are omitted. [Counting from retained endpoints](../../../data/audits/aniakchak-1931/ash/ARCS.md) shows why all 98 extreme five-site omissions require AC-05. The reference gap contains four western ash sites. Other extreme gaps need not remove the same four. With AC-05 retained, even the widest gap from dropping five other sites is below 132° on all three bearing calculations. The fifth disputed bed, 66, is incomplete and in another sector. [Check the underlying contacts and samples](../../../data/audits/aniakchak-1931/ash/FIELD.md) before interpreting volume changes. In particular check the [recorded units at each contact](../../../data/audits/aniakchak-1931/ash/evidence/contacts.csv), the [sample links and controls](../../../data/audits/aniakchak-1931/ash/evidence/) and the [replay](../../../benchmarks/aniakchak_1931_ash_sources.py).

In [71 sieve records](../../../data/audits/aniakchak-1931/sieve/README.md) the printed fraction finer than 1 mm follows the recovered weights. The printed cumulative curves and medians instead match an adjustment giving the pan the square of its mass fraction. That numerical identity does not establish an error or a sampling rationale. The [fragmentation and dispersal check](../../../data/audits/aniakchak-1931/walker/README.md) does not identify the calculation behind the published 34% and 181 km². Preserve them as reported.

## Next test

Check June Crater Peak’s 12 single-location forecasts against their own frozen masks.

For a field investigation, look for the basal ash near AC-05 in a continuous section toward site 30. A primary log crossing the later T2 contacts or an original sieve and dispersal worksheet would justify revisiting the assignment or summary. Another interpolation through the same profiles carries little independent information.

Verify locations 2 and 3, snow at 9 and 10, eligible training counts and mask identities. Compare each forecast type to its actual field constraint. Report buffer, angle and distance support. At Aniakchak seek field books for 51–53 or a continuous basal bed beyond the measured radius. For the [probable T1 occurrences](../../../data/audits/aniakchak-1931/reconstruction/READINGS.md) check the trench boundaries and conflicting dates before inferring any thickness.

Before extending the [Cobweb comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/ef24790a4a65edefb31095c0211c14efebd4f50b/data/audits/half-cone-400-bp/cobweb/PROTOCOL.md), read the [prior exposure record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0e1e936b8062ee6a8a233631bda5d3370c58073f/data/audits/half-cone-400-bp/cobweb/PRIOR.md). Identify shared specimens and distinguish a new source from a retrospective reassessment.

## Decision

Publish [Aniakchak T1](../../../eruptions/aniakchak-1931-t1/README.md) provisionally. All nine [fixed tests](../../../data/audits/aniakchak-1931/validation-masks.csv) matched the release, including excluded records. With the distal ten withheld, the model misses a 2.8 cm bed and assigns under 0.4% probability to reaching either eastern 1 cm minimum. The [field tests](../../../data/audits/aniakchak-1931/reconstruction/README.md) show a 34% volume increase for the generic vent even at common continuation. Removing the five ash assignments has a larger effect and opens a 143° gap. Retain the event-specific origin, reported qualifiers and correlation warning. The central extrapolation conflicts with the crater-wall record. Leave later fallout outside the estimate.

Keep the separate validation targets distinct. Success within a narrow swath cannot establish an off-axis volume. If time is limited, pursue a primary section record for Redoubt 068, 130 or 131.

## Recovery

For the historical roster, set `work` to a temporary directory and run `git show f9da69d0:docs/research/field-candidates.json > "$work/roster.json"`.

Check `python -IS benchmarks/field_candidates.py --roster "$work/roster.json" --case spurr-1992-june`. The outer validation identity is fixed even if the input file is copied elsewhere. Check the [June, August and September editions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/field-candidates.json) separately before extending a comparison.

Run `python -m pytest -q tests/test_spurr*.py`. For Aniakchak run `python -IS benchmarks/field_candidates.py --roster "$work/roster.json" --case aniakchak-1931-t1`. Run `sha256sum -c data/audits/aniakchak-1931/prefit.sha256` to verify the 57 prefit files. In a full checkout run `python -IS benchmarks/aniakchak_1931_ash_sources.py` separately for the contact, unit and specimen checks. A geometric replay can still pass after a change to the recorded unit. Read the original mapped T1 thicknesses and alternative assignments before interpreting sensitivity. Keep T2 and undivided historical ash separate. Run `python -IS benchmarks/aniakchak_1931_arcs.py` for the gap calculation. The [sieve replay](../../../data/audits/aniakchak-1931/sieve/REPLAY.md) and [dispersal controls](../../../data/audits/aniakchak-1931/walker/METHODS.md) separate repository-only checks from reading external originals.
