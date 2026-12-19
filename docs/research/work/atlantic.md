# What can island observations establish about offshore fallout?

Reviewed 2026-12-14 UTC at `5f2ca04a99011c8e36bb5a99dc7cdb0154033ffd`.

> A principal fit cannot verify the separate alternatives. Check the manifests and probes first. If the comparison is unavailable, trace the named bank or road behind Pelée site 229.

## Evidence

**18 December 2026 UTC, `a4d757c3c6a170185b8201471bfd33245d0acb2f`.** The [St Vincent study](../../../comparisons/phase-fields/st-vincent/README.md) tested the early U1 + U2 sum at [58 paired stations](../../../comparisons/phase-fields/st-vincent/sites.csv). With all training pairs resolved, changing U1 at 28 from 0.4 to 4 cm raised the joint model’s gain over spatial fractions at 1 km from 0.012 to 0.032. [The effect reaches other sites](../../../comparisons/phase-fields/st-vincent/CHECKS.md#the-disputed-reading-at-28). Retain the map-supported 0.4 cm and both alternatives. These forecasts address neither whole-April thickness nor the pending footprint comparison. No broader island review.

[Tajogaite audit](../../../data/audits/tajogaite-2021/README.md) · [Matched La Palma areas](../../../data/audits/tajogaite-2021/SENSITIVITY.md) · [Las Manchas section](../../../data/audits/tajogaite-2021/las-manchas/README.md) · [Spatial exclusion test](../../../data/audits/tajogaite-2021/las-manchas/cluster/RESULTS.md) · [St Vincent units and alternatives](../../../data/audits/soufriere-st-vincent-2021/README.md) · [Whole sections](../../../data/audits/soufriere-st-vincent-2021/sequence/README.md) · [Specimens and density](../../../data/audits/soufriere-st-vincent-2021/specimens/README.md)

On La Palma, 262 total thicknesses and 20 minima constrain the island far better than the distal ocean. At Las Manchas a 500 m omission left six beds a geometric factor of 1.88 thicker than the median forecast for another preserved bed and 4.69 times the regional median. The 3 km exclusion forces inward extrapolation for all six. Do not count these nearby observations as independent, or convert a local residual into volume without measuring the initial deposit.

At St Vincent, U1 and U2 have 59 and 71 thicknesses. Both units have an unsampled 115° sector. The records overlap, and neither unit represents a complete sequence. The [holdout comparison](../../../data/audits/soufriere-st-vincent-2021/geographic/README.md) exposed opposite southwest errors. On [twelve common targets](../../../data/audits/soufriere-st-vincent-2021/geographic/southwest/README.md), adding S1 48, 74 and 75 raised mean absolute log error from 0.792 to 1.663 for U1 and lowered it from 1.316 to 0.579 for U2. Narrower intervals can miss beds even with improved directional support. These are reused sites and exploratory fits. Several sources share samples. Barbados catches include loading-only observations. The whole-rock density estimated from laboratory chemistry cannot convert those loadings to loose deposit thickness.

On Martinique the [2–3 May 1902 map](../../../data/audits/pelee-1902-may-2/GEOGRAPHY.md) carries 23 historical estimates and three later sections. A [modern shore test](../../../data/audits/pelee-1902-may-2/SHORE.md) supports registration near Pelée, while the [outcrop editions](../../../data/audits/pelee-1902-may-2/OUTCROPS.md) cannot establish bed identity. Preserve the separate [P5 ranges](../../../data/audits/pelee-p5-a/RANGES.md). At least two [disjoint station sets](../../../data/audits/pelee-p5-a/AFFINE.md) require more than nearest-tenth rounding under either horizontal or straight-line distance. The horizontal contradiction remains using Unit A alone. The [terrain check](../../../data/audits/pelee-p5-a/TERRAIN.md) identifies two valleys at 229 and joint range and altitude discrepancies at 194 and 232. No site has been moved.

## Next test

Can alternative unit assignments at St Vincent change the reconstructed footprint?

Compare the St Vincent U1 and U2 fits with the [14 U1 and 18 U2 alternatives](../../../data/audits/soufriere-st-vincent-2021/PROTOCOL.md) on matched footprints and at the 27 fixed positions in each manifest.

Recover completed fits using the [proposed field roster](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/FIELDS.md). Check masks, inputs, engine and numerical checks before comparing any outputs. At 28 retain the printed 4 cm U1, the 0.4 cm interpretation and exclusion. The independent map check favours 4 mm against a 20 mm total, but unresolved layer labels can still change the arithmetic. Check both alternative placements of 73 and the printed one separately. Inspect the unobserved northwest sector and the part of each integral beyond its last site. If the products are unavailable, reconcile a regional sampling window against a dated plume and determine what quantity it constrains.

An independent source task is to trace P5 sites 229, 194 and 232 to named exposures, original coordinates and the distance convention. At 229 preserve both the mapped centre and the 9.4 km report. Check the Rivière Capot and Rivière Rouge candidates against dated maps and a named bank or road if available. Look for common georeferencing errors before assigning a local cause. Keep the two positions numbered 251 separate. The P5 table has no such row.

For the separate terrain check, read the [illumination correction](https://github.com/siyulai21/tephra-fallout-isopachs/blob/b2722ccfba5152d7bb5ecdcfa01defdc16af4bbe/data/audits/soufriere-st-vincent-2021/origin/ILLUMINATION-PLAN.md) before using the [archived map comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5be2cf2dd2a957c967b62c3a6e172d8de719f35e/data/audits/soufriere-st-vincent-2021/burial/PLAN.md). The archived northwest lighting label refers to southwest. Preserve the original operators and failed registrations. Keep any corrected transfer distinct from the geographical northwest sector used for the volume check.

## Decision

Accept a unit correction from direct source reconciliation. Better agreement with a smooth map cannot decide a source conflict. Do not infer a negative observation from an absent symbol. If these cases are already resolved, search for independent deposits offshore at La Palma and compare predictions on the same footprint and date.

## Recovery

The [early-unit experiment](../../../comparisons/phase-fields/st-vincent/README.md#reproduce) replays the two distance exclusions and the separate role of layers and sums. Keep it distinct from the proposed field fits below.

For La Palma use `python -m pytest -q tests/test_tajogaite_las_manchas*.py`. The [comparison](../../../data/audits/tajogaite-2021/las-manchas/RESULTS.md) and group study pin the model revisions separately. A next field check would seek paired immediate and later readings from independent campaigns at comparable vent radii. Preserve any evidence of disturbance or redistribution.

For St Vincent run `python -m benchmarks.st_vincent_airfall`, `python -m benchmarks.st_vincent_scenarios` and `python -m pytest -q tests/test_st_vincent_*.py`. These check the source inputs, archived holdouts and matched southwest calculations without running the field fits. For a last-digit discrepancy check the [independent weight replay](../../../benchmarks/st_vincent_weights.py) and the stated tolerances on derived geometry. Membership, targets, forecasts and scores still need their original checks. On the reviewed base run `python -m pytest -q tests/test_tajogaite_airfall.py`.

For Pelée run `python -IS benchmarks/pelee_affine.py` from any complete source export. For the original fixed-elevation cases use `python -m benchmarks.pelee_p5_box_check --verify`. The [S3 source record](../../../data/sources/pelee-1902-may-2/S3.md) separates checks on public tables from those needing the original plate.
