# What can island observations establish about offshore fallout?

Reviewed 2026-12-14 UTC at `03e608fea3d4ba647587b1f10a360424b45668d1`.

## Evidence

[Tajogaite audit](../../../data/audits/tajogaite-2021/README.md) · [Matched La Palma areas](../../../data/audits/tajogaite-2021/SENSITIVITY.md) · [Las Manchas section](../../../data/audits/tajogaite-2021/las-manchas/README.md) · [Spatial exclusion test](../../../data/audits/tajogaite-2021/las-manchas/cluster/RESULTS.md) · [St Vincent units and alternatives](../../../data/audits/soufriere-st-vincent-2021/README.md) · [Whole sections](../../../data/audits/soufriere-st-vincent-2021/sequence/README.md) · [Specimens and density](../../../data/audits/soufriere-st-vincent-2021/specimens/README.md)

On La Palma, 262 total thicknesses and 20 minima constrain the island far better than the distal ocean. At Las Manchas a 500 m omission left six beds a geometric factor of 1.88 thicker than the median forecast for another preserved bed and 4.69 times the regional median. The 3 km exclusion forces inward extrapolation for all six. Do not count these nearby observations as independent, or convert a local residual into volume without measuring the initial deposit.

At St Vincent, U1 and U2 have 59 and 71 thicknesses. Both units have an unsampled 115° sector. The records overlap, and neither unit represents a complete sequence. The main study here covers evidence and input reconstruction. Several sources share samples. Barbados catches include loading-only observations. The whole-rock density estimated from laboratory chemistry cannot convert those loadings to loose deposit thickness.

## Next test

Compare the St Vincent U1 and U2 fits with the [14 U1 and 18 U2 alternatives](../../../data/audits/soufriere-st-vincent-2021/PROTOCOL.md) on matched footprints and at the 27 fixed positions in each manifest.

Recover completed fits using the [proposed field roster](../FIELDS.md). Check masks, inputs, engine and numerical checks before comparing any outputs. At 28 retain the printed 4 cm U1, the 0.4 cm interpretation and exclusion. The independent map check favours 4 mm against a 20 mm total, but unresolved layer labels can still change the arithmetic. Check both alternative placements of 73 and the printed one separately. Inspect the unobserved northwest sector and the part of each integral beyond its last site. If the products are unavailable, reconcile a regional sampling window against a dated plume and determine what quantity it constrains.

## Decision

Accept a unit correction from direct source reconciliation. Better agreement with a smooth map cannot decide a source conflict. Do not infer a negative observation from an absent symbol. If these cases are already resolved, search for independent deposits offshore at La Palma and compare predictions on the same footprint and date.

## Recovery

For La Palma use `python -m pytest -q tests/test_tajogaite_las_manchas*.py`. The [comparison](../../../data/audits/tajogaite-2021/las-manchas/RESULTS.md) and group study pin the model revisions separately. A next field check would seek paired immediate and later readings from independent campaigns at comparable vent radii. Preserve any evidence of disturbance or redistribution.

For St Vincent run `python -m benchmarks.st_vincent_airfall`, `python -m benchmarks.st_vincent_scenarios` and `python -m pytest -q tests/test_st_vincent_*.py`. These check the source inputs without running the field fits. On the reviewed base run `python -m pytest -q tests/test_tajogaite_airfall.py`.
