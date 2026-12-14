# What can island observations establish about offshore fallout?

Reviewed 2026-12-14 UTC at `231866ebfdb4e123724c77b33df366eb01732dbe`.

## Evidence

[Tajogaite audit](../../../data/audits/tajogaite-2021/README.md) · [Matched La Palma areas](../../../data/audits/tajogaite-2021/SENSITIVITY.md) · [Las Manchas section](../../../data/audits/tajogaite-2021/las-manchas/README.md) · [Spatial exclusion test](../../../data/audits/tajogaite-2021/las-manchas/cluster/RESULTS.md) · [St Vincent prefit evidence and replay](https://github.com/siyulai21/tephra-fallout-isopachs/blob/ab29923e17c3ef5d21330605ce0870de5b1c858c/data/sources/soufriere-st-vincent-2021/README.md)

On La Palma, 262 total thicknesses and 20 minima constrain the island far better than the distal ocean. At Las Manchas a 500 m omission left six beds a geometric factor of 1.88 thicker than the median forecast for another preserved bed and 4.69 times the regional median. The 3 km exclusion forces inward extrapolation for all six. Do not count these nearby observations as independent, or convert a local residual into volume without measuring the initial deposit.

The separate St Vincent revision contains the prefit record. It has no posterior or sensitivity receipts. There the field team separated U1 and U2, with 59 and 71 fitted sites in the study inputs. Several sources share samples. Barbados catches include loading-only observations. Overlapping citations are weak corroboration.

## Next test

Independently repeat the St Vincent station 28 U1 reading against Table S1 and Cole et al. Figs. 10a, 10e and 2.

For a blind second read, give the reviewer only those source locators. Contrast the 4 cm printed value, the proposed 0.4 cm reading and exclusion. Recheck station 73 positions separately. Follow collection windows for Barbados with a separate field reader before considering any mass-to-volume comparison. Check which of the 14 U1 and 18 U2 alternatives have complete receipts.

## Decision

Accept a unit correction from direct source reconciliation. Better agreement with a smooth map cannot decide a source conflict. Do not infer a negative observation from an absent symbol. If these cases are already resolved, search for independent deposits offshore at La Palma and compare predictions on the same footprint and date.

## Recovery

For La Palma use `python -m pytest -q tests/test_tajogaite_las_manchas*.py`. The [comparison](../../../data/audits/tajogaite-2021/las-manchas/RESULTS.md) and group study pin the model revisions separately. A next field check would seek paired immediate and later readings from independent campaigns at comparable vent radii. Preserve any evidence of disturbance or redistribution.

At the St Vincent evidence revision run `python -m benchmarks.st_vincent_airfall`, `python -m benchmarks.st_vincent_scenarios` and `python -m pytest -q tests/test_st_vincent_airfall.py`. These check the source inputs without running the field fits. On the reviewed base run `python -m pytest -q tests/test_tajogaite_airfall.py`.
