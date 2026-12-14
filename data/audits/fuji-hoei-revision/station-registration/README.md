# Testing whether the local 1984 marks locate the later Hōei sites

A numerical agreement alone cannot distinguish repeated measurements from nearby exposures. But the spatial pattern of many possible repeats can test the map coordinates. A modest correction fits the 1984 map of Ho-Ia much better than the printed grid alone and places its lake outline closer to a separately observed shoreline. The largest residual still exceeds 770 m. Preserve the grid solution and ambiguous matches.

[Original picks and graticule](../miyaji-review/README.md) · [Registered positions](positions.csv) · [Candidate station pairs](stations.csv) · [Checksums and affine coefficients](provenance.json) · [Code](../../../../benchmarks/pacific_hoei_registration.py)

## Registration design

1. Use the [local Figure 4B marks](../miyaji-review/marks.csv) in WGS 84 after converting the Tokyo graticule. The Figure 4A marks use the separate A-to-B fit below. Figure 1 regional marks have a different scale and geography. Applying this correction to them would extrapolate beyond its design.
2. Pair B with the [KML](../../fuji-1707/layer-table.csv) by equality of the printed basal thickness, using the literal A label before any later refinements. For **both** endpoints require that the other is the sole equal-number candidate within 1.5 km on the original grid. This yields 31 pairs. The 1.5 km search distance is deliberately several times the apparent map offsets to screen neighbouring alternatives. It does not define duplicate sites. Repeat the geographic checks at 1, 1.25, 1.75 and 2 km.
3. In EPSG 32654 subtract the projected coordinates of 138.90° E, 35.36° N. Regress the two components of the displacement to each KML position on a constant, easting and northing. At each of eight least-squares iterations set a single radial weight for both components to `min(1, 175 m / residual)`, starting with unit weights. The threshold corresponds approximately to the width of a 7-pixel dot. Report the graticule, median translation, robust affine and a bilinear variant including an easting by northing interaction. Reserve direct measurements for their reported positions.
4. In the [positions](positions.csv), `longitude` and `latitude` withhold the mark itself whenever it is a control. The `all_` coordinates show the full correction. The `block_` alternative omits controls within 2.5 km. For Figure 4A first fit an affine transformation of A onto B using the [34 paired marks](../miyaji-review/alignments.csv), without a thickness criterion. Withhold the corresponding B control from the station fit when reporting a position for A. The two unpaired Figure 10 pumice density occurrences use the Figure 10 to B alignment from the [particle review](../miyaji-review/particle-density.csv).
5. Search again among all 96 KML localities. [Station comparisons](stations.csv) include the first three by registered distance, every one within 1.5 km in either frame and every control. All ranks include zero, qualitative and blank labels. The comparison against HS uses the measured Figure 6 axis in [Magill et al.](../magill-review/whole-sequence.csv) and one half of its plotting tick. These values are exact only to that graphical tolerance.

## Geographic tests

[Held-out errors](held-out.csv) and [summary](validation.csv) use projected distances. The block exclusion varies the number of neighbours allowed to assist registration.

| Registration | Median with one omitted | RMS with one omitted | Median with 2.5 km block omitted | RMS with 2.5 km block omitted |
|---|---:|---:|---:|---:|
| Graticule | 189 m | 311 m | 189 m | 311 m |
| Median translation | 156 m | 291 m | 166 m | 293 m |
| Affine | 87 m | 201 m | 93 m | 204 m |
| Bilinear | 90 m | 205 m | 97 m | 210 m |

The pair selection used the thicknesses and distances first. These held-out errors describe internal coherence conditional on that selection. They cannot validate independent deposition estimates. In the affine leave-one-out check, 28 of 31 pairs choose the intended station as closest among all KML positions. B032, B037 and B067 choose different neighbours. B032 misses its numerical counterpart by 775 m. B035 is 473 m from its intended counterpart despite choosing it as nearest.

The [separate terrain checks](terrain.csv) are independent of thickness and use no assigned KML match. The median nearest distance of the mapped Lake Yamanaka outline to the [GSI mask](../../../sources/fuji-holocene/history/yamanaka-source.json) decreases from 202 to 58 m. This metric is insensitive to displacement along the shoreline. Summit and crater mismatches decrease from 640 and 400 m to 512 and 381 m. Errors remain substantial near the western map edge. The individual [landmark checks](landmarks.csv) include all candidate radii. The affine shoreline median stays below 70 m throughout. Prefer that simple correction, with raw positions retained for sensitivity.

## The Makuiwa test

The [forest map](../makuiwa/README.md) independently places MK-5 relative to MK-2. The [80 registration trials](makuiwa.csv) compare B065 with MK-5 and the three neighbouring KML positions. B065 never participates in these fits. With a 1.5 km candidate distance and **all controls within 2.5 km withheld**, B065 falls 21 m from the proposed MK-5 position and 189 m from the next closest of the alternatives. B060 and B067 remain 126 m and 175 m from their expected MK-4 and MK-2 references. This test cannot resolve positions to 21 m.

| Weighting | Number of 20 trials favouring MK-5 | Largest B065 to MK-5 distance |
|---|---:|---:|
| 100 m Huber | 20 | 76 m |
| 175 m Huber | 20 | 118 m |
| 300 m Huber | 16 | 164 m |
| Ordinary least squares | 10 | 174 m |

The counts span the five pairing radii and four holdout radii of 0, 2.5, 5 and 7.5 km. The alternatives are highly correlated. Ordinary least squares is particularly sensitive to the mismatch at B032 and the large B035 residual. The evidence favours treating MK-5 and B065 together while preserving a trial with separate exposures. Small-scale heterogeneity remains an independent uncertainty.

## Distinct tests of a claimed repeat

Within 750 m, nine 1984 **whole-sequence** readings are compatible with the available HS values to one half tick or the original lower limit. Among these, A035 gives 385 cm and its associated B104 gives 10. KML 54 gives the same A and has an HS value of 384.83 cm. KML 91 is slightly closer to B104 in the registered frame but gives A = 5. Conversely, A037, A040 and A041 agree approximately with the HS readings at KML 84, 87 and 57. Their linked B062, B105 and B070 are 35, 2 and 1 cm, although all three later A labels are zero. The correspondence of total depths is a reason to examine the component definitions again. It cannot by itself resolve the discrepancy.

Run `python -m benchmarks.pacific_hoei_registration --verify` and `python -m pytest -q tests/test_pacific_hoei_registration.py` in the project environment.
