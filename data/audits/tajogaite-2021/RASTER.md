# What the published La Palma IDW surface represents

[Field audit](README.md) · [Input provenance and licences](../../sources/tajogaite-2021/README.md) · [Full pixel sums](../../sources/tajogaite-2021/idw-footprint.json) · [Interpolation tests](idw-check.json) · [Matched model comparison](SENSITIVITY.md)

The [Shatto et al. archive](https://doi.org/10.5281/zenodo.8338991) contains a point dataset and an interpolated surface. Summing all valid 2 m cells gives **28.107 million m³ on the projected grid** or about **28.075 million m³** after projection correction. This is an island interpolation including inferred elevation-difference samples and numerous zero depths. Its support, source mix, implicit choices for questionable entries and treatment of the unobserved sea differ substantially from the field-only wrapped model.

The [Weiser dissertation](https://doi.org/10.15495/epub_ubt_00007189), manuscript 3 §§2.2 and 3, reports 2.3 × 10⁷ m³ over the terrestrial surface. The [data paper](https://doi.org/10.1016/j.dib.2023.109949) describes agreement with another method. The deposited GeoTIFF full sum is 22% larger than 23 million m³. Geographic scale alone is insufficient to account for this difference. Neither the precise input edition and mask behind the thesis calculation nor the treatment of surface-volume edges is established here. The thesis names Geostatistical Analyst and 3D Analyst in ArcGIS Pro 3.0.0. The data paper and Zenodo record name Spatial Analyst in ArcMap 10.8.1. The archive cannot adjudicate the cause.

## Exact support and units

[Pixel integration code](../../../benchmarks/tajogaite_sources.py) · [Point-to-cell join](shatto-points.csv) · [Acquisition notes](../../sources/tajogaite-2021/README.md)

- The source raster `ash-idw-2m.tif` is WGS84 UTM zone 28N, EPSG:32628. There are 14,417 columns and 22,780 rows with no skew or rotation. The upper left corner is 205410.0360652306 E, 3195931.4958246103 N metres. Add 2(column + 0.5) east and subtract 2(row + 0.5) north for the centre. The station join takes the floor of the inverse transform, using the containing pixel. Do not round the coordinate before that step.
- Float32 band 1 stores **centimetres**. Exclude 151,685,032 cells equal to the NoData sentinel −3.4028234663852886 × 10³⁸, or 606.740128 projected km² of the rectangle. Retain 176,734,228 valid cells including 59,981,411 true raster zeros. The 116,752,817 strictly positive cells cover 467.011268 projected km². Their maximum 691.211 cm is slightly below the maximum point value 691.219 cm. The raster is already clipped. No extrapolation past its edge and no filling missing sea or new land with zeros is involved.
- Sum in float64. Multiply the sum of depth values by 4 m² / 100 for cubic metres. The geodetic-area check weights each column by the reciprocal PROJ areal scale evaluated halfway down each strip of at most 256 rows (512 m). This ratio ranges from 0.99865899 to 0.99905734 across the strips. It approximates horizontal area on the ellipsoid. It makes no slope or elevation correction.
- Intersect independently with polygon masks rasterised by GDAL at the original cell centres, without all-touched or fractional-edge weighting. MONIT63 comes from the projected original shapefile. A self-touching ring near 215927.4 E, 3170267.8 N is split by GEOS MakeValid with projected-area change below 0.01 m². The station ledger uses the six-decimal GeoJSON edition of the same product for all three survey epochs. These two encodings can differ slightly at the margin.

| Subset of valid raster | Projected km² | Projected million m³ | Estimated ground million m³ |
|---|---:|---:|---:|
| All | 706.936912 | 28.106840 | 28.074848 |
| Within IGN 2026 | 706.556288 | 28.102422 | 28.070435 |
| Outside IGN 2026 | 0.380624 | 0.004418 | 0.004413 |
| Outside GSHHG 2.3.7 | 29.121884 | 0.373367 | 0.372920 |
| On final Copernicus flow | 11.929248 | 7.091199 | 7.083007 |
| Off final flow | 695.007664 | 21.015641 | 20.991841 |
| Within 500 projected m of origin | 0.785360 | 2.531783 | 2.528904 |
| Outside union of flow and 500 m disk | 694.496900 | 19.616408 | 19.594197 |

Only explicit complements sum to the full raster. The 500 m disk intersects the flow mask. It serves as a scale check. The cone outline is irregular. The raster crosses the mapped lava and central zone despite all 481 input positions lying outside the final mapped flow. Airborne fallout could cover parts of new lava, be buried under it, or be absent when a new surface postdates a particular phase. Removing the whole flow cannot reconstruct a time-resolved deposition surface. None of these illustrative clips defines the original authors' volume method.

## Recovering the interpolation

[Code](../../../benchmarks/tajogaite_idw.py) · [Retained pixel samples](idw-check-cells.csv) · [Results, hypotheses and sensitivity](idw-check.json)

The published Table 1 gives power 2, 2 m cells, one circular sector of radius 12,161.79 m, 10–15 neighbours and no weight field. At each sampled pixel, use Euclidean distances in projected metres, take the nearest 15 **distinct** positions and normalise their inverse squared distances to unit sum. All 15 neighbours are within the stated radius at every test point. Test the prediction rounded once to float32 against the stored float32 value. An exact location coincidence at a raster centre would require special treatment. None occurs in the grids tested.

The combination that reproduces the tested surface is as follows.

1. Use all 481 raw records, including the 66 inferred elevation-difference records and S254 at 163 cm. Collapse the seven exact-coordinate pairs by arithmetic mean. Five pairs are identical. S183/S186 and S197/S211 yield 1 and 4.25 cm. This gives 474 distinct coordinates.
2. Treat S248, the literal `45?` with null `ash_idw`, as a **zero in the interpolator**. To infer this, fix the other contributions and solve for the missing value using the residual divided by its positive normalised weight. The 44 affected pilot pixels give a median of −0.0000045 cm. Accounting for half the adjacent float32 spacings on each side, their individual admissible intervals intersect from roughly −0.00000009 to +0.0000021 cm. This is a diagnostic of software behaviour or input preparation. It provides no evidence for a field zero at S248. The principal dataset omits S248 and retains S321 at its unqualified 45 cm, 3.975 m away.
3. The pilot used zero-based row and column 63 modulo 128 in the native raster. Before checking the solution on additional cells, fix a disjoint offset at row 17 and column 87 modulo 128. All 10,792 pilot and 10,785 confirmation pixels agree after float32 rounding. Of the latter, 7,121 are positive. An alternative treating S248 as 45 or omitting it changes all 42 affected confirmation pixels. Keeping either first or last in each pair changes 814, preserving duplicate weights changes 1,629, and using 12 neighbours or powers 1 or 3 changes every positive confirmation pixel. Different underlying implementations can agree to this precision.
4. Both regular samples are refined down to stride 16 source pixels with the same congruences. All 1,380,709 distinct valid centres in those two 32 m lattices match. The additional 64, 128 and 256 m lattices are nested subsets. This is a check of interpolation at disjoint positions on the **same published surface**. Independent predictive evidence requires different tests.

The containing-cell predictions also match 480 of 481 raw records. S296 differs by one float32 spacing, 2.84 × 10⁻¹⁴ cm, at about 3.89 × 10⁻⁷ cm. The unrounded prediction is 0.50477 spacings below the published value, just across the midpoint. Increasing the computed centre northing by one float64 spacing, 4.66 × 10⁻¹⁰ m, gives 0.47686 spacings below, which rounds to the source value. This demonstrates consistency with floating-point evaluation order. It does not establish the publisher's coordinate arithmetic. The saved reconstruction retains the original coordinates.

## Contributions and alternatives

For the 32 m regular samples, sum the projected values with 1,024 m² represented per centre on the source mask. Each lattice includes only sampled valid cells and represents the full corresponding square even near the edge. There is no fractional coastline adjustment or normalisation to the known full area. Sampled areas 706.904 and 706.942 km² and original sampled sums 28.104 and 28.105 million m³ can be checked against the exact 706.937 km² and 28.107 million m³ above.

| Projected million m³ | Offset 63,63 | Offset 17,87 |
|---|---:|---:|
| Source pixels | 28.10371 | 28.10477 |
| Weighted contribution of inferred DSM points | 11.32217 | 11.32386 |
| IDW with DSM omitted and neighbours reselected | 19.55088 | 19.54998 |
| Change if S248 were 45 cm | +0.06175 | +0.06169 |
| Weighted contribution of S254 | 0.07209 | 0.07178 |

At each centre the contribution is the sum of original normalised weight times depth for the named inputs. About 40% of the interpolated integral is carried by the 66 elevation-difference records. Their **omission** has a different effect, since the remaining observations receive new weights and other neighbours enter. The no-DSM calculation retains the raster's duplicate policy, implicit S248 zero, S254 and other zeros. It is a counterfactual check of that algorithm. It cannot validate a fallout total or isolate the physical volume delivered by any process. The two offsets indicate numerical stability at these scales and provide no statistical error model.

## In-place agreement and withheld locations

[Per-location predictions](idw-location-holdouts.csv) · [Errors by group](idw-check.json) · [Raw cross-checks](diagnostics.json)

The [Zenodo description](https://zenodo.org/records/8338991) says 0.34 **m** RMSE from resampling the input points. The [data paper](https://doi.org/10.1016/j.dib.2023.109949) gives 0.34 without units in §3. The thesis gives 0.455 **cm** in manuscript 3 §2.2. The archived `ash_idw` value is numerically identical to `ash_field` for every one of 480 numeric pairs. The remaining value is null at S248. Sampling the actual containing pixels gives 0.331092 **cm** RMSE over 480, with 72.46% of the sum of squared errors at the two conflicting pairs. The numerical similarity to 0.34 does not reconcile the stated units, the interpolation version or sampling procedure.

To measure distance sensitivity, omit all records at a coordinate, then optionally remove all distinct positions within a given inclusive radius. Predict at the original location using the nearest 15 remaining distinct sites and the same inverse squared weights. All 15 are available within the stated search radius in every holdout. The recorded target here is the reconstructed interpolator input. The all-site group includes the four disputed locations, two conflicting means, S248 and S254. They remain in other training sets unless removed by the local buffer. The 253 positive and 151 zero subsets exclude these four. Errors are predicted minus target. Distances in this diagnostic are planar UTM metres.

| Exclusion radius | All 474 RMSE cm | 253 accepted positives RMSE cm | Their median absolute error cm | 151 zeros RMSE cm | 66 DSM RMSE cm |
|---|---:|---:|---:|---:|---:|
| Same position | 30.548 | 21.439 | 2.369 | 0.535 | 69.893 |
| 5 m | 30.494 | 21.254 | 2.369 | 0.535 | 69.893 |
| 100 m | 39.138 | 25.229 | 2.642 | 0.363 | 92.194 |
| 500 m | 75.721 | 48.899 | 3.315 | 0.427 | 178.703 |

The 5 m check matters at S321. Its prediction rises from 0.108 cm to 49.493 cm when the questionable S248 is also withheld. Larger buffers increasingly expose the unsupported high near-cone values. These tests reuse the source algorithm and include spatially dependent sites, with no retuning in a split. They illustrate how misleading in-place agreement can be for extrapolation. Comparisons with the wrapped fit require matching targets and held-out sets.

## Independent arithmetic check

A second implementation used explicit squared distances to all 474 positions, independently regrouped the coordinates, selected neighbours by sorting and applied the normalised inverse squared weights. It reproduced all 21,577 retained pilot and confirmation pixels. Setting S248 to 45 cm altered 86 of them, matching the 44 and 42 affected centres above. All 1,896 buffered predictions agreed within 5 × 10⁻⁷ cm, the six-place CSV rounding tolerance. The RMSEs agreed at all four distances for the complete group and the 253 accepted positives. A [regression test](../../../tests/test_tajogaite_airfall.py) replays this calculation directly from the signed SHP and DBF. The [Corazoncillo probes](CORAZONCILLO.md) illustrate how a large contribution from inferred elevation differences can affect a local comparison even where surface values are reproduced exactly.

## Reproduction

The [source workflow](../../sources/tajogaite-2021/README.md) verifies the original archive and all full-resolution sums. The ordinary environment replays the two disjoint coarse samples plus every station and holdout, checking the retained refinement summary for internal consistency. The second command independently recomputes the finer lattices with GDAL and the original GeoTIFF.

~~~sh
python -m benchmarks.tajogaite_idw --verify
python -m benchmarks.tajogaite_idw --cache results/tajogaite-sources --verify
~~~
