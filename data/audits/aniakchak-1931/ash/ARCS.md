# Which omitted station is indispensable to the wide gap?

**Every five-section omission producing an angular gap at least as wide as the five ash omissions removes AC-05.** For the reference omission, four of the five ash stations lie in its widest open arc. The fifth, 66, is in the northeast. Other omissions need not remove all four. The 51 to AC-04 gap removes AC-05 and four stations outside the ash group. The geometry by itself is silent on whether any ash belongs to T1.

This is an additional calculation after seeing the [enumeration](deletions.csv). It uses a different way to count and two alternative angular conventions. They share station identities and coordinates. The [evidence on the beds](FIELD.md) is independent of the trigonometry.

## Count from two retained endpoints

Sort the 37 distinct bearings clockwise, including the wrap across north. Choose retained endpoints. Everything strictly between them must be omitted for the two to become consecutive. If the interior contains $m$ stations we need $5-m$ more omissions among $35-m$ eligible stations. For $m>5$ that gap is impossible. For $m=5$ there is one choice. For $m=4$ there are 31. To match the source classes do the count within each class, then multiply. These choices leave the endpoints intact.

The reference deletes 66 and AC-02 through AC-05. With the [saved physical bearings](sites.csv) the gap is 142.5092°. Only the following arcs can match or exceed it, allowing a $10^{-9}$ degree rounding tolerance in the comparison. The widths displayed here are rounded after testing.

| Clockwise from | To | Width in degrees | Eligible omissions | Matching classes |
|---|---|---:|---:|---:|
| 51 | AC-04 | 142.9007 | 1 | 0 |
| 31 | AC-03 | 157.3996 | 1 | 0 |
| 52 | AC-03 | 153.7041 | 31 | 0 |
| 52 | AC-02 | 176.9810 | 1 | 0 |
| 53 | AC-02 | 161.5135 | 31 | 0 |
| 53 | AC-01 | 182.6360 | 1 | 0 |
| 30 | AC-01 | 142.5092 | 31 | 6 |
| 30 | 63 | 169.7072 | 1 | 0 |
| **Total** | | | **98** | **6** |

Adding these counts is legitimate here. AC-05 lies strictly inside **all eight** arcs. Two distinct consecutive gaps in a single retained survey have disjoint interiors. They cannot both contain the bearing of AC-05. This proof also rules out every omission disjoint from the ash group. The [independent counter](../../../../benchmarks/aniakchak_1931_arcs.py) refuses to add counts when pairwise interior intersection fails. Such surveys may need a more general method.

For the only class-matched arc, the interior is AC-02, AC-03, AC-04 and AC-05, three measurements and one interval. Any one of 46, 47, 52, 53, 62 or 66 supplies the remaining lower limit. These choices treat the qualifier as reported, regardless of the convention for fitting a minimum. A wide gap alone does not imply the same [directional support](README.md). Only four of the six also pass that second threshold.

What if AC-05 stays? Cut the circle there. The interior of a gap can contain at most five consecutive stations, none of them AC-05. Extending such a run to five omissions on the cut line can only widen or preserve its gap. This leaves 32 windows of five among the other 36 bearings. Removing 51, 31, 52, 53 and 30 maximizes the gap, from 11 to AC-05. It reaches only 131.8363° on the model chart, 131.8055° on the sphere and 131.8518° on the ellipsoid. A separate exhaustive check by the field reviewer gave the same maxima.

## Change the bearings

For a fresh calculation use the [reported positions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/aniakchak-1931-t1-nicholson-2003-reported.csv) and the fixed Main Crater location. Measure the initial direction to each station on a unit sphere, or use the geodesic on the WGS84 ellipsoid. Neither calculation requires the fitted coordinate transform. **Recompute the reference gap in each geometry** before comparing all choices.

| Angular convention | All 37, degrees | Without the five ash assignments, degrees |
|---|---:|---:|
| Saved model bearings | 53.0739 | 142.5092 |
| Sphere | 53.0169 | 142.5258 |
| WGS84 geodesic | 53.1025 | 142.5009 |

All three give identical endpoints, interior sets and counts. The bearings are computational outputs. The extra digits do not imply field precision. The check is conditional on the vent and georeferencing. It does not cover other vents or repositioning a section.

From the repository root the first command requires only standard Python. The second adds pyproj. Both verify the three files against fixed digests.

~~~sh
python -IS benchmarks/aniakchak_1931_arcs.py
python benchmarks/aniakchak_1931_arcs.py --wgs84
~~~

A useful field test would trace the basal contacts near AC-05 against a continuous sequence toward site 30. Even one new western bearing can change this geometry. The subset counts are descriptive and supply no probability of a correct correlation.
