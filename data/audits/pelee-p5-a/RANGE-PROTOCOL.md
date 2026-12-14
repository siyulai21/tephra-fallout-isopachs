# Pelée P5 • can the twelve printed ranges share an origin?

**Exploratory protocol fixed before the global test.** No fitting inputs or station corrections follow automatically. The eastern station discrepancy was visible during source review. An exploratory unconstrained least-squares calculation on twelve rough Fig. 2 fill centroids gave about E697253 N1638123, with calculated minus printed distance near −360 m at 229 and near +100 m at 234 and 237. Other candidate vent symbols gave different residuals. Site 251 appears in different positions across maps and is absent from the table. This design tests consistency, with no claim of a blind validation.

## Fixed evidence

Use all rows of [Table S1](../../sources/pelee-p5-a/table-s1.csv) from Carazzo et al. (2025), [DOI 10.1016/j.jvolgeores.2025.108295](https://doi.org/10.1016/j.jvolgeores.2025.108295). Include the distance for Unit B site 232. This test uses no deposit thicknesses. The [native pixel readings](../../sources/pelee-p5-a/range-anchors.csv) identify white circles on main Fig. 2 (F2) and supplementary Fig. S1 (S1). Their geographic interpretations are conditional on registration and symbol assignment. Keep the S1 upper arc at 194 and the partially occluded F2 circle at 218. Retain positions as mapped.

| Object | SHA-256 |
| --- | --- |
| Publisher Fig. 2 large JPEG, 2368 × 2186 | `0eabfa015ef572c610638c7cf522094e065955b402b9adc0bdfcfa6f1c4b079b` |
| Publisher SI PDF, pp. 2–3 | `3bc744f5f5bdec7c3950ba0a089c2d82d7f7d3e5e743531a8c028522a3fdf12e` |
| Table CSV | `22f57b36a7c40d8c9c0e7fe885708806bbf4f69c441c0dcfe2893de3d1fad03e` |
| Anchor CSV | `65a3f2f3154321e5210630032502e89f4fed58b0ec9054b17eca2dac7caa0f87` |

The primary positions are the integer pixel readings. Transform each map independently on the two easting and two northing graticules, with the [same convention](../../sources/pelee-1902-may-2/OUTCROPS.md) as the S4 review. Search centres (683, 1661, 798, 1776), orthogonal cut starts (48, 48, 110, 110) for F2. Use the stored S1 controls. Compare the readings with visible bright-fill centroids, retaining the lower competing circle near S1 194 and the truncated fill at F2 218 as adverse alternatives. Repeat the horizontal tests with these centroid positions.

## Test

1. For each plate, compute distance residuals at both summit triangles' fill centroids and bounding-box midpoints, plus the modern IGN volcano point. Keep the drawings' extents and physical vent uncertainty separate from station uncertainties. Compare the grid distances against ellipsoidal distances at named references. Check high- and low-water positions for all sites. For 229, also examine points at the printed range along the bearing from each of these references. Those points are diagnostics only.
2. Search the entire UTM plane for a shared origin. At half-width w, require all horizontal ranges to be within w metres of their printed values. A ±50 m check represents independent rounding to the nearest 0.1 km alone. Use additional total widths of ±75, 100, 150, 200, 250 and 300 m, allowing for other discrepancies, including station positions. For each width classify existence. Find the least feasible half-width by bisection to ≤0.01 m using the actual circle boundaries, including tangencies. Report a feasible witness and its residuals. Avoid assigning geographic significance to the last digits.
3. For each tested width and 1 m above the minimum, count distinct feasible regions and check their extent. Use a vertical sweep split by boundary crossings and extrema, tracing interval connections at contacts. Repeat with axes interchanged. Report unresolved cases if tolerances or degeneracies change the result. A single local optimum cannot certify uniqueness.
4. Run the same tests with all twelve sites and with each single site omitted in turn. Report all omissions, including Unit B. As a separate geometric sensitivity for both primary maps, repeat with straight slant distances from a nominal 1,400 m origin to the printed elevations. This illustrative level is no determination of paleo-vent elevation. Neither convention models walking distance or paths over relief.
5. Report whether one or several stations drive conflict and whether rounding, summit depiction, register edition or symbol choice can account for it under each convention. Distinct plate readings may reuse the same field coordinates. Do not pool them, infer field error from map precision, alter station coordinates to force a match or infer an optimal paleo-vent from the minimax centre.
