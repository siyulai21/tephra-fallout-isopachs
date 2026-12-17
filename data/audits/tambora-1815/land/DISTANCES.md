# Can a change of origin explain the distances?

**No for the five land groups under the tested conventions.** This is a check on reported geometry, conditional on the interpretation of [Kandlbauer, Carey and Sparks (2013), Table 1](https://link.springer.com/article/10.1007/s00445-013-0708-3/tables/1). A map measurement, different reference points, transcription or larger uncertainties could account for the discrepancies. We have no log establishing how the distances were obtained.

[Design](PLAN.md) · [Calculation](../../../../benchmarks/tambora_origins.py) · [All bounds and examples](origins.csv)

## How much discrepancy survives?

With WGS84 distances and ordinary rounding the smallest possible worst discrepancy for the five land groups lies **between 2.635 and 2.647 km**. This remains after allowing both coordinate and distance rounding. It does not apportion the error. Restricting the origin to within 5 km of the working vent gives the same enclosure.

The next table shows the earlier, deliberately *relaxed* minimum in km, useful for comparing deletions. A positive lower bound excludes a solution. The upper bound here applies only to the relaxation. Compatibility requires a second calculation.

| Land group omitted | Anywhere on Earth | Within 5 km | Can the remaining rows agree? |
|---|---:|---:|---|
| None | 2.496–2.498 | 2.496–2.498 | No |
| TB141/142 | 2.496–2.498 | 2.496–2.498 | No |
| TB-080 | below zero | below zero | Yes, with coordinate rounding |
| TB-093 | ≥2.311 | ≥2.364 | No |
| TB-108 | 2.496–2.498 | 2.496–2.498 | No |
| TB-144/145 | ≥2.345 | ≥2.398 | No |

For example, use 117.9968° E, 8.2189° S. In each retained coordinate rectangle go 99% of the way from its centre to each corner. The distances span or reach inside each permitted interval by at least 0.44 km measured from the limiting edge. By continuity an allowed position exists at every site. The point is within 5 km of the working vent. Neither the origin nor any positions used for this demonstration are geographic estimates. The test does not require sites to be dry.

**Conditional check.** Give TB-080 its entire coordinate rectangle. If the other four rows meet their intervals, its distance must be strictly between 34 and 38.5 km. Replacing its distance interval in turn by [0, 34] and [38.5, 96] km still gives positive global lower bounds (0.364, 0.007 km). Longer distances are impossible since TB141/142 is at most 43.5 km from that origin and the two site boxes are less than 28 km apart. This leaves more than 5 km to the closest permissible edge of the reported 44 km. The two thresholds came from a separate reader's calculation. They are conservative tests, not confidence limits.

## Counterexamples

* The centres of TB-093 and TB-108 are 17.771 km apart. Exact radii differ by 18 km. With ±0.5 km on each radius all ten land pairs pass the triangle inequalities, yet joint agreement still fails. Holding the centres fixed also defeats the four-site example after dropping TB-080 (lower bound 0.184 km).
* The single-deletion answer survives a sphere of radius 6,371 km, truncating coordinates toward zero, ±1 km on distance alone in addition to ordinary coordinate rounding, and doubling **both** rounding allowances. Even the last leaves at least 1.204 km unexplained for the five. Dropping TB-144/145 tests the interpretation of its spaced longitude.
* The four [marine cores](../marine/README.md) alone fail on WGS84 (≥0.686 km), including with ±1 km (≥0.186 km). **The sphere admits all four** and even the eight rows without TB-080. For the latter try 118.0041° E, 8.2378° S on that sphere. The same eight fail on WGS84 (≥0.868 km). All nine together fail on both. A successful convention chosen after seeing the data is no evidence of its use by the authors.
* An initial disk around each whole coordinate bin left the marine answer open. It allowed excessive latitude movement at two coarse longitudes. Subdividing those bins resolved the ambiguity. We used true printed bins for every positive example.

## Reproduce the bounds

Run `python -m benchmarks.tambora_land` from the repository root. Inputs in the code give only site keys, positions and distances needed here. All nine groups were checked against the publisher's table. Keep the 422 km entry at T84-27 and its 2013 longitude. The [crosswalk](../supplied-crosswalk.csv) concerns a later compilation. At 118° E, 8.25° S, WGS84 distance minus reported km in land table order is −2.075, −7.039, +0.582, +0.275, +0.480. At G6.5, T84-37, T84-42 and T84-27 it is −2.376, −0.933, −3.638 and −2.287.

1. Use closed intervals of ±0.005° per coordinate (±0.05° longitude for T84-42 and T84-27) and ±0.5 km around the whole distances. For truncation shift centres east and south by the respective half-widths, including limiting edges. Use the specified geodesic for both distances and the local origin restriction. No stochastic model or height correction.
2. Tile each site rectangle by one or ten squares of half-side *h* degrees. Each fits inside a geodesic disk of radius *r* = 112√2 *h* km. A straight path in coordinates gives this bound since both the meridional and parallel linear scales are below 112 km/degree on either surface. For site *i*, minimize |distance to square centre − reported distance| across its squares, then subtract *r* and the permitted distance half-width. The triangle inequality makes this a lower bound on the true site excess. Take the maximum over sites to obtain *f* at an origin. Negative values mean slack in the relaxation.
3. Begin with a ±4° square around the working vent. Every tested set contains a site within 1° on both axes of that vent with reported distance ≤120 km. Outside the latitude range, separation exceeds 3° at over 110 km/degree. Inside that latitude range and outside the longitude range, even the horizontal chord is at least 2 × 6371 cos(13°) sin(1.5°) km, using the shorter longitude difference. Neither can beat the initial value at the working vent (<10 km). The same argument with a square extending ±0.05° on each axis from the vent encloses the local 5 km disk.
4. Every operation in *f* preserves a Lipschitz constant of one in origin distance. Subtract the cell radius from its centre score to bound the entire cell below. Use visited eligible centres as upper bounds. Split remaining cells into four, pruning only when the lower bound exceeds the best value or the entire cell lies beyond the local radius. Stop at a gap under 0.001 km. Use a 0.000001 km numerical guard on bounds and round outward to metres. These are numerical enclosures conditional on accurate inverse geodesics. Grid precision says nothing about survey accuracy.
5. For every nonpositive global lower bound require a local witness as above. The saved margin is the minimum across sites of the smaller of (maximum tested distance minus allowed lower edge) and (allowed upper edge minus minimum tested distance), rounded down with the guard. A blank witness means exclusion. `fixed` uses radius rounding alone, `wide` doubles distance allowances, `double` also doubles coordinate allowances and `short` and `long` are the two conditional tests. Additional checks beyond the design include the pooled deletion, fixed, double and conditional tests.

**Tighter primary bound after critique.** In `land_limit`, repeat the global lower bound using 16 × 16 covering squares in each land rectangle. This raises the lower bound to 2.635 km. For the upper bound use 118.03007° E, 8.24958° S (3.313 km from the working vent). At each site choose the actual rectangle corner closest in distance to the reported radius. Take the largest absolute distance discrepancy and deduct only 0.5 km. Rounding outward gives 2.647 km. This construction is feasible in the local domain and thus also in the global domain. Both true optima lie between the same limits. Endpoints are included by design. Small inward perturbations also preserve the reported bounds.
