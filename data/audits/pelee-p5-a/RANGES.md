# Pelée P5 · Do the twelve printed distances lead to one vent?

**Rounding to the nearest 0.1 km cannot reconcile the twelve distances on either map, even with a completely free source location.** The least common discrepancy is about 220 m. Omitting site 229 reduces it to about 65 m. Every other single omission in the main horizontal comparison still requires over 209 m. Preserve the conflict at 229. Its printed distance, its mapped coordinates and even a possible field error remain separate questions.

[Prior inspection and protocol](RANGE-PROTOCOL.md) · [Frozen revision 69e7cd4](https://github.com/siyulai21/tephra-fallout-isopachs/commit/69e7cd44bf866c1bbd39b6773e06a4cde415d40e) · [Source versions and reproduction](../../sources/pelee-p5-a/RANGES.md) · [All minima and signed residuals](range-minima.csv) · [Width tests and regions](range-feasibility.csv) · [Independent bounds](range-box-check.csv)

![All 78 minimax widths and a diagram of the common-origin regions for the two principal readings](range-comparison.png)

F2 is the main Fig. 2 and S1 is supplementary Fig. S1. The left panel reports upper ends of tight numerical brackets. On the right the orange and green regions use **different** tolerances. Each uses the first fixed width in the protocol that permits a common point on both maps for its subset. The extent and shape depend on that choice. The 1 m grid is for drawing only. The calculations cover the continuous plane.

## How big is the inconsistency?

Let each point on a map be a fixed site. At a candidate origin, calculate all horizontal distances and subtract the values in [Table S1](../../sources/pelee-p5-a/table-s1.csv). Take the largest absolute difference. Its minimum over all possible origin locations is the **least common half-width**, w, in metres. Equivalently, give each printed distance an interval extending w metres in either direction. The least w permits at least one origin satisfying all intervals together. This definition gives no prior advantage to any summit marker.

| Locations, distance convention | All 12, w in m | Omit 229 | Omit 232 | Omit 234 | Omit any one of the other nine |
| --- | ---: | ---: | ---: | ---: | ---: |
| F2 visual, horizontal | 220.8 | 65.4 | 212.5 | 218.8 | 220.8 |
| S1 visual, horizontal | 217.8 | 65.9 | 209.4 | 215.6 | 217.8 |
| F2 bright fill, horizontal | 218.9 | 65.4 | 210.5 | 216.9 | 218.9 |
| S1 bright fill, horizontal | 219.4 | 65.7 | 211.6 | 217.7 | 219.4 |
| F2 visual, straight slant | 214.6 | 102.6 | 208.3 | 212.8 | 214.6 |
| S1 visual, straight slant | 211.6 | 107.0 | 205.1 | 209.6 | 211.6 |

There are six readings of the **same** distance table, each evaluated intact and with every single omission. None meets ±50 m. Main horizontal ranges alone imply a further common allowance of at least 168–171 m beyond nearest-tenth rounding. A hypothetical horizontal position uncertainty bounded by a fixed radius could absorb at most that radius in a station's distance. The printed station radii are roughly 169 m on F2 and 148 m on S1. Those estimates describe ink. Without original field coordinates they are neither hard limits on location error nor standard deviations. A few metres of difference from such a footprint cannot establish a transcription error.

The slant alternative measures the straight line from an illustrative origin at 1,400 m to each printed altitude. It helps some overall comparisons, yet gives larger residuals for the eleven sites excluding 229. Table S1 specifies distance from the vent, without establishing here a particular method for measuring it. Ground-path distance and a different source for individual phases have not been ruled out. Site 232 belongs to Unit B and is explicitly included for this geometric test. Omitting that row leaves the large conflict among the Unit A distances.

## Why site 229 matters

The strongest result concerns the distance table. It does not settle the field interpretation.

* **At five reference points** the two primary station readings put 229 between 340 and 420 m short of its stated 9.4 km. The [probes](range-probes.csv) use each map's orange fill centroid, each orange bounding-box midpoint and a modern IGN point. Over all probes the largest grid versus WGS 84 ellipsoid difference after rounding is 1.54 m. At the modern point, all other stations on the two primary maps have absolute discrepancies below 77 m.
* **With a free origin**, the minimax witnesses bring the discrepancy at 229 down to roughly −220 m while creating nearly equal positive discrepancies at 232 and 234. The witnesses for the other eleven instead leave 229 about 387–389 m short. Compromise positions therefore move in response to one table entry. The witnesses are feasible examples at the numerical upper bound. They do not determine a physical paleo-vent.
* **On the ground**, the primary readings of 229 are about 1.26 km inland by the modern high-water line. Extending the bearing from each of the five references out to 9.4 km still lands 0.91–0.98 km inland on the same reference coast. These are hypothetical endpoints. A simple land check cannot choose between the ranges or resolve the printed altitude of 10 m. Steep relief, valleys and coastline change warrant separate testing.
* **Across the plates**, the twelve visual station centres agree within 13 m. Their agreement could come from reusing the same underlying points. The [within-plate alternatives](range-positions.csv) change two ambiguous positions substantially, S1 194 by 57.6 m and F2 218 by 32.0 m. They scarcely affect the conclusion. Another unstarred number, 251, lies over 7.7 km apart on the two maps. The [cross-check](range-matches.csv) also preserves a ~30 m coincidence between F2 triangle e and S1 circle 245, without assigning them a common identity. Neither number enters the range test.

The two orange summit graphics span about 695 × 644 m and 886 × 823 m respectively. Their centres and alternative reference positions are in [the check record](range-checks.json). These extents belong to the source marker. They cannot be added separately at each station. The free-origin test already allows the origin to move anywhere, including outside both drawings. The repeated fields of nearly identical dots cannot be pooled as geographical replicates.

## Is there another possible region?

**At every tested width the feasible set was either empty or connected.** The distinction matters because even two exact distances can have two mirror-image solutions. All 624 configurations were checked independently of a starting point. Of these, 254 are feasible. The count includes one width 1 m above the upper bracket of each minimum. No second component or unresolved directional comparison was detected. This result is confined to the tested widths. A connected region can contain many possible origins.

For example, on F2 at ±250 m with all stations the feasible region extends over about 121 m east–west and 252 m north–south. At ±75 m without 229 its extents are about 27 m and 117 m. The actual areas do not fill their bounding rectangles. The [region table](range-feasibility.csv) gives each component as `[min E, min N, max E, max N]` in EPSG:32620. Empty lists mean no intersection.

## Numerical evidence

[Survey calculations](../../../benchmarks/pelee_p5_range.py) · [Geometry](../../../benchmarks/pelee_range_geometry.py) · [Integer cross-check](../../../benchmarks/pelee_p5_box_check.py) · [Geometry tests](../../../tests/test_pelee_range_geometry.py)

1. Each allowed distance interval defines a closed planar annulus or disk. For slant distance, subtract the squared height difference from each squared radius before taking square roots. A negative upper result makes the constraint impossible. Clamp a negative lower result to zero.
2. A nonempty intersection is compact. Its rightmost point is a boundary crossing, a tangency, the centre of a zero-radius constraint or an extremum of a single boundary circle. Enumerate all such candidates and check all ranges at once. Use a numerical guard of 0.0000001 m. Bisection brackets the least half-width within 1/256 m. Recompute residuals for **all** sites at the feasible upper witness. The omitted site is still present in the residual columns and does not constrain that witness.
3. Split a vertical sweep at every circle crossing, tangency and extremum. At each cut, intersect the closed outer intervals and remove the **open** holes of the inner circles. Between cuts, boundary arcs have fixed order. Trace each intervening interval to its corresponding limiting intervals on the adjacent cuts. Count components of that graph and take their extents, including zero-area contacts. Repeat with axes reversed and with 10⁻⁸ and 10⁻⁷ m comparisons. Count and extent checks agree to 0.001 m. Synthetic tests include mirror branches, internal and external tangencies, nested circles and translated coordinates.
4. A second implementation uses only the rounded station positions, source elevations and ranges, proposed brackets and witnesses. Work in integer tenths of a millimetre, with boxes covering continuous positions. At a slightly reduced lower probe, split the containing rectangle until every child fails at least one necessary minimum or maximum squared-distance bound. No centre sampling is used. Widen the resulting certified bracket for up to 0.8 mm of radial change from station rounding and for witness rounding. The independent check tests 21,528 boxes across all 78 cases. The widest final bracket is 0.0076 m.

The numerical precision allows detection of calculation errors. Source precision, reuse of locations, unknown distance conventions and preservation dominate the scientific uncertainty. The study supplies no corrected coordinates and no thickness selection.
