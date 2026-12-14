# Can three anonymous map marks be tied to the Makuiwa localities by geometry?

**Source-only protocol before enumeration.** No fallout model, contour shape, measured thickness or clast diameter enters the assignment score. The [forest study](../makuiwa/README.md), [registration checks](../station-registration/README.md) and [reinterpreted stratigraphy](../baba-2022/README.md) precede this test. Individual separations, including the strong corrected positional agreement of B065 with MK-5, and the 50 and 60 cm coincidences are already known. This is an additional challenge to a proposed correspondence. It is not blind validation. Changes to this protocol after inspecting any rank must be recorded as exploratory.

### Hypotheses and possible failure

Test B060→MK-4, B065→MK-5 and B067→MK-2. The three marks correspond to separately mapped observations. The two numeral coincidences and the shape of the local cluster motivate the hypothesis. Later records name additional MK-1 and MK-3 localities absent from the published 1985 three-locality comparison. A station may have had no named counterpart, and two members of one locality can occupy different exposures. No assumption that all three match is needed for the partial checks. If none match, no additional A measurement follows by default.

Even agreement on locality cannot establish phase identity, resampling of the same transect or a quasi-uniform deposit. MK-4 itself spans a substantial interval. The 2022 reading applies to specified brown beds, with fragmentary recent exposures. Do not infer that absence of a matching name establishes a primary A deposit.

### Fixed inputs

Paths are relative to `data/audits/`. Require exact SHA-256 before computation.

| Input | SHA-256 |
|---|---|
| `fuji-1707/layer-table.csv` | `ec15fad6402f43876c76f60f44ab7e475320fd6f51987697045429f0a18c480c` |
| `fuji-hoei-revision/station-registration/positions.csv` | `1c56db3d1be841eccecd58b7537dce5f65765053c345f5d97ab6c76da185756b` |
| `fuji-hoei-revision/baba-2022/symbols.csv` | `9fe34b0f1e8cc966a2703616987e1b1daa5fed01289f9e645e5281d78dafb780` |
| `fuji-hoei-revision/opening-relief/symbols.csv` | `33c36292768bba1a5dac5b8353f0137072aed4e674d66aae9e0003437ac13c87` |
| `fuji-hoei-revision/makuiwa/registration.csv` | `4650029e7f441b99c76b61d01f8452962cea75e30a95419507847740f1ec7831` |

### Positions, rankings and reporting

1. Source marks in the order B060, B065, B067. Use each mark's 2.5 km exclusion position as the primary frame. It omits the local ties from the already published registration. Also run each of the principal leave-self-out, raw graticule and all-tie positions. The all-tie frame directly favours two proposed matches. Errors in the three positions are correlated and the outer registration still uses other selected ties.
2. For MK-1 and MK-3 use KML 62 and 61 throughout. For MK-2, MK-4 and MK-5 use the 2022 GSI-registered diamonds as the primary frame. Use the same diamonds under full GLO-30 similarity as a second frame. For a third frame use KML 60 and 40 with the 1985 MK-5 estimate. For a fourth and fifth frame use the 1985 MK-2 anchor, MK-5 and each of the two MK-4 endpoints in turn. The 1985 source depends on KML 60. The GSI and GLO-30 alternatives share the 2022 figure. The twenty combinations of frames cannot serve as independent replication.
3. In each combination, enumerate the empty assignment and every injection from each of the seven nonempty subsets of the three B marks to the five MK labels. Expect 1 empty, 15 single, 60 double and 60 triple assignments. A missing link remains unresolved without penalty. **Rank only within exactly the same subset and frames.** Never compare the raw cost of matching three with matching two. Retain all assignments, choices of unresolved marks, unpenalized distances and alternate ranks.
4. Compute WGS84 inverse geodesic distances in metres. Round distances to the nearest centimetre, ties to even, before arithmetic for reproducible ranks. Primary cost is the sum of squared displacements. Also rank by the sum of absolute displacements and largest displacement. As a check on a shared translation, rank by the sum of absolute mismatches of within-cluster pairwise distances where at least two labels are assigned. This last metric cannot identify orientation, especially in a two-point comparison. Retain the unscored empty assignment. Equal scores share rank 1 plus the count strictly better. Do not break scientific ties by output order.
5. Report the hypothesized assignment's ranks for all subsets and methods, the best competing assignments, their actual distances and any metric-dependent reversals. Separately restrict the triple comparison to B060→MK-4 and B067→MK-2 to compare the remaining MK-1, MK-3 and MK-5 alternatives for B065. Compare losses when each named destination is forbidden in turn, within the same cardinality and subset. No optimal-distance threshold, tuning, probability of identity or forced match. Failure to rank first under the primary squared-distance criterion is counterevidence for that geometry. Agreement with a single candidate at a distance small relative to another is still compatible with a different, unnamed exposure.
6. Do not change station admission from ranks alone. Flag for independent textual review any proposed assignment beaten under the primary metric and frames, a rival preferred under both absolute and maximum displacement, or unresolved metric ties. Include the unnamed-pit and omitted-cluster alternatives in the paired opening-fall study regardless of the ranking.
