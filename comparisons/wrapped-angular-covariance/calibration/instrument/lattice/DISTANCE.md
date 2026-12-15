# How much does the location of a map error matter?

**On these synthetic deposits, charging up to twice as much for errors farther from stations cannot reverse the 32 cm advantage of modelling saturation.** This holds for every tested pair, each of its two shifts and every mixture retaining the original frequencies of deposit shapes and station layouts. An unrestricted map of local costs can reverse one pair. The [spatial smoothness test](SMOOTH.md) shows how abruptly such a map would have to vary.

[Question and protocol](DISTANCE-PLAN.md) · [Original shifted grids](README.md) · [Overall losses](LOSS.md) · [Distance calculation](../../../../../benchmarks/wrapped_angular/lattice_distance.py) · [Tests](../../../../../tests/test_lattice_distance.py)

## What is held fixed

Use the released masks on four artificial deposits in each of three 96-station layouts. A noisy measurement reaching 100 cm saturates. We compare fitting the event “at least 100 cm” with fitting a point at the ceiling. We ask only whether the predicted smooth median is on the correct side of **32 cm**. Both a missed area and an extra area cost one unit per km² before applying a spatial multiplier. Every multiplier applies equally to the two forecasts. The change is **event minus capped point**. Negative cost change favours the event. Weighted km² are units of error cost.

Use the two original grids together as a check. The main test uses all eight new pairs, four at 2,048 and four at 8,192 nodes per shift. Match before subtracting. Within each comparison use one set of case weights across the entire map and every shift. There is no normalization by the weight assigned to a particular case's errors. Give each case 1/12, or let the association vary with row sums 1/4 and column sums 1/3 as in the [allocation proof](LOSS.md#why-the-search-is-exhaustive). For any fixed cost map the objective is linear in case weights. The 415 tables include all vertices even for real allocations. A table such as `300,021,003,120` gives weights in twelfths. The rows are single, fork, secondary and diffuse. The columns are layouts 72437, 191411 and 333667.

This is an exploratory analysis of exposed examples. The [distance protocol](DISTANCE-PLAN.md) was recorded locally before calculating the new contrasts. The previous summaries and sensitivity to individual shifts were known. The protocol's SHA-256 is `519d4d80c4d7b3e0dfb105b5a3c51b380302e9dff6a82915c36253e9cb6e711b`. The copy here entered Git after the analysis. The stricter shared position calculation below is an additional check. No new forecast, unseen field survey, fitted parameter or original decision is involved.

## One increasing penalty for distance

At node i let dᵢ be its quadrature area times the change in its error indicator. After including the case and grid weights, sum these signed quantities to get D. Let R be the maximum local cost relative to the minimum of 1. A nondecreasing function of nearest station distance in [1,R] is a mixture of steps on a finite grid. Place the successive increments of the function at their respective cuts, allowing any unused increase to sit beyond the last point. At each cut sum the changes at and above that distance, keeping ties together. Write T for the largest such sum including the empty tail.

The worst change is **D + (R − 1) T**. For D < 0, if T is positive, the first tie occurs at `1 − D/T`. If T is zero there is no finite switch. Distance is measured in km on the equal-area disk at 47° using every station, regardless of reading. The same cut applies to every case. Locations at a given distance can differ across layouts.

| Requirement with fixed margins | Smallest R permitting a tie | Largest change at R = 2 (km²) |
|---|---:|---:|
| Historical pair | No finite tie | −663.68 |
| Any of eight new pairs | 59.39428 | −519.68 |
| Any of sixteen individual new shifts | 17.71672 | −504.99 |
| Coarser resolution mean | No finite tie | −689.17 |
| Finer resolution mean | No finite tie | −746.52 |

The columns optimize separately. Only three new pairs, all coarse, can reach a tie. Each example cut falls strictly between consecutive distinct distances in its comparison.

| Pair | Table at first tie | Cut (km) | D (km²) | T (km²) | First R |
|---|---|---:|---:|---:|---:|
| 1 | `201,030,003,210` | 36.12 | −562.513 | 0.65549 | 859.156 |
| 2 | `102,030,012,300` | 34.76 | −695.835 | 0.56391 | 1,234.947 |
| 4 | `102,012,030,300` | 33.25 | −972.173 | 16.64843 | 59.394 |

Under equal weights all tested upper tails have nonpositive changes. Individual cases behave differently. On the finer mean, single with layout 72437 already loses about 781 km² at unit cost. Secondary with layout 333667 saves about 38 km² but admits a tie at R ≈ 1.134. These contrasts cannot describe every location in a natural eruption.

## Why the distance restriction matters

If the price can vary freely with location, **sum before taking the positive part** at points sharing a price. Charge R where that sum is positive and 1 elsewhere. This gives the exact maximum. A location shared across layouts need not be equally far from their stations. The unrestricted position and distance rules thus impose different constraints.

| Where a price must be shared | First R over new pairs, equal case weights | First R over new pairs, fixed margins | Worst change at R = 2, fixed margins (km²) |
|---|---:|---:|---:|
| Only between forecasts, separately by case | 3.82294 | 1.91585 | +47.79 |
| All shapes at one position in a layout | 4.64609 | 1.94034 | +33.00 |
| All layouts and shapes at the same projected position | 4.77165 | 1.94034 | +33.00 |

At double cost the largest increases in all three rows occur for `300,021,003,120` on coarse pair 1. This uses the error signs to construct an adverse price. It supplies no evidence of the location of populations, damage or economic value. The masks also allow an [exact check of a continuous spatial restriction](SMOOTH.md).

## A control for site geometry

At 30 km count equality with the farther group. Keep each forecast and truth fixed, rotate only the site locations around the vent in 24 increments of 15° including the original, and recompute the far contribution. Rotation holds the radial distribution of sites fixed. The mean over this grid of bearings can still retain angular structure. All entries below are contributions to an **equally weighted twelve-case** mean in km² before increasing prices.

| Contribution | 2,048 mean | 8,192 mean |
|---|---:|---:|
| Near | −976.68 | −986.20 |
| Far | −246.39 | −223.50 |
| Far averaged over rotations | −314.96 | −317.24 |
| Far from the secondary shape alone | −2.85 | +7.26 |
| Of that, where its distal pulse is larger | −12.78 | −9.86 |

The saving beyond 30 km in the actual geometry is smaller than in the rotation average. Even within the secondary shape, the distal-dominant part still improves on both means. The combined secondary contribution switches sign. That makes an explanation based on the distal pulse alone inadequate. No disagreement is as far as 100 km from a station, even under rotation. Beyond that distance the test cannot distinguish correct agreement from a shared failure. Rotating costs without refitting cannot estimate the causal effect of collecting samples elsewhere.

## Recovery

~~~sh
python -IS benchmarks/wrapped_angular/lattice_loss.py --spatial
python -m benchmarks.wrapped_angular.lattice_distance --detail
python -m pytest -q tests/test_lattice_loss.py tests/test_lattice_distance.py
~~~

The first command needs only the [area inputs](LOSS.md#what-can-be-checked-without-positions). The second requires a complete checkout and the scientific environment. It checks all 84 frozen synthetic survey identities, all 36 three-arm fingerprints and analytical truth before use. The [original bridge](REPLAY.md) from fits to masks is assumed. For the distance order, both coordinates and the specified binary64 axis factor are rational. After undoing the axis scaling, one common denominator suffices for squared distances. Compare integers before rounding distances for display. The rotation check uses floating arithmetic separately. It reports the closest distance to each fixed boundary and checks the unrotated partition against exact membership.

Expect 10,404 changed classifications at 9,372 distinct layout and node pairs. Independent arithmetic gave exact agreement on 60,175 area sums across 29 comparisons and 415 tables. A separate check of 674,784 rotated memberships with bounds on the trigonometric factors agreed. The smallest distance to a rotated boundary exceeded 0.000059 km. These checks concern discrete nodes. They provide no bound on the error of integration between nodes. Inspect all case, cut, shift and control rows with `--detail`. The summary labels a case with an existing tie or loss at unit cost by 1.
