# Which map is better when the costs change?

Treating a 100 cm reading as saturation helped locate the thick deposit in this artificial experiment. It also added excess area. **At 32 cm, one extra km² would have to cost about 6.18 missed km² to erase the average advantage on the fine grid.** With a stricter requirement of an advantage for every new grid pair and every reallocation retaining the same frequencies of shapes and layouts, the threshold falls to **2.11**. At 1 cm, both missed and excess area increased under equal case weights.

[Experiment](README.md) · [Exact areas](areas.csv) · [Analysis](../../../../../benchmarks/wrapped_angular/lattice_loss.py) · [Independent checks](../../../../../tests/test_lattice_loss.py)

![Four hundred and fifteen allocations at 1 cm and the cost range at 32 cm](loss.png)

This is an **exploratory reanalysis**. The earlier scores, grid results and some changes in area were known when the questions were asked. The search over case weights followed the first loss comparison. The joint checks followed the separate resolution checks. No fitted model, threshold, grid, case or [original decision](PLAN.md) changed. The artificial surveys reuse layouts, noise and the same four deposits. The 415 points are possible assignments of weights on twelve cases, with no implied probability. These scores cannot identify consequences for real people, a frequency distribution of eruptions or a preferred policy for field minima.

## What the scores measure

For each survey, shift and threshold let `T` be the true area, `P` the extra area in the forecast and `N` the missed area. All areas use the same discrete quadrature within a comparison. The overlap is intersection over union, `J = (T − N)/(T + P)`. A second rule charges `L = N + r P`, with unit cost per missed km² and nonnegative cost `r` per extra km². It treats all places as equally costly. Subtract the fit treating the reading as a point (`capped`) from the fit treating it as a lower bound (`censored`, called `event` below). Larger J and smaller L favour the event. All arms use the same upper limits for readings below 0.2 cm.

**Eight new grids of 8,192 points each.** Each case and shift has equal weight. Area changes are in km². The last column gives strict improvement in mean L. Values at a switch are ties. Numbers below are rounded only for display.

| Level | Change in mean J | Change after pooling areas | Extra area change | Missed area change | r favouring the event |
|---:|---:|---:|---:|---:|---|
| 0.5 cm | −0.013042 | −0.013272 | +2,666.13 | +655.88 | None |
| 1 cm | −0.016689 | −0.012865 | +1,033.01 | +1,016.62 | None |
| 8 cm | −0.007519 | −0.006511 | −113.43 | +370.22 | Above 3.2640 |
| 32 cm | +0.085140 | +0.079233 | +233.34 | −1,443.04 | Below 6.1844 |

At 1 cm the diffuse shape alone contributes a mean increase of 7,820 km² in extra area across its three layouts. Omitting it leaves the overlap change negative (−0.005875), while extra area now falls by 1,229 km². At 32 cm, equal cost saves 1,210 km² on average. With `r = 10`, the average cost increases by 890 missed-km² equivalents. At each of these two levels the sign of mean J survives omitting any one shape or layout on the fine grid. A complete layout or deposit shape can contain large individual exceptions.

## Why the four levels can disagree together

Under equal case and shift weights the following changes occur on the fine grid, comparing the same maps.

| Operation | Change |
|---|---:|
| Give 0.5, 1, 8 and 32 cm equal weight in the mean of J | +0.011972 |
| Pool areas within each level and then average the four J values | +0.011646 |
| Pool areas across levels as well before forming J | **−0.008766** |
| Count errors at each level, then add them with equal costs | +4,418.74 km² of threshold crossings |
| Charge the successive thickness increments instead | −24,549.52 cm·km² of absolute error on a five-value scale |

Each policy's pooled J weights individual scores by its own union areas. Pooling across levels gives more weight to the broad thin footprints. The pooled event score is 0.795813 and the point score 0.804579. Extra and missed areas summed over levels increase by 3,819.06 and 599.68 km² per map. Both changes force lower pooled J and higher cost for any nonzero pair of nonnegative penalties. In fact, multiplying the pooled change in J by the event union gives exactly `−ΔN − J_capped ΔP` when truth is common. All three overlap directions and both area increases hold for every new pair of shifts and on the earlier Sobol comparison.

One location may contribute several crossings. If a site's thickness is replaced by its largest attained level among 0, 0.5, 1, 8 and 32 cm, the absolute difference between two such values equals the sum of increments at the thresholds they disagree on. For example, 32 cm versus 1 cm contributes two errors or `7 + 24 = 31` cm, depending on the score. With increments 0.5, 0.5, 7 and 24 cm, the 32 cm decision dominates the change. The integral of this **discretized** absolute error falls by 0.245495 km³. This calculation loses everything within bands and above 32 cm. It cannot recover continuous absolute error or signed volume bias.

## Let the survey design vary

Let a weight be attached to each of four shapes crossed with three layouts. The baseline puts 1/12 on each case. To vary the association while retaining both sets of frequencies, keep the row totals at 1/4 and the column totals at 1/3. Entries can be any nonnegative real numbers. In the figure, each point represents one admissible integer table after multiplying by twelve. The shaded range on the right covers all such real weights and all eight pairs of new grids.

| Level | Range of mean J change at 2,048 new points | At 8,192 new points | Smallest total variation to tie at 8,192, free weights | Same, with both margins fixed |
|---:|---:|---:|---:|---:|
| 1 cm | −0.052788 to +0.002180 | −0.047942 to +0.003591 | 0.153113 | 0.238150 |
| 32 cm | +0.051931 to +0.133904 | +0.055905 to +0.129806 | 0.379219 | Impossible |

The first two columns keep the margins fixed. Each resolution averages eight shifts before the weights change. For 1 cm, seven of the 415 integer tables make **both** resolution means positive. None can make even the old Sobol mean positive under the same margins. To read a table, use the row order single, fork, secondary, diffuse and columns 72437, 191411, 333667. Divide each digit by twelve. For example, `030,111,003,300` turns both new means and seven new pairs positive.

**Can one real table reverse all eight pairs at 1 cm?** No. The best achievable minimum is −0.00037114945. The following checks certify it with exact arithmetic. Pair numbers start at one within each resolution.

1. Mix `021,120,003,300` with `030,111,003,300`, giving about 0.15172413 of the weight to the latter. Choose the fraction so that the first and fourth pairs at 2,048 points have identical changes. Both attain the stated minimum and the other six exceed it.
2. For any fixed weights, the minimum cannot exceed a weighted average of those two pair scores. Put about 0.57470627 on the first pair so the two integer tables above have the same weighted score. No other integer table improves it. The resulting upper bound equals the minimum in step one.

At 32 cm the smallest improvement over all new pairs and all tables with these margins is +0.043644. Equal-cost error falls by at least 520 km². Intersecting the strict inequalities `ΔN + r ΔP < 0` from all tables and pairs requires `0 ≤ r < 2.110668`, with the endpoint rounded. Restricting attention to the fine resolution mean yields 2.781394 for fixed margins and 6.184390 for equal case weights. Requiring improvement in each of the twelve individual cases on that resolution reduces the switch to 0.181223. Changing comparator also matters. Against the complete noisy readings (`inspected`), the fine-grid 32 cm mean overlap increases by 0.010528 with equal weights, but the range with fixed margins includes −0.016135.

### Why the search is exhaustive

After scaling by twelve, the row sums are 3 and the column sums 4. In a vertex of the feasible set there can be no cycle of positive entries linking rows and columns. An alternating perturbation around the cycle would preserve all margins in both directions. On a forest, remove a leaf and assign its remaining integer requirement to its last edge. Repeat to show every vertex is integral. The 415 tables contain all vertices, so they suffice for linear extrema. This applies to weighted means and to cost at a fixed price. It does not make the fraction of integer tables with a reversal a probability or suffice by itself to optimize a minimum over several comparisons.

Total variation is half the sum of absolute differences from baseline weights, the mass relocated. To erase a positive mean without margin constraints, shift mass from the largest scores first to a smallest score until the mean is zero. No other move can gain more per unit transferred. Reverse signs for a negative mean.

For fixed margins, split the space by whether each scaled entry is above or below one. Total variation is linear within each piece. Because every extra bound is integral, the same proof works on entries away from their bounds. Each integer table costs its number of zero cells divided by twelve. At a given cost keep the table that moves the mean farthest toward a sign change. In the plane of signed mean and cost, the lower convex boundary at zero needs at most two tables. This gives a lower bound on the true minimum by decomposing any possible solution within its own piece. Conversely a mixture achieving that bound has cost at most the interpolated cost by convexity. The code checks exact equality and the zero mean. The tests compare the results with a direct continuous linear program, including repeated scores and unreachable ties.

## Reproduce or challenge the conclusion

The first command uses standard Python and two source files plus `areas.csv`. It also works in the [methods handover](../../../../../scripts/README.md#research-packets). Run the second in a full checkout to check the reduction against the masks, original contrasts and pair labels. The third command also requires the numerical test dependencies.

~~~sh
python -IS benchmarks/wrapped_angular/lattice_loss.py
python -IS benchmarks/wrapped_angular/lattice_loss.py --detail --verify-archive
python -m pytest -q tests/test_lattice_loss.py
~~~

`--detail` alone works in the small handover. It prints both comparators, all levels, the original Sobol design and both new resolutions. It includes separate pairs, cases, subsets, deletion checks, scores at costs 0, 1 and 10, tie allocations and ranges. Use the rational values returned by `statistics`, `paired_witness` and `robust` for decisions near boundaries. For the chart, run `python -m benchmarks.wrapped_angular.lattice_loss_plot results/footprint-cost.png` with an existing output directory and unused filename.

[The table](areas.csv) has 864 rows in order of case, seed and level. Each of the seven area columns stores an **integer** in units of `2^(−power)` km² for that row. Read the digits directly as integers. Spreadsheet conversion or a floating-point round trip can change them. The integer reduction preserves the truth, extra and missed areas from each mask, with intersection equal to truth minus missed. To reconstruct the file, `area_rows(audit.read_archive(audit.ROOT))` returns the canonical bytes in the [analysis module](../../../../../benchmarks/wrapped_angular/lattice_loss.py). [Replay](REPLAY.md) explains what the masks omit, how to reconstruct full probabilities and which checks require refitting.

## What can be checked without positions?

At 32 cm let B be the area where the event forecast alone is wrong. If prices can range from 1 to R independently across the ground, the largest cost change for a case is `D + (R − 1) B`, where D is the change in total error area. With both forecasts evaluated against the same truth, the [small area table](areas.csv) places limits on B. Use P and N for extra and missed areas and H for the correctly covered area. Subscripts e and c refer to event and capped forecasts.

- Below the true threshold, the event-only error is at least `max(0, P_e − P_c)` and at most P_e.
- At or above the threshold, the corresponding limits are `max(0, N_e − N_c)` and `min(N_e, H_c)`. Even disjoint mistakes require room where the capped map was correct.

Sum the two lower or two upper limits. Nesting and separating the error sets attain the respective endpoints on divisible areas with enough room outside the threshold. The table alone cannot enforce a shared spatial structure or the indivisible grid cells. For the case-specific rule use the upper limit of B for the earliest possible tie and its lower limit for the latest. Aggregate D and B with the same weights before forming their ratio and optimize over the allowed tables. The endpoints need not use the same weights.

Run `python -IS benchmarks/wrapped_angular/lattice_loss.py --spatial`, adding `--detail` for exact fractions and assignments. With fixed margins, the first spatial tie over eight new pairs falls between R ≈ 1.11709 and 2.07499 when every case may use its own arbitrary map. With equal weights the range is 1.26558 to 5.17237. The lower endpoints also protect more restricted rules. The upper endpoints need not. The [location study](DISTANCE.md) uses the actual masks and [the smoothness study](SMOOTH.md) requires one map across layouts.

The same command gives two useful checks that do not need positions. Requiring every separate new shift in the extra versus missed area price calculation reduces the 32 cm switch from 2.11067 to 1.94172. At price 2, `300,021,003,120` gives −134.902 and +31.252 km² in the first two new shifts. Their mean still improves. In contrast, the discretized **depth** error decreases under every admissible table even for separate shifts. Its largest change is −3,096.65 cm·km², on seed 389017993 at `102,012,030,300`. Neither check supplies a bound on continuous volume bias.
