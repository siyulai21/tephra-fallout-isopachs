# How much does an exponential-mixture assumption buy?

**At twelve radii with 5% relative reporting error, a change in the thinning assumption nearly doubles the best possible error factor.** With length scales from 3 to 10,000 km, positive mixtures of exponentials allow a worst-case factor near 1.0715. If the local log slope alone must stay within the same rate range, two fields of **25 and 105.27 km³** can share all twelve reports. The best uniform factor is then about 2.0521. Both comparisons use area on the same finite equal-area disk.

![Two admissible thinning curves give the same twelve reports but total about 25 and 105 km³. The smaller deposit loses thickness earlier in each gap between observing circles.](slopes.png)

In this example the smaller field thins rapidly just after each observed circle. The larger field thins rapidly just before the next one. Both follow a slower decline over the rest of each gap. At each circle the two means equal 95% and 105% of the common report. The two fields can differ considerably between circles. The last shared report at 8,192 km is about $1.4\times 10^{-10}$ cm, a reminder that the relative-only error model is an idealization. The illustration integrates the two profiles in ordinary floating point and checks the totals against their separate arithmetic bounds.

## All twenty comparisons

An error factor $c$ puts the estimate between $V/c$ and $cV$ for every allowed field and set of reports. Each cell shows the [mixture factor](../minimax/) followed by the **slope-only** factor. Numbers are rounded to two decimals. The shortest thinning length stays at 3 km. The last column allows a zero local rate. Neither class can assign volume outside the physical disk.

| Observing radii in projected km | $L=300$ km | $L=3,000$ km | $L=10,000$ km | $L=\infty$ |
|---|---:|---:|---:|---:|
| Six inner, doubling from 4 to 128 | 2.17 → 3.93 | 16.34 → 33.22 | 33.58 → 68.76 | 49.78 → 102.23 |
| Eight nearby, inner plus 256 and 512 | 1.11 → 1.85 | 4.42 → 8.82 | 8.59 → 17.72 | 12.45 → 26.01 |
| Eight distant, inner plus 1,024 and 8,192 | 1.30 → 3.61 | 1.35 → 7.28 | 1.40 → 7.80 | 1.40 → 8.35 |
| Eight wide, tripling from 2 to 4,374 | 1.06 → 2.56 | 1.13 → 2.94 | 1.39 → 3.03 | 1.63 → 3.14 |
| Twelve, doubling from 4 to 8,192 | 1.05 → 1.85 | 1.05 → 2.01 | 1.07 → 2.05 | 1.09 → 2.10 |

All [twenty paired bounds](classes.csv) separate. The slope-only factors are 1.66 to 5.95 times the corresponding mixture factors. The two intervals are closest in relative terms for the nearby rings at 300 km and farthest apart for the distant rings with no upper length limit.

The preferred **eight-circle design changes** in two of the twelve [pairwise contrasts](eight.csv) with the [original comparisons](../minimax/eight.csv).

* At $L=300$ km, the mixture assumption favors the wide rings over the nearby rings. With a slope bound alone the nearby rings win, with a factor near 1.85 versus 2.56. Adding four more distant circles to the nearby set improves the slope-only factor by less than 0.000025, even though their near-tie is numerically resolved.
* With no upper length limit, mixtures favor the two distant additions over the wide set. The slope-only factor is about 8.35 with the distant additions, compared with 3.14 for the wide set. Sampling close to the edge of the disk leaves considerable freedom over long gaps.

All [80 nesting tests](nested.csv) separated in the required direction. All twenty [signed checks](residuals.csv) passed at the first proposed margin. The largest verified upper-to-lower ratio for the **volume ratio** is below 1.000000000101. The run used about 30.78 CPU seconds for proposal, checking and replay within the generation step.

## What makes the guarantee possible?

Each circle gives a report $y$ for its **complete mean**, with deterministic error at most 5% of $y$. There is no absolute error allowance, so this assumes implausibly fine resolution in thin tails. The field is positive and has at least 25 km³ of bulk volume. The mean $M$ satisfies $-1/3\le(\log M)'\le -1/L$ per equal-area kilometre almost everywhere, with an absolutely continuous log mean. Here $1/\infty=0$. A kink is allowed. A rise, cutoff or faster decline is excluded.

A positive mixture of exponentials with those thinning lengths is a special case. Its log slope can only become less negative with distance. Here thinning can alternate between the slowest and fastest rates. Each upper factor is checked against **every** field in this wider class, including all mixtures in the original class with the same rates.

These conditions do not follow from a deposit's appearance. Even a decreasing continuous mean can have arbitrarily large volume without a bound on inward growth, as the [inner cone example](../SLOPES.md#physical-assumptions-and-a-counterexample) shows. Angular irregularity is unrestricted because the reports already give full-circle means. Isolated site readings do not give those means.

### A counterexample in the project's own test fields

For the [secondary peak](../../../DESIGN.md) the true radial mean **increases** at 154 km. To see this directly, let $P_k(x)$ denote the regularized lower incomplete gamma function. Averaging the [two synthetic pulses](../../../../../../benchmarks/wrapped_angular/calibration_design.py) over bearing leaves means proportional to $r^{k-2}e^{-r/s}$ for shape $k$ and horizontal scale $s$. At $r=7\cdot22$ km the shape-11 contribution has log slope $1/77$ and the shape-2 contribution has log slope $-1/19$. The ratio of their derivative magnitudes is

$$
\frac{10\cdot19^3\cdot7^9}{11\cdot22^2\cdot77\cdot10!}
\frac{P_2(D/19)}{P_{11}(D/22)}
\exp(154/19-7)>1.86,
$$

where $D$ is the disk radius. Indeed $P_2(D/19)>1/2$, $P_{11}(D/22)\le1$ and the exponential exceeds two. This shape would still violate monotonicity after scaling its original 21 km³ to meet the volume floor. A smaller worst-case factor under either thinning assumption provides no guarantee for such a field.

## Reading and replaying the bounds

For each layout a [pair of profiles](partitions.zip) shares the same reports and forces a lower factor on any single estimate. The [coefficient table](coefficients.csv) gives exact rational report multipliers for a matching upper factor. To apply it to compatible reports in cm, sum the products of each report and its multiplier. Divide by the **upper** factor in [conditions.csv](conditions.csv) and use 25 km³ if this gives a smaller value. The [proof](../SLOPES.md#a-matching-estimate-from-the-reports) treats the possibility of a positive absolute allowance separately. No such cases were evaluated numerically here.

The search uses decimal bisections. It proposes changes of slope at rational distances inside each gap. The separate verification encloses both resulting volumes by rational arithmetic, checks a signed backward recurrence over the entire cone of admissible means, and rounds square roots outwards. The bounds depend on correct implementation. The solver-free replay checks the shape and grid membership of the recorded search steps, then verifies both certificates from the final breakpoints. The search objective at earlier iterations is recorded under checksum. Repeating its numerical value requires a search rerun.

[Registration](https://github.com/siyulai21/tephra-fallout-isopachs/tree/019ba5031b356db98009b735dca4d3adcf1bce76) · [Proposals](../../../../../../benchmarks/wrapped_angular/calibration_slope_search.py) · [Verification](../../../../../../benchmarks/wrapped_angular/calibration_slopes.py) · [Comparisons](../../../../../../benchmarks/wrapped_angular/calibration_slope_report.py) · [Checksums](receipt.json)

From the repository root the first command requires only Python's standard library. The following commands repeat generation and comparison in scratch, then draw the illustration in the [tested environment](../../../../../../requirements-tested.txt). Add `--case twelve-L10000-e0.05-a0` to the first generation command to run only the illustrated pair. Omit that filter to resume the entire study from a matching partial work directory.

~~~sh
python -S -m benchmarks.wrapped_angular.calibration_slope_report --verify
run="$PWD/results/calibration/slopes-replay"
python -S -m benchmarks.wrapped_angular.calibration_slope_report --work "$run/records"
python -S -m benchmarks.wrapped_angular.calibration_slope_report \
  --output "$run/release" --bundle "$run/records"
python -S -m benchmarks.wrapped_angular.calibration_slope_report --output "$run/release" --verify
python -m benchmarks.wrapped_angular.calibration_slope_plot --output "$run/release"
~~~
