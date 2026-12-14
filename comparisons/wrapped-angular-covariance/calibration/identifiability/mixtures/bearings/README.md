# How many radii and how many bearings?

**The best use of 96 ideal observation sites depends on the allowed angular variation.** With a 300 km maximum thinning length, twelve rings give the best worst-case guarantee among the three tested layouts if the field is axisymmetric. At the tested log-gradient bounds of 1, 3 and 6 per radian, six rings with twice as many bearings do better. With thinning lengths up to 10,000 km and larger angular gradients, eight rings lead instead.

These are exact design implications within the [specified observation and field class](../BEARINGS.md), subject to numerical verification. The comparisons assume complete access to the chosen positions, known vent and projection, positive thickness, a known 25 km³ minimum bulk volume and a known bound $K$ on angular change in log thickness per radian. They do not supply $K$ for an eruption. In particular they provide no evidence that a site selected for field work is accessible or typical of its surroundings.

## What can hide between bearings?

Place $m$ equally spaced sites on a circle of positive radius. Let $d(\theta)$ be the distance in radians to the nearest site. Under the angular bound, both profiles $\exp(Kd)$ and $\exp(-Kd)$ cm give exactly 1 cm at every site. With $x=\pi K/m$ their complete means are

$$
P=\frac{e^x-1}{x},\qquad Q=\frac{1-e^{-x}}x,\qquad P/Q=e^x ,
$$

using one for both at $K=0$. Eight sites and $K=3$ permit mean thicknesses near 1.91 and 0.59 cm. This difference arises even with perfect readings. Larger gaps let the profiles separate farther. The [construction across multiple radii](../BEARINGS.md#equal-bearings-give-sharp-bounds) keeps each angular profile continuous, normalizes it by its mean and interpolates between circles. No additional radial continuity of bearing patterns is assumed beyond continuity of the field.

![Two admissible curves between equal readings have means about 1.91 and 0.59 cm. Four panels compare the checked worst-case factors from six, eight and twelve rings as angular variation increases.](bearings.png)

For fixed radii and numbers of sites per ring, **equally spaced bearings minimize worst-case multiplicative error**. A pair compatible with constant reports on each evenly sampled ring can give the same reports for any placement. This includes deterministic adaptive placement of the bearings under the fixed budgets. The [proof using the gaps](../BEARINGS.md#uneven-spacing-and-adaptive-choices-of-bearing) compares the extreme profiles by convexity and concavity. Even with different site counts per circle the geometric mean of the smallest and largest compatible volumes attains the square-root ratio guarantee on each transcript, using the infimum and supremum if necessary. Without any finite bound on $K$, the worst-case ratio is unbounded for every finite design considered here.

This result is specific to the worst case. It does not address optimizing expected loss, changing radii or counts after intermediate reports, or using independent directional evidence that excludes the constructed extremes.

## Which allocation won?

The exponential-mixture assumption applies to the **complete angular mean**, as in [the full-circle study](../minimax/). The instruments now report **individual site values**. Each value in cm may be wrong by 5% of the report plus $a$ cm. There is no independence assumption or averaging away of these errors. The three sets of fixed radii all span 4 to 8,192 projected km. [Their interior radii differ](../BEARINGS.md#fixed-comparisons-and-checks). Moving between these designs changes both sampling dimensions.

The entries give the layout with the smallest checked minimax error factor in each comparison, followed by the factor rounded for display. The first number is the number of circles and the second is the number of bearings **on each circle**. A factor $c$ gives an estimate between $V/c$ and $cV$ for every admissible field and report. The companion pair of compatible fields makes the bound sharp to the precision in the [complete table](conditions.csv).

| Longest exponential length | Added tolerance | $K=0$ | $K=1$ | $K=3$ | $K=6$ |
|---|---|---|---|---|---|
| 300 km | 0 | 12 × 8 (1.052) | 6 × 16 (1.213) | 6 × 16 (1.476) | 6 × 16 (1.981) |
| 300 km | 0.005 cm | 12 × 8 (1.069) | 6 × 16 (1.232) | 6 × 16 (1.495) | 6 × 16 (2.001) |
| 10,000 km | 0 | 12 × 8 (1.071) | 12 × 8 (1.304) | 8 × 12 (1.701) | 8 × 12 (2.520) |
| 10,000 km | 0.005 cm | 12 × 8 (1.766) | 8 × 12 (2.028) | 8 × 12 (2.472) | 8 × 12 (3.403) |

Some orderings are extremely close. With $K=1$, a 10,000 km length limit and $a=0.005$ cm the 8 × 12 layout yields a factor about 2.0277, compared with 2.0291 for 12 × 8. Their numerical brackets separate. A difference this small offers little guidance when the physical constraints themselves are uncertain. At the same length limit but with $a=0$, the 12 × 8 layout wins by about 0.0055. The comparisons leave open the global optimum over possible radii. Field costs can differ even at equal site counts.

## Using and checking the results

For a given design and compatible readings take the arithmetic mean of the reports on each ring. The [coefficient table](estimators.csv) gives an exact rational multiplier for each of these means. Sum the products and add the common intercept just once to obtain $U$ in km³. With $R$ the table's common ratio bound, $\max(25,U/\sqrt R)$ is the stated estimator. It uses the original physical reporting law and the outward angular constants. Negative multipliers must be retained. The proof is conditional on the means and all underlying constraints being compatible. Particular directional reports can be more informative than these uniform guarantees.

* All **48** conditions passed both the shared-point-report verification and the universal bound. The [archive](certificates.zip) records candidate mixtures, common readings, site-thickness intervals, nonnegative upper-certificate coefficients, solver traces and the numerical checks. The upper and lower numerical limits on the sharp volume ratio differ by a factor below 1.00000428 throughout.
* All [48 equal-count contrasts](comparisons.csv) separated. All [249 nested comparisons](nested.csv) separated in the required direction. The [four axisymmetric controls](isotropic.csv) agree with the twelve-circle full-mean calculations within overlapping brackets.
* The 48 searches and first checks used 53.62 CPU seconds and 118 logged solver rounds. The two continuum inequalities per case required 33,244 tested rate segments in total. The verification uses outward integer and rational enclosures. It remains subject to implementation error and makes no inference about real-world survey accuracy.

## Reproduce

[Registration](https://github.com/siyulai21/tephra-fallout-isopachs/tree/d7681b9e525fdb0b21875f5d29ad1aa64e907f98) · [Arithmetic](../../../../../../benchmarks/wrapped_angular/calibration_bearings.py) · [Search](../../../../../../benchmarks/wrapped_angular/calibration_ring_search.py) · [Replay driver](../../../../../../benchmarks/wrapped_angular/calibration_bearings_driver.py) · [Source and archive checksums](receipt.json)

From the repository root, the first command replays the full archive with only Python's standard library. The remaining commands use the [tested environment](../../../../../../requirements-tested.txt) to repeat the proposal search and plots in scratch. Reuse a matching work directory to resume complete cases after an interruption.

~~~sh
python -S -m benchmarks.wrapped_angular.calibration_bearings_driver --verify
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run="$PWD/results/calibration/bearings-replay"
python -m benchmarks.wrapped_angular.calibration_bearings_driver --work "$run/records"
python -S -m benchmarks.wrapped_angular.calibration_bearings_driver \
  --output "$run/release" --bundle "$run/records"
python -S -m benchmarks.wrapped_angular.calibration_bearings_driver --output "$run/release" --verify
python -m benchmarks.wrapped_angular.calibration_bearings_plot --output "$run/release"
~~~
