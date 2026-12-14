# When is finding ash more informative than measuring it?

**The answer changes when the competing deposit can change its overall thickness.** If the two shapes and their amplitudes are known, detection alone supplies 53–66% of the information in the outer 24 stations. If the rival shape can rescale, detection alone still supplies most in one layout, but the measured depths add more in the other two. With all 96 stations and one adjustable scale, detection supplies only 22–29%.

[Design and equations](PLAN.md) · [Parent experiment](../README.md) · [Exact log fields](../fields.csv) · [Replay](#replay)

![Expected log likelihood ratios. The middle panel shows how much an alternative scale can reduce the information in the outer survey. The right panel shows the gain when the same scale must also fit the inner stations.](information.svg)

## How to read the experiment

A field survey has 72 inner and 24 outer stations. Each has independent normal reading error with standard deviation 0.4 in natural log cm. We know every station was visited. A reading below 2 mm is recorded as a limit. Compare a 50 km³ shape (truth 0) with a broader 121.31 km³ shape (truth 1) on three fixed layouts. The two directions matter because a detection gives a depth only under one branch of the observation rule.

Each bar is the expected log likelihood ratio in favour of the true field, in nats. Greater separation means more evidence on average. It is neither a probability of choosing correctly nor a posterior probability. We use the distributions directly. The earlier [error-rate experiment](../README.md) also varied the prior and generated noisy reports.

1. **Detection** ($B$) retains one bit per station, recording which side of the limit the reading occupies.
2. **Reported** ($R$) retains that bit and the value above the limit. At fixed scale, $R-B$ is the expected extra information from detected depths. It includes the probability of detecting ash.
3. **Exact** ($E$) also retains readings below the limit and still includes noise. $E-R$ is the cost of replacing those readings with limits.

## Outer stations, fixed scale

| Layout | Truth | Detection | Added depth | Lost below 2 mm | Detection share of reported | Outer share of all reported |
|---|---|---:|---:|---:|---:|---:|
| 72437 | Small | 0.733 | 0.440 | 0.938 | 62.5% | 98.1% |
| 72437 | Broad | 0.748 | 0.547 | 0.816 | 57.8% | 98.3% |
| 191411 | Small | 0.665 | 0.346 | 0.820 | 65.8% | 97.6% |
| 191411 | Broad | 0.673 | 0.445 | 0.714 | 60.2% | 97.7% |
| 333667 | Small | 0.462 | 0.352 | 0.608 | 56.8% | 96.8% |
| 333667 | Broad | 0.462 | 0.415 | 0.545 | 52.7% | 97.0% |

The smallest margin of $B$ over $R-B$ is about 0.047 nats, well above the registered $10^{-8}$ criterion. Yet the reported data keep only 55–62% of the outer information available with exact noisy readings. These six contrasts describe three layouts of two deliberately similar fields. They are dependent, with no sampling interval over eruptions. [All 576 station directions](stations.csv) · [Eight rings separately](rings.csv) · [Inner, outer and combined results](coverage.csv)

## What the inner stations do

Allow a common multiplier on the rival field while keeping the truth fixed. Find the rival scale minimizing expected loss separately for each experiment. The increment now compares two minima. It includes both the detected-depth information at the reported optimum and the cost of moving away from the best fit to the binary indicators. These two terms are `conditional` and `refit` in the [results](profiled.csv).

| Layout | Truth | Outer detection share | Outer reported | Inner reported | Joint reported | Gain from requiring one scale |
|---|---|---:|---:|---:|---:|---:|
| 72437 | Small | 58.4% | 0.107 | 0.019 | 0.964 | 0.838 |
| 72437 | Broad | 51.5% | 0.121 | 0.020 | 1.059 | 0.919 |
| 191411 | Small | 43.5% | 0.194 | 0.022 | 0.848 | 0.633 |
| 191411 | Broad | 39.6% | 0.213 | 0.023 | 0.933 | 0.697 |
| 333667 | Small | 38.7% | 0.125 | 0.023 | 0.675 | 0.527 |
| 333667 | Broad | 34.9% | 0.134 | 0.024 | 0.724 | 0.566 |

For example, take layout 72437 with the smaller truth. The best rival log multiplier for the reported data is about −0.155 outside and −0.004 inside. The joint best choice is −0.030. It cannot achieve both separate fits. Across the six comparisons, 74.6–86.9% of the joint minimum is this **difference between a shared scale and two separately adjustable scales**. It measures the cost to the alternative of fitting both regions at once. It is not an allocation of information to the inner sites. [All 54 optimizations](shifts.csv) · [Shared-scale differences](common.csv)

An unidentified gap in a field notebook is not a non-detection. Survey effort, site selection, correlated preservation and different limits across sites could all change this calculation. Before relying on the detection share in a field study, identify which sites were searched and what would have been recorded there. No model, prior, or field observation changes here.

## Replay

The [registered design](https://github.com/siyulai21/tephra-fallout-isopachs/commit/ce1cc45728986c7d1a9caacc62aa32aa16689930) and [initial analysis and independent integration](https://github.com/siyulai21/tephra-fallout-isopachs/commit/cdeb6ab44dcd791c0919ecc7d066401ddfec2abf) preceded the field-table calculation. From the project root the first two commands need only Python. Use the [tested dependencies](../../../../../../requirements-tested.txt) for the other two.

```sh
python -IS benchmarks/wrapped_angular/volume_detection.py
python -IS benchmarks/wrapped_angular/volume_detection_figure.py
python -m benchmarks.wrapped_angular.volume_detection_direct --order 192
python -m pytest -q tests/test_volume_detection.py tests/test_volume_detection_archive.py
```

* The [closed form](../../../../../../benchmarks/wrapped_angular/volume_detection.py) checks field identities and all six tables. It reports differences from printed numbers and checks totals and ordering. The largest absolute residual derivative at a fitted shift is below $7\times10^{-16}$. One subtraction at site index 29 left a negative loss of about $-2.65\times10^{-23}$ nats. This is floating-point cancellation. We retain the sign. The mathematical loss is nonnegative.
* The [other implementation](../../../../../../benchmarks/wrapped_angular/volume_detection_direct.py) integrates both branches over standard normal scores between −32 and 32, split at the limit. It uses bounded scalar minimization in place of derivative bisection. At orders 128 and 192, the largest discrepancies over 1,728 comparisons and 54 optimizations were below $8.1\times10^{-14}$ nats at stations, $7.86\times10^{-13}$ for sums and $5.11\times10^{-13}$ at minima. Both routes share the signed fields and assumed noise model.
* Before the field calculation a manufactured test failed. It assumed opposite rival shifts at the threshold cancelled in all three experiments. Reporting only above the cutoff breaks that symmetry. With the true mean at threshold and the two rival means one standard deviation to either side, the reported-loss derivative at zero is $(\lambda(1)+\lambda(-1))/2-2\phi(0)>0$ in the notation of the [design](PLAN.md). The minimizer is about −0.06873 standard deviations. The [test](../../../../../../tests/test_volume_detection.py) was corrected before the comparison. The formulas were unchanged.
