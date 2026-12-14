# When 24 new sites outperform 24 repeats

**In all 180 comparisons at a 0.2 cm detection threshold, binary reports at 24 new distal sites distinguish the two specified deposits better than any repeat policy at the 72 previously visited sites.** This holds even when the repeat policy uses every earlier noisy thickness to choose the next site, sees exact values below the detection threshold, and knows both competing fields and the error law.

The comparison concerns the best probability of distinguishing two known deposits with equal prior odds. It does not rank volume estimators on unknown fields. Nor does it compare the costs of returning to field sites and extending a survey. The [previous two-point study](../README.md) gives the profiles and the link between distinguishability and volume accuracy. This study uses the same three layouts and pairs of synthetic deposits without using fit outcomes.

## How large is the difference?

Compare the 50.00 and 121.31 km³ deposits at a log standard deviation of 0.40. In the independent scenario the probability of choosing the correct deposit with equal prior odds is at most 63.0% for any allocation of the extra readings at the visited sites. The survey extension can achieve at least 69.4% from the 24 new sites alone. These are conservative statements across the three layouts. The full 96-site survey also observes the first 72 positions.

For two laws at total variation distance $d$, the best probability of a correct decision under equal odds is $(1+d)/2$. The table shows ranges of distances or bounds across the layouts. The third and fourth columns give upper bounds, first for putting every repeat at one chosen site, then for any allocation. The final column gives the lower bound from the 24 new sites using only binary indicators derived from their reports.

| Log scatter shared across visits | Initial 72 uncensored | 24 repeats at one position | 24 repeats anywhere visited | New sites alone |
|---|---:|---:|---:|---:|
| None | 0.103–0.117 | 0.240–0.260 | 0.240–0.260 | 0.389–0.450 |
| Half the variance, 3 km scale | 0.103–0.117 | 0.111–0.125 | 0.130–0.147 | 0.238–0.319 |
| Half the variance, 30 km scale | 0.090–0.106 | 0.097–0.114 | 0.109–0.130 | 0.235–0.317 |
| Half the variance, 300 km scale | 0.103–0.114 | 0.136–0.142 | 0.151–0.158 | 0.198–0.249 |

The [registered design](../REPEAT.md) also includes totals of 31.25 and 80.78 km³ against 50.00, and log standard deviations of 0.30, 0.55, 0.90 and 1.40. For each spatial dependence law, three paired totals, three layouts and five noise levels give 45 settings. The smallest positive difference between the extension lower bound and repeat upper bound at the standard threshold was 0.01004 in distance, or just over 0.5 percentage points of optimal classification accuracy. Most differences were larger.

## Sensitivity to a change in the distal threshold

Change the detection threshold on ring eight alone. All first seven rings remain at 0.2 cm. Each entry counts strict separations out of 45 under that setting. The last column gives the median of the signed distance gaps between the extension lower bound and the adaptive repeat upper bound at the primary threshold.

| Spatial effect | 0.1 cm | 0.2 cm | 0.4 cm | Median distance gap at 0.2 cm |
|---|---:|---:|---:|---:|
| Independent | 45 | 45 | 39 | 0.132 |
| Half, 3 km | 45 | 45 | 44 | 0.086 |
| Half, 30 km | 45 | 45 | 45 | 0.098 |
| Half, 300 km | 45 | 45 | 42 | 0.054 |

The ten inconclusive cases at 0.4 cm include nine comparisons with 31.25 km³ and one with 80.78 km³. The 300 km covariance accounts for three. A [separate calculation using all 96 reports](../resolution/) resolves seven in favor of the extension and leaves three open. The 540 settings are dependent mathematical comparisons. The counts are not rates of success for real surveys.

## What makes the comparison conservative?

* For repeat visits with fresh independent noise, the extra information is additive. Every extra reading can go to the location with the greatest separation in mean log thickness. When half the error persists across visits, repeated readings reduce the independent scatter but retain a common component. Simply copying a record supplies no new reading.
* For every fixed allocation the site averages retain all the signal under the assumed Gaussian law. A supporting plane bounds the largest possible squared standardized shift simultaneously for every distribution of extra visits. The [adaptive argument](../REPEAT.md#why-adaptivity-is-covered) constructs a larger Gaussian experiment by adding any unused conditional information. This avoids treating adaptive site choices as if they were fixed in advance.
* For the survey extension a binary cutoff can be set at the detection limit or the larger of that limit and the midpoint of the two known means. These tests exploit the stipulated pair of hypotheses. The lower bound never requires values hidden by a nondetection. Among the 180 primary settings the strongest lower bound came from two indicators in 84 cases, from their joint mean and covariance over all 24 new sites in 51, and from direct enumeration of the twelve final-ring indicators under independence in 45.

Under these assumptions a known pair is easier to distinguish with distal data. Different physical tails, unknown observation laws, repeated readings that refresh different fractions of their errors, location uncertainty, variable access and spatially varying detection or preservation can change the result. Even the use of the same 0.2 cm threshold at every site is a substantive assumption.

## Reproduce

All 36 geometric allocation calculations passed their independent checks. The discrepancy between the full sequence of 96 readings and the reduced site averages stayed below $1.12\times10^{-15}$ relative. Every continuous optimization completed. The largest relative gap between the continuous solution and supporting bound was below $9.7\times10^{-6}$. The proof uses a bound valid for any feasible solution, regardless of optimizer precision. The largest binary covariance discrepancies were below $2.8\times10^{-17}$ between quadrature orders and $5.6\times10^{-17}$ against independent conditional-normal integration. These are floating-point comparisons.

[Allocation bounds](allocations.csv) · [Per-position allocations](positions.csv) · [Binary tests](thresholds.csv) · [All decisions](summary.csv) · [Hashes](receipt.json)

Use the [candidate model snapshot](../../RUNS.md#model-snapshots) for the registered geometry. The [driver](../../../../../benchmarks/wrapped_angular/calibration_revisit.py) combines the [repeat allocation calculation](../../../../../benchmarks/wrapped_angular/calibration_replicates.py) with the [binary probability bounds](../../../../../benchmarks/wrapped_angular/calibration_indicators.py). Verification repeats all calculations.

```sh
(
  cd "$model" || exit 1
  export PYTHONPATH="$model:$root"
  python -m benchmarks.wrapped_angular.calibration_revisit \
    --output "$study/identifiability/replicates" --verify
  python -m benchmarks.wrapped_angular.calibration_revisit --output "$work/replicates"
)
```
