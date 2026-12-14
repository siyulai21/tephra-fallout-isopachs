# Do the distal forecasts miss high across different surveys?

**Among measured beds, readings above the forecast interval outnumber readings below it even when every named source group receives equal weight.** The difference is 11.67 percentage points. It stays positive when we omit any one group. Counting every report, including upper limits and intervals, gives a much less certain answer. Even then, at least 9.77% exceed the high endpoint under all tested single-group omissions, compared with a nominal 2.5%.

We used the [original 29 eruption surveys](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). A test bed is distal here if its WGS84 geodesic radius exceeds that of **every retained training station in its geographic fold**. This is a subset of the geographic holdouts, distinct from holding out the outer quarter of each survey. Predictions are for reported beds. Local effects, reporting and preservation matter.

The [previous study](../extrapolation/) established 55 high misses and four low misses among 267 such measurements. Three surveys contributed 40 of the 55. We knew those findings when we [specified the follow-up](PLAN.md). This analysis changes the weights, admission of bounded reports and location matching. It keeps each original forecast fixed.

![Imbalance across the 22 source groups with measurements. The largest positive value is for the Campanian Ignimbrite. Including bounded reports makes the direction less certain, particularly under broader grouping.](imbalance.png)

## One survey can have many readings

A high miss means the reading exceeds its nominal upper 97.5th percentile. A low miss falls below the 2.5th percentile. **Imbalance** is the high-miss percentage minus the low-miss percentage. A positive value can arise even if the upper tail is calibrated, so the table shows both tails. The log ratio is the natural logarithm of the forecast bed median divided by the measurement. Negative values mean the forecast was too thin on average in log units.

| Equal weighting by | Units | High (%) | Low (%) | Imbalance (points) | After one group omission (points) | Mean log ratio |
|---|---:|---:|---:|---:|---:|---:|
| Row | 267 | 20.60 | 1.50 | 19.10 | 12.60 to 21.79 | −1.124 |
| Survey | 27 | 16.63 | 3.80 | 12.83 | 9.66 to 15.25 | −0.971 |
| Named group | 22 | 16.33 | 4.66 | 11.67 | 7.69 to 14.60 | −1.023 |
| Broader group | 18 | 13.13 | 5.70 | 7.43 | 4.73 to 10.81 | −0.854 |

Within each survey we average readings equally in each eligible fold, then average folds equally. Each survey with a distal measurement has only one eligible fold. Named groups combine the four Mocho-Choshuenco surveys and the three Sakurajima surveys, with equal weight per represented survey. The [broader grouping](systems.csv) also joins any groups connected by a shared [one-metre location](../overlap/) anywhere in the full data, and joins Aira-Osumi with Sakurajima as a regional sensitivity. The first three rows omit one named group at a time and the fourth omits one broader group. Omission affects averaging only.

Of 22 named groups with distal measurements, ten have a positive imbalance, ten have zero and two have a negative imbalance. The two negative results are at Pinatubo layer C and the Youngest Toba Tuff, with only two and four distal measurements respectively. At least five named groups or three broader groups must be removed in a suitably selected combination to make the corresponding equal-group imbalance nonpositive. This calculation [drops the largest contributions first](PLAN.md#primary-and-sensitivity-summaries). It measures concentration. Shared localities, survey campaigns and interpretation mean that even the broader groups need not be independent replicates.

## What if we include every report?

There are 377 distal reports in all. Suppose each minimum truly bounds a bed reading from below, each upper limit bounds one from above and each interval contains one. Hold training and forecast laws fixed. The minimum imbalance uses every lowest admissible reading and the maximum uses every highest. These limits are sharp with separate rowwise choices. Neither missingness probabilities nor a random distribution of values within intervals are required.

| Report | Rows | High misses | Low misses | High minus low, as counts |
|---|---:|---:|---:|---:|
| Measurement | 267 | 55 | 4 | 51 |
| Minimum fitted as a point | 23 | 9 to 23 | 0 | 9 to 23 |
| Upper limit | 52 | 0 to 19 | 0 to 52 | −52 to 19 |
| Interval | 35 | 2 to 5 | 2 to 3 | −1 to 3 |
| All reports | 377 | 66 to 102 | 6 to 59 | 7 to 96 |

Nine reported minima already exceed the high endpoint. Under the stated assumption completing them can only preserve that miss. Nineteen upper **thresholds** exceed their high endpoint, but the corresponding beds need not. A documented non-detection could even correspond to zero, which has the same tail code as the lower limit of positive readings in this model.

| Reports included | Equal rows | Equal surveys | Equal named groups | Equal broader groups |
|---|---:|---:|---:|---:|
| Measurements and minima | 20.69 to 25.52 | 13.85 to 19.96 | 13.05 to 20.07 | 9.11 to 16.96 |
| All reports | 1.86 to 25.46 | 3.37 to 23.06 | 0.68 to 23.86 | −2.68 to 21.35 |

Entries are imbalance ranges in percentage points. The reporting extension changes the denominators and the weights. All 29 surveys, 24 named groups and 20 broader groups contribute to the final row. For the all-report analysis the direction can depend on the unknown readings after seven of the 24 named-group omissions. Omitting the Campanian Ignimbrite allows a difference as low as −3.07 points under named-group weighting.

**Upper misses alone are more robust.** Across the four all-report averages and every corresponding single omission, even the smallest admissible fraction above the upper endpoint exceeds 9.77%. The nominal upper-tail fraction is 2.5%. This is a descriptive comparison on a selected historical sample. No population sampling error is estimated. A reported minimum may refer to a different phase or an eroded section. A detection limit may reflect a particular search process. Those issues can invalidate the rowwise assumptions.

## Comparing sites with the same training observations

Let $R$ be the maximum training radius. Call a test bearing supported when a training observation lies within $22.5^\circ$ at a radius of at least $R/2$. We matched report class, survey, fold and this support indicator. Then we compared $1<r/R\le1.25$ minus $0.8<r/R\le1$. These bands have equal log width. Only cells with both sides represented enter. Each comparison uses the identical training set on both sides.

| Measurements matched by | Outer / inner rows | Folds | Named groups | Imbalance change (points) | After one named-group omission |
|---|---:|---:|---:|---:|---:|
| Support from any report | 74 / 78 | 18 | 15 | +11.87 | +9.15 to +13.10 |
| Support from measurements only | 73 / 77 | 17 | 15 | +11.87 | +9.15 to +13.10 |

With support from any report, mean signed log ratio changes by −0.312. All the 11.87-point difference comes from high misses. Giving the 13 corresponding broader groups equal weight instead yields +8.57 points, from +5.12 to +9.72 after one omission. Including **all** report classes in the matched comparison allows −3.31 to +33.80 points at equal named-group weight. Both eligibility and weighting change when bounded reports enter. The measurement result does not isolate a causal effect of distance. Coarse bands still allow different angular coverage, station density, erosion and sampling decisions.

The converse match is weak. Comparing unsupported and supported **distal** measurements at fixed fold and radial band leaves seven unsupported and two supported measurements, all from Neltume. Restricting support to measurements alone leaves five versus one from the same survey. Their measured imbalances differ by zero between unsupported and supported locations. The differences in mean log ratio are +0.990 and +1.426 respectively. Neither comparison has another source group for a deletion check. The available observations cannot tell us whether this bearing criterion explains the broader asymmetry.

## Checks and reuse

[Report rows](reports.csv.gz) · [Fold census](folds.csv) · [Numerical checks](checks.csv) · [Groups](systems.csv) · [Primary summaries](summaries.csv) · [Group profiles](profiles.csv.gz) · [Single omissions](omissions.csv.gz) · [Matched cells](cells.csv.gz) · [Contrasts](contrasts.csv) · [Contrast omissions](contrast-omissions.csv.gz) · [Hashes](receipt.json)

The [archived input and score definitions](PLAN.md#what-is-identified-without-choosing-the-hidden-readings) matter. An interval's lower endpoint CDF plus the exponential of its log probability gives its upper endpoint CDF. All 250 upper-limit CDFs matched their event probabilities within $7.44\times10^{-15}$. There were no reported CDF boundary ties, underflowed masses or overshoots. No forecast summary or direction changed on widening the CDF endpoints by $10^{-9}$. This numerical check does not cover model error. There were no exact geometric ties at any of the registered radial or angular cutoffs.

For an exceptionally narrow standardized interval of width $w$ and midpoint $m$, the [likelihood routine](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/src/empirical_isopach/core/likelihood.py#L6-L20) uses the midpoint density and quadratic correction if $w(1+|m|)<10^{-4}$. In exact arithmetic its absolute mass error is at most $w^5\sup|\phi^{(4)}|/1920<6.24\times10^{-24}$. Here $\phi$ is the standard Normal density. Integrating the fourth-order Taylor remainder gives the factor $1/1920$. Differentiation under the Fourier integral gives $\sup|\phi^{(4)}|\le3/\sqrt{2\pi}$ by the fourth Normal moment. Normalized mixture weights preserve this bound. It excludes floating-point roundoff and approximation of the original predictive law.

The first input check stopped at Aira fold 3, before scoring. It compared a full precision WGS84 distance with a [table printed at ten significant digits](../../../../benchmarks/wrapped_angular/calibration_blocks.py#L151) at a relative tolerance of $10^{-10}$. The separately printed [measurement table](../extrapolation/sites.csv) gives 127.25756502 km where the coarser fold table gives 127.257565 km. The implementation now requires exact agreement at the archived ten-digit format and recomputes every strict radial test using full precision. This correction changes no grouping rule or score.

The [input reconstruction](../../../../benchmarks/wrapped_angular/calibration_distal_inputs.py) uses the archived training rows for each fold. The [cross-check](../../../../benchmarks/wrapped_angular/calibration_distal_checks.py) recomputes named-group measurement scores and every single deletion by direct row weights from the earlier results. The [averages](../../../../benchmarks/wrapped_angular/calibration_distal_weights.py) and [matching rules](../../../../benchmarks/wrapped_angular/calibration_distal_support.py) use exact fractions for binary tail indicators after classifying the stored probabilities. All 116 archived geographic folds passed their numerical checks.

* Summaries and contrasts use fractions. Multiply by 100 for percentage points. $\text{imbalance}=\text{high}-\text{low}$. A zero margin uses the original values. The nonzero margin is the numerical sensitivity. A log ratio on measurements and minima combined is an upper bound under the conditional reading interpretation. Differences between two such bounds do not give bounds on log-ratio contrasts.
* For equal-weight groups, $k$ in **k_possible** is the smallest number of groups whose removal can allow a nonpositive imbalance. **k_forced** asks whether there exists a choice of that many removals that forces nonpositive imbalance for **every** admissible completion. Empty values mean no qualifying nonempty remainder, no eligible data or an inapplicable weighting. In single omissions a removal of zero means the omitted group had no eligible contribution.
* Matched cells compare target minus reference. Angular comparisons use unsupported minus supported, radial comparisons use outer minus inner. Each contributing cell has at least one report on each side, receives equal weight within its fold and stays inside its report type. For all-report contrasts this changes both eligibility and weighting relative to the measurements. Omission tables count removed matched cells or removed rows as appropriate. Empty cells and omissions with no remaining data have no score.

The [replay](../../../../benchmarks/wrapped_angular/calibration_distal_report.py) needs only the repository and Python's standard library. Regeneration uses the tested environment and the original data.

~~~sh
root="$PWD"
out="$root/comparisons/wrapped-angular-covariance/calibration/distal"
work="$root/results/calibration/distal-replay"
ref="$work/reference"
python -S -m benchmarks.wrapped_angular.calibration_distal_report --output "$out" --verify
mkdir -p "$ref"
git archive 61df518fd05b28c0ea04cea0beaa04af0586c3d4 -- \
  data/datasets.json 'data/inputs/*.csv' \
  'eruptions/*/results/wrapped-angular-covariance/partitions.json' \
  'eruptions/*/results/wrapped-angular-covariance/heldout.csv.gz' | tar -xf - -C "$ref"
python -m benchmarks.wrapped_angular.calibration_distal_report --root "$ref" --output "$work/generated"
python -S -m benchmarks.wrapped_angular.calibration_distal_report --output "$work/generated" --verify
python -m benchmarks.wrapped_angular.calibration_distal_plot --output "$work/generated"
python -m pytest -q tests/test_calibration_distal*.py
~~~
