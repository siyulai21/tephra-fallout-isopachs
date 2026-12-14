# How stable are decisions based on simulated volume?

[Protocol and proof](../PROSPECTIVE.md) · [Primary score tables](../../synthetic/RESULTS.md) · [Archive verification](../../synthetic/REPLAY.md)

The nominal interval uses the 2.5th and 97.5th percentiles of two populations of simulated whole-field volumes pooled at the stopping budget. This supplement asks how much finite simulation can change the endpoints and the scores. It leaves all [original errors and decisions](../../synthetic/trials.csv) intact.

## Numerical decisions

Across 252 fitted numerical laws the original empirical intervals included the analytic total 206 times. Conditional simulation bounds resolve **190 inclusions and 29 exclusions**. In each resolved exclusion the truth is above the upper endpoint. All 33 remaining decisions are unresolved, including 16 recorded inclusions and 17 recorded misses. No numerical inversion failed. These are counts of related tests on a fixed collection of fields and surveys.

Each cell gives the observed count out of 12 and the range allowed for the underlying fitted law by the simultaneous calculation. The empirical and conditional counts need not agree in principle.

| Survey | Local direction | Normalized transport | Tapered advection |
|---|---:|---:|---:|
| Inspected | 12 [12, 12] | 12 [12, 12] | 12 [12, 12] |
| Detected | 12 [12, 12] | 12 [12, 12] | 12 [12, 12] |
| Count control | 10 [10, 12] | 10 [10, 12] | 10 [10, 12] |
| Capped | 2 [0, 3] | 1 [0, 3] | 2 [0, 3] |
| Random | 11 [11, 11] | 11 [11, 12] | 11 [11, 11] |
| Sector | 10 [10, 12] | 10 [10, 12] | 10 [10, 12] |
| Truncated | 12 [8, 12] | 12 [8, 12] | 12 [9, 12] |

The two fork-sector empirical misses per transport fall **below** the recorded interval. All six remain unresolved. They provide a reason to check lower endpoints even when a run has passed its stopping checks. The count differences between models under capping also remain unresolved.

The two populations combined had 2,048 draws on 202 fits, 8,192 on 47 and 32,768 on three. For each simulated quantile, `factor` is the larger of the reported quantile divided by its lower confidence limit and its upper confidence limit divided by the quantile. Across fits the median factors for the lower, median and upper quantiles were 1.119, 1.030 and 1.170. Maxima were 1.601, 1.103 and 1.813. These limits protect many decisions at once and can be conservative. A wide range does not demonstrate an error that large.

## Paired signs

There are 32 comparisons of means per outcome, each based on 12 matched pairs. The following are **all** the mean signs resolved by [the numerical comparison](contrasts.csv). The all-fit and converged-only subsets are identical. Values below are rounded outward for display. For coverage, the difference is in counts out of 12. All other columns show mean differences in log-scale scores or log width.

| Quantity | First minus comparator | Local direction | Normalized transport | Tapered advection |
|---|---|---:|---:|---:|
| Inclusion count | Capped − inspected | [−12, −9] | [−12, −9] | [−12, −9] |
| Inclusion count | Random − inspected | [−1, −1] | [−1, 0]¹ | [−1, −1] |
| Interval score | Capped − inspected | [6.29, 12.44] | [5.68, 12.52] | [5.55, 12.17] |
| Log width | Sector − random | [0.54, 1.65] | [0.55, 1.67] | [0.54, 1.59] |
| Coherent median error | Capped − inspected | [0.436, 0.530] | [0.433, 0.534] | [0.432, 0.533] |
| Coherent median error | Sector − random | [0.144, 0.294] | [0.142, 0.291] | [0.134, 0.267] |
| Coherent median error | Truncated − random | [0.129, 0.254] | [0.127, 0.241] | [0.133, 0.238] |

¹ The normalized random comparison includes zero and is unresolved. It appears here to keep the row complete.

None of the 14 contrasts of a transport variant with local direction separates on any of these four protected outcomes. This leaves open whether the fitted laws differ in the corresponding scores. The primary errors of the integrated median maps do not depend on these draw counts.

## Reading the tables

* [Trial limits](trials.csv) retain both strict and inclusive counts at the analytic truth and two separate cumulative probability intervals. The quantile limits come from order statistics of the same volumes. `inside` certifies that the truth lies in the central interval of the fitted volume law, conditional on the calculation’s assumptions. `below` and `above` refer to the position of the **truth** relative to that interval. `unresolved` means these tests cannot establish either decision. A failed check must remain visible as `failure`.
* [Group limits](summary.csv) aggregate the same twelve field and layout tests per transport and survey type. `covered_count` comes from the recorded empirical quantiles. The lower and upper counts bound how many of the twelve underlying central intervals contain truth, allowing the full range for each unresolved case.
* [Individual paired limits](pairs.csv) and [means of paired limits](contrasts.csv) use first condition minus comparator. A negative score difference favors the first condition for that score. The interval-width comparison describes sharpness only. Either sign on a coverage difference needs the actual counts and model context. Means use each available pair once.
* The [receipt](receipt.json) links all outputs to the exact prediction ZIP files, primary score tables, inputs and protocol. The [limits implementation](../../../../../benchmarks/wrapped_angular/calibration_simulation_limits.py) places separate bounds on each endpoint’s contribution to the interval score. The [replay driver](../../../../../benchmarks/wrapped_angular/calibration_prospective_precision.py) checks all primary values before writing these tables.

## Scope

The simultaneous 95% event covers the 252 numerical laws, five potential draw budgets per law, two truth events and three quantiles. Within one fixed budget the random component bins are independent under the specified idealization and have different distributions. Random numbers reused across runs, comparisons and budgets need no independence. The event protects the selected summaries over repetitions of the stopping procedure. Acceptance by a numerical check does not imply a separate 95% guarantee conditional on acceptance.

The laws fix the fitted posterior approximation and the integration grid. Weight screening, conditioning approximations, eigensystem error, floating-point rounding in batch operations, field discrepancy and numerical integration of the continuous surface lie outside these bounds. The primary point estimate integrates the map of pointwise medians and requires none of these simulated volumes. The absolute log error of the median of the simulated volumes is a separate exploratory target. The number of independent field and layout designs remains small, whatever the number of draws.
