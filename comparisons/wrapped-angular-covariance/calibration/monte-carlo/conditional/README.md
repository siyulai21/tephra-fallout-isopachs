# Fresh simulation resolves the two threshold decisions

The historical [production replay](../../historical/production.csv) appeared to include one extra known volume under tapered advection. That single inclusion depended on Monte Carlo precision. In a [separately planned simulation](../FOLLOWUP.md), **both alternative models put less than 2.5% probability at or below the known total** for `multi_lobe-91`. The tapered equal-tail interval misses this total under the same fitted mixture and integration rule.

The frozen total is 52.4198216255 km³. The original tapered lower endpoint was 52.4011733947 km³. Production counted 825 of 32,768 draws at or below the known total, a proportion of 0.025177. The original [simultaneous probability range](../truth.csv) straddled 0.025. The [new calculation](decisions.csv) reproduces the previous model, then uses fresh independent simulation to resolve this decision.

| Continuation | Draws | Estimated CDF | Simultaneous lower | Simultaneous upper | Relative variance | Decision |
|---|---:|---:|---:|---:|---:|---|
| Normalized transport | 8,192 | 0.016987 | 0.012887 | 0.021087 | 0.384 | Below |
| Tapered advection | 8,192 | 0.024423 | 0.020050 | 0.028797 | 0.401 | Unresolved |
| Tapered advection | 32,768 | 0.023873 | 0.021970 | 0.025776 | 0.380 | Unresolved |
| Tapered advection | 131,072 | 0.024173 | 0.023284 | 0.025061 | 0.391 | Unresolved |
| Tapered advection | 524,288 | 0.024272 | 0.023852 | **0.024693** | 0.369 | Below |

The final tapered direct Chernoff range alone was 0.023503–0.025057. Resolution required the prespecified variance bound. Each simulated field gives the exact conditional probability of falling below the reference after integrating the Gaussian intercept. Relative variance compares this conditional probability with a direct indicator, averaging squared differences between independent draws within each mixture bin. At the largest budget, the conditional estimate used about 37% of the within-bin variance of the indicator. The diagnostic indicator proportion there was 0.024403.

## Scope and checks

* The ranges protect **both follow-up decisions together at 95%** across four allowed looks. Each stops at its first decisive look. New streams were independent of those used to select the two unresolved cases. These ranges and the earlier 42-decision calculation have separate error budgets. Combining them gives no automatic 95% simultaneous guarantee.
* Replaying every production draw changed it by at most $1.34\times10^{-15}$ in relative terms. At 8,192 fresh draws, changing from 20 radial nodes and 144 angles to 28 nodes and 192 angles shifted the estimated CDF by less than $2.7\times10^{-9}$ for either model. The maximum relative change in an individual volume was below $4.45\times10^{-6}$. This first-budget comparison checks numerical stability at two grids.
* The calculation conditions on the fitted regional mixtures and the final production grid. It excludes physical uncertainty, the accuracy of the likelihood approximation, omitted components and errors in the integration rule itself. The production scores stay at 10, 10 and 11 inclusions among 14 targets. The additional evidence undermines a claim of better coverage based on the difference of one.

## Reproduce

The [normalized](normalized-transport.json) and [tapered](tapered-advection.json) receipts bind the source model, reference data, random seed and conditional arrays. Each array has two populations. The entries `v0` and `sd` contain the volumes at the conditional intercept mean and the standard deviations of the remaining Gaussian log-volume contribution. The first budgets additionally store the finer-grid volumes in `refined`.

Use the [model snapshot commands](../../RUNS.md#model-snapshots) before the fresh calculation. The [driver](../../../../../benchmarks/wrapped_angular/calibration_condition.py) verifies all saved arrays without refitting when invoked with `--verify`.

```sh
python -m benchmarks.wrapped_angular.calibration_condition \
  --output comparisons/wrapped-angular-covariance/calibration/monte-carlo/conditional --verify
(
  cd "$model" || exit 1
  export PYTHONPATH="$model:$root"
  python -m benchmarks.wrapped_angular.calibration_condition --output "$work/conditional"
)
```
