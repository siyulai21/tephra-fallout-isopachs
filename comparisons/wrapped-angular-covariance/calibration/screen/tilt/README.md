# First selection with limits at distinct positions

The [cluster experiment](../README.md#a-cluster-of-readings-at-one-position) repeated a constraint at a single coordinate. The same direction of error also occurs when each limit has its own location. On four synthetic 96-site networks with 10–36 upper limits, the product screen reported less than 10 parts per million of probability excluded in every case. Under the joint Gaussian event likelihood all four losses exceed 10 ppm and three exceed 20 ppm.

These are first-stage probabilities under a specified model and four survey designs. The largest estimated loss is about 0.160% of probability. A large ratio to a very small target can correspond to a small absolute loss. Neither percentage measures a volume error. The calculation uses the [survey inputs](../../synthetic/inputs.npz), with no reconstruction scores or volume draws.

## Quantitative checks

The [fixed protocol](../TILT.md) uses 32,768 independent probability bins on each side of the production cutoff. The 95% ranges protect both strata and all six cases simultaneously against Monte Carlo error. The two controls use crosswind-polar, the archived fallback from local-direction. The four inspected surveys at seed 72437 use local-direction.

| Survey | Limits or intervals | Product loss (ppm) | Joint estimate (ppm) | Simultaneous range (ppm) | Above 10 ppm | Above 20 ppm |
|---|---:|---:|---:|---:|---|---|
| Huilo | 2 | 9.99825 | 9.74623 | 9.74238–9.75013 | No | No |
| Satsuma | 2 | 9.99700 | 9.99854 | 9.99651–10.00057 | Unresolved | No |
| Single | 35 | 9.96098 | 1,597.01 | 1,582.52–1,611.62 | Yes | Yes |
| Fork | 10 | 9.99655 | 37.414 | 37.007–37.826 | Yes | Yes |
| Secondary | 36 | 9.99250 | 565.852 | 560.731–571.019 | Yes | Yes |
| Diffuse | 19 | 9.97911 | 11.833 | 11.720–11.946 | Yes | No |

Both [independent bivariate calculations](../results.csv) fall within their ranges at 9.746225 and 9.998535 ppm. The latter resolves Satsuma on the lower side of the nominal cutoff, while the simulation alone does not. Across 393,216 simulated weights no ratio exceeded the accompanying bound. The largest observed ratio was 0.999999900000005 after adding $10^{-7}$ on the log scale to each envelope.

## How many components would an alternative keep?

Each survey starts from 225,792 components. The product column gives the archived ranking's actual size or its reconstruction for the synthetic case. The marginal bound column uses the [dependence-agnostic selection](../PLAN.md#numerical-and-decision-checks). The envelope column reranks by point evidence times a deterministic upper bound on joint event probability. It requires that the remaining upper bounds sum to at most 10 ppm of a simultaneous lower confidence limit on the total joint evidence. A reranking changes the identities of the selected components.

| Survey | Product | Marginal bound | Envelope | Mean ratio retained | Mean ratio omitted |
|---|---:|---:|---:|---:|---:|
| Huilo | 24,678 | 32,631 | 24,586 | 0.99990 | 0.99993 |
| Satsuma | 16,368 | 16,667 | 16,369 | 1.00000 | 1.00000 |
| Single | 912 | 13,490 | 2,787 | 0.97096 | 0.91899 |
| Fork | 1,198 | 5,278 | 1,531 | 0.94590 | 0.90492 |
| Secondary | 1,892 | 97,497 | 3,310 | 0.94808 | 0.94789 |
| Diffuse | 2,214 | 129,550 | 2,276 | 0.94579 | 0.93968 |

The last two columns describe the tightness of the corresponding importance envelopes within the *original* production strata. They are sample means of the bounded ratio $W/U$ (named `kept_acceptance` and `omitted_acceptance` in the table). Every simulated weight enters the estimate. Differences in these means are allowed. The [summary](summary.csv) stores loss as a probability, the proposal counts, limits on both ratio means and the tail immediately before and after the envelope cutoff.

All checks assume independent variates and exact deterministic computations. The analytic tangent inequality holds for the specified Gaussian law. This implementation evaluates it in binary64 with a rounding allowance and checks every sampled weight. The ranges do not cover systematic numerical error, choice of geometry, treatment of minima, model mismatch or subsequent posterior approximations. No reconstruction was changed.

## Replay

The [receipt](receipt.json) records source hashes, runtime, seed and file hashes. Each survey archive contains the original zero-based component indices and log ratios. Row 0 records retained components and row 1 records omitted components. The quick check verifies the archived draws, recomputes bounds and decisions, and compares both controls to the published bivariate calculations. For a full replay use the folders and fixed Git archives under [Reproduce](../README.md#reproduce).

```sh
python -m benchmarks.wrapped_angular.calibration_envelopes --verify --output "$pub/tilt"
(
  cd "$model" || exit 1
  export PYTHONPATH="$model:$root"
  python -m benchmarks.wrapped_angular.calibration_envelopes \
    --root "$ref" --output "$root/results/calibration/tilt-replay"
)
```

[Sampler](../../../../../benchmarks/wrapped_angular/calibration_tilt.py) · [Stratification and replay](../../../../../benchmarks/wrapped_angular/calibration_envelopes.py) · [Survey extension plan](../FIELD.md) · [All 29 surveys](../field/)
