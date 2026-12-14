# Vent derivatives can give a poor guide to the next kilometre

[Registered design](design.md) · [Prior variance](../enco-radial-prior/README.md) · [Historical evidence](../enco-tail/reproduce.md#restore-the-frozen-evidence)

In all 29 archived regional models, the probability of a thickness increase on at least one of 16 bearings tends to **more than 55.8%** as the radius approaches zero. At a fixed distance of 1 km, 14 of the 29 models put this probability **below 50%**. In every model the probability of exceeding **twice** the central thickness on those bearings at 1 km is less than 0.002678%.

The contrast is especially sharp for Askja 1875. Its archived model has a nonzero gradient at the origin with probability one. The probability of any increase falls below $4.870\times 10^{-23}$ by 100 m and below $1.844\times 10^{-51}$ at 1 km. The Minoan model has the same limiting probability of one and gives at least 97.95% at 1 km. All the Askja mixture weight lies at the 3 km source scale where the local dipole vanishes. All the Minoan weight lies on larger scales with a random dipole. Classifying a gradient as nonzero says little about its size or how rapidly higher-order terms dominate.

These statements describe the historical Gaussian mixtures of regional log thickness. Real deposits can have off-vent maxima. No physical thickness at the vent, crater radius, monotonicity rule or change to an eruption volume is inferred. Only Askja has any training station within 1 km, with the nearest at 0.910 km. Nine surveys have stations within 3 km and 22 within 10 km. A station count by radius gives no assurance of observations near any particular bearing.

![Limit and probability bounds for any increase and more than doubling by distance across the 29 historical surveys](contrast.png)

## How the limit and finite events differ

For a particular realization with nonzero gradient, one fixed bearing lies within 11.25° of the gradient. Its directional derivative is strictly positive. When the gradient vanishes structurally, the Hessian is a scalar times the identity, with a continuous Gaussian scalar of positive variance. Its sign applies to every direction close enough to the origin. The exceptional zero sets have probability zero. Thus by bounded convergence the probability of any increase on these rays tends to

$$
P(\text{nonzero gradient})+P(\text{strict local minimum})=1-P(\text{strict local maximum}).
$$

For any fixed factor greater than one, continuity and positive thickness give a limit of zero. The distance at which this asymptotic description becomes useful can vary with the realization.

For a given pair of radii, an increase on ray $i$ by a factor exceeding $f$ means $X_{i,\mathrm{outer}}-X_{i,\mathrm{inner}}>\log f$ in log thickness. Each difference is Gaussian within a component. If its exceedance probability is $p_i$, the union over bearings has probability between $\max_i p_i$ and $\min(1,\sum_i p_i)$. Compute these endpoints **before** averaging with component weights. This uses the shared component identity without assuming independence of rays. The lower endpoint also applies to an increase somewhere around the ring. The upper endpoint only applies to these 16 rays. No interpolation or simultaneous confidence interval is involved.

| Inner to outer distance | Surveys above 50% for any increase | Below 50% | Unresolved | Largest upper endpoint for more than doubling |
|---|---:|---:|---:|---:|
| 0 to 1 km | 8 | 14 | 7 | <0.00002678 |
| 1 to 3 km | 7 | 11 | 11 | <0.0562 |
| 3 to 10 km | 7 | 16 | 6 | <0.9766 |

For Aira Ōsumi at 3 to 10 km, the probability of more than doubling on at least one ray is between 0.68006 and 0.97653. The probability on a uniformly chosen ray is about 0.183. The nearest station is 4.181 km away. For Shikotsu 1, whose nearest station is at 9.930 km, the corresponding union bracket spans 0.23922 to 0.66869. Every other case has an upper endpoint below 0.5 there. A limit at the vent alone cannot settle these comparisons.

## Prior structure

The full original prior and its planar normalization have the same derivatives and finite contrasts. The normalization adds a component-specific spatial constant that cancels within a realization. It can still affect the fit and posterior weights. No corrected fit enters this analysis.

* In the 25 surveys with zero local support, the original and normalized priors give a 75% probability of a nonzero gradient. Tapering advection makes that probability zero. The stationary point can still be a local minimum.
* In Askja 1875, El Chichón 1982, the Minoan eruption and Sakurajima An'ei, support is positive. At the 3 km source scale the same probabilities apply. At the 12, 48 and 192 km scales all three priors give probability one due to the random local dipole. Averaging equally over scales gives 93.75% in the original and normalized priors and 75% with tapered advection.
* In still air, the quadratic coefficient of the log **median** within-field thickness ratio is negative in all 696 survey, scale and reach combinations. For the log **mean** of this ratio it is positive in 54 and negative in 642. Each of the four surveys with positive support contributes all six reaches at 48 and 192 km, and the Minoan eruption also contributes all six at 12 km. The extra term is half the variance of the directional gradient. Both [earlier contractions](../enco-radial-prior/design.md) leave that term unchanged because they preserve the gradient at zero.

## Evidence and numerical scope

[Context](context.csv) covers 3,718 training rows, 252,189 archived mixture components and 1,123 coefficient covariance groups. These are the historical 29 cases at [61df518f](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). Each saved covariance passed a Cholesky factorization. Results condition on the historical measurement convention, component screens and approximation of bounded readings. The calculation uses the analytical Gaussian mixtures directly, without refitting or drawing a finite illustration bank.

* [Local classes](local.csv) gives the conditional probabilities by source scale. The row with scale zero summarizes all scales. The 16 empty scale rows have zero mass and undefined conditional probabilities.
* [Still air](still.csv) gives coefficients of $r^2$ in the two log ratios in inverse square kilometres. The [derivation](design.md#limiting-derivatives) includes both common and extra angular dilution terms.
* [Finite contrasts](contrasts.csv.gz) contains each of ten distance pairs and three strict factors for four populations per survey. Bearings run clockwise from north in 22.5° steps. Distances are surface arcs on the authalic sphere and are converted to disk radii before basis evaluation.
* [Small probabilities](small-log.csv) is a numerical supplement prompted by underflow in the direct normal CDF. Of 3,480 contrast rows, 309 have all 16 entries rounded to zero (205 prior and 104 archived), and 4,976 ray entries are zero overall. The supplement repeats all 334 rows having any ray below $10^{-250}$, using natural logs, a Cholesky evaluation of each standard deviation and log-sum-exp aggregation. Every positive-weight component there has strictly positive contrast variance. Each reported zero is a positive probability in the mathematical model. The supplement uses the exact cancellation of the planar shift, checks Gaussian log tails against Mills bounds beyond ten standard deviations, and checks agreement with directly computed probabilities in their common numerical range.
* [Derivative checks](derivatives.csv) cover 864 synthetic panels. After Richardson extrapolation, maximum absolute errors were below $2.29\times10^{-11}$ for gradients, $3.23\times10^{-9}$ for stationary curvatures and $6.13\times10^{-11}$ for the log ratios' quadratic terms. The direct and covariance-identity contrast variances differed by at most $6.62\times10^{-14}$. The largest probability discrepancy from the planar normalization identity was below $4.91\times10^{-13}$. An initial synthetic Gaussian quadrature check requested default accuracy and returned an estimated error of $1.094\times10^{-8}$. With absolute and relative tolerances set to $10^{-13}$ the direct check passed at $10^{-12}$. These are binary floating-point checks without directed rounding.

## Reproduce

From the repository root, [restore the historical evidence](../enco-tail/reproduce.md#restore-the-frozen-evidence) under the chosen root. The survey calculation used about 64 single-thread CPU seconds, the derivative checks about 5.4 and the log replay about 40. The tests read the compact published tables and need no historical packets.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
root=results/numerics/frozen
out=results/numerics/vent
python -m benchmarks.wrapped_angular.enco_vent_check --output "$out"
python -m benchmarks.wrapped_angular.enco_vent_study --root "$root" --output "$out"
python -m benchmarks.wrapped_angular.enco_vent_log --root "$root" --output "$out"
python -m benchmarks.wrapped_angular.enco_vent_plot --input "$out" --output "$out/contrast.png"
python -m pytest -q tests/test_enco_vent.py tests/test_enco_vent_study.py
```
