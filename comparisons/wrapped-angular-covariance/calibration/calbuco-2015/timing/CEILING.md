# Can the third pulse alone explain the three limits?

**Even an unrestricted addition of ash leaves the probability of the three specified limits at most about 5.70 in a million under the frozen model.** This is an estimated ceiling on a model prediction. The chance that the third pulse affected any particular field site remains unknown.

[Field and weather evidence](README.md) · [Calculation plan](ADDITION.md) · [Earlier seven-site study](../qualifiers/withheld/README.md) · [Ratio](addition.json) · [Independent check](bivariate.json)

## A bound that does not require the time of the visit

Write $X$ for the three positive amounts in cm that the earlier observation model predicts, and $Y$ for the amounts after extra ash. Keep the training posterior fixed. Assume $Y_i \ge X_i$ at each site in every realization. The amount added may depend on the readings and may differ from site to site.

For Cz.19, Cz.n.a.1 and Cz.n.a.2 in that order, the necessary condition is

$$
\{Y_1<0.01,\ Y_2<0.01,\ Y_3>1\}
\subseteq
\{X_1<0.01,\ X_2<0.01\}.
$$

For example, adding 1.01 cm at just the last site guarantees its lower limit while preserving both upper limits. This hypothetical scenario attains the ceiling. A real plume could be far less helpful. Adding a uniform 0.01 cm to all three positive depths would make the two strict upper limits impossible.

A counterexample defines the boundary. Start at (0.012, 0.009, 0.5) cm. Loss or compaction at the first site and accumulation at the third could leave (0.009, 0.009, 1.1) cm. The final reports would then satisfy the triple even though the original pair failed. A change of measurement surface, detection process or dependence of the errors could also violate the assumption. A refit with late training sites removed would address a different question.

| Observation question | Wrapped spatial model | Control ignoring location |
|---|---:|---:|
| All three, unaltered | 3.39 × 10⁻⁹ | 7.26 × 10⁻⁵ |
| Both upper limits alone, also the ceiling for the altered triple | 5.70 × 10⁻⁶ | 1.60 × 10⁻⁴ |

The spatial ceiling is about 1,679 times the original three-site estimate. It still falls a factor of 12.7 below the **unaltered three-site control**, clearing the factor-of-two rule. Comparing ceilings to ceilings gives a factor of 28.1. The broad control absorbs real spatial variation. The targets were identified after inspecting a map and this extension followed the original scores. Neither contrast estimates the frequency of discrepancies across the whole survey or validates either model. The two low readings deserve attention even if the high reading can be entirely explained by later ash.

## Two calculations

**Contains data supplied by UKRI.** [BGS accession 114389 and terms](../sources/) · [Mingari et al. v1, CC BY 4.0 and crosswalk](../ledger/REPLAY.md). Use the same signed 205-position historical input as the earlier experiment. All seven previously selected reports stay out of training. Cz.17 remains the one upper limit among the 198 training observations, with 137 points and 60 intervals. The two added upper limits are S3 rows 21 and 22, signed input rows 18 and 19. All 205 positions still define the crosswind-polar continuation. No later ash is subtracted from the training data.

* The [likelihood ratio](../../../../../benchmarks/wrapped_angular/calbuco_addition.py) integrates the 200-row joint likelihood over the same 933 components as the 198-row denominator. It divides the two averages over eight corrected scrambled Sobol integrations at each resolution. The denominator agrees with the archived training integral. We recomputed the [omitted-component bounds](../qualifiers/withheld/SCREEN.md) for this event across all 224,859 other components. With the estimated retained integrals, the screening shift is between −0.000078 and +0.000080 log units. This check isolates screening. It does not bound simulation or model error.
* The [conditional calculation](../../../../../benchmarks/wrapped_angular/calbuco_bivariate.py) instead conditions jointly on each completed training vector, standardizes the two observation thresholds and integrates the bivariate normal distribution. It shares the field engine and training screen. For thresholds $a,b$ and correlation $r$, integrate the bivariate normal density at $(a,b)$ over correlation from zero to $r$, adding $\Phi(a)\Phi(b)$. For negative $r$, start at −1 with $\max(0,\Phi(a)+\Phi(b)-1)$ to avoid subtracting small tails. The change of variable $r=\sin(\theta)$ cancels the density's inverse square-root factor. Average with the corrected training weights and pool the scrambles by training likelihood. The [tests](../../../../../tests/test_calbuco_addition.py) check independence, the exact centered formula and one-dimensional conditional quadrature, including opposite correlations and rare tails.

| Sobol completions per scramble | Log ratio | Direct log probability | Ratio log range | Direct log range |
|---:|---:|---:|---:|---:|
| 4,096 | −12.075658 | −12.074380 | 0.000265 | 0.010681 |
| 16,384 | −12.075715 | −12.075620 | 0.000069 | 0.002623 |

The fine estimates differ by 0.000096 natural log unit or less. Both resolutions and the regional checks passed. The largest ratio calculation residual of 2.999 × 10⁻⁶ was near the 3 × 10⁻⁶ cutoff. Using 32 instead of 64 Gauss–Legendre points left the pooled results unchanged at printed precision. Matching the likelihood's small diagonal additions changed the direct log result by 1.32 × 10⁻⁸ or less.

A separate analyst received the method note and public engine without the new estimates. The linked screening note disclosed the prior seven-site counterexample. The analyst fixed seeds 41101–41108, used the direct method above and sealed a fine log estimate of −12.0756195526 before comparison. All 16 individual log estimates, both pooled results and both quadrature and diagonal checks were reproduced exactly after adapting the program. The temporary first answer has SHA-256 `05404e9c3cd8f6307655f1b95f0be3918d521b364ee7f2e7645d111914ac2ea0`. The [design](ADDITION.md) predates the two-site calculation at `dce8c2a80268ed13188de3511f3683762e2fee82`. The two sites here differ from the sites in the [unresolved assignment experiment](../qualifiers/pair/PLAN.md).

## Replay

From the full checkout with the [tested dependencies](../../../../../requirements-tested.txt), use one arithmetic thread. The numerical inputs and previous results are checked by digest. A matching Python 3.12.14 environment reproduced both files. For other numerical libraries compare fingerprints, diagnostics and log probabilities under the plan before drawing conclusions.

The initial Python 3.11 membership test failed on the training hash. Changing only pyproj 3.8.0 (PROJ 9.8.1) to pyproj 3.7.2 (PROJ 9.5.1) reproduced it. The signed file and every array except projected coordinates agreed. All 205 projected positions changed by at most 6.38 × 10⁻⁹ m. The older projection gave training SHA-256 `775ac7064668e8c98cd0e6b49ce8f35f42987a69fa0ad8f9f7203b8bba053dfb`. Membership now checks every shared row and numerical array within the installation. The ratio replay still requires the exact archived fingerprint. A regression test moves one coordinate to its adjacent floating-point value and confirms rejection.

As a sensitivity check, running only the conditional calculation with Python 3.11.18, NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.2 and pyproj 3.7.2 retained the same ordered components. Both regional checks passed. The two pooled log probabilities differed from the archived ones by less than 9 × 10⁻¹³. This result does not authorize replacing the reference inputs.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ref=comparisons/wrapped-angular-covariance/calibration/calbuco-2015/timing
fresh=$(mktemp -d)
python -m benchmarks.wrapped_angular.calbuco_addition > "$fresh/addition.json"
python -m benchmarks.wrapped_angular.calbuco_bivariate > "$fresh/bivariate.json"
cmp "$fresh/addition.json" "$ref/addition.json"
cmp "$fresh/bivariate.json" "$ref/bivariate.json"
python -m pytest -q tests/test_calbuco_addition.py tests/test_calbuco_withheld.py
~~~
