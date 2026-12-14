# Replicate the upper-tail pilot with bounded-weight confidence intervals

This is a fixed-size follow-up. In the [development pilot](../DESIGN.md) 25 of the 27 model-and-case comparisons exceeded the across-stream tolerance of 0.1 log units for the 97.5th percentile. All 49,152 paired disk checks passed. Estimated effective counts exceeded 7,650 per 8,192 proposals. The sensitivity appears to concern sampling of the upper tail. Neither a large effective count nor agreement between two quadratures establishes tail accuracy.

Register before obtaining any new draws. Keep all pilot estimates, warnings, checks, prior specifications and field inputs. Compare all 27 combinations again, including the two passing upper percentiles. Use the same complete contrast labels, fixed covariance settings, conditional Gaussian law, control weights and spatial integration rules. With the old pilot data alone compare code paths and test the interval logic, without reporting those intervals as if the choices had preceded the pilot.

## Fixed draws and reporting

Run four new independent streams of **16,384** draws for each of the six combinations of case and shape. Each stream starts with an independent NumPy PCG64DXSM generator initialized with the vector (20261214, 3, case index, shape index, stream index). All three indices are zero-based in the original order. Draw all label uniforms first in published order, then standard normals with one row per draw. The code may batch or rearrange computation afterwards. Preserve the signed scalar values required to recompute the same posterior CDF comparisons. Do not combine with the pilot. No early stopping, extension or change in comparison set after seeing the results.

Repeat the pooled and streamwise summaries, quadrature and effective-weight diagnostics, using the original flag definitions. Calculate each relative effective count as well. Compare all three quantiles and four tail probabilities with the pilot. For each model use the same raw draws for all priors sharing the same shape. Keep fitted controls and independent-prior results separate. Never interpret failure of a tiny sampled survival to resolve in linear arithmetic as a zero tail.

## Simultaneous simulation uncertainty

Under independent proposal draws, report conservative 95% simultaneous confidence intervals for the **numerical posterior targets** across all 27 models times the three quantiles and four thresholds, $K=189$ scalars. The intervals describe finite sampling, conditional on the exact proposal and the prescribed numerical integration function. They do not account for a discretized random generator, systematic quadrature error, empirical measurement or geological uncertainty. They are distinct from the 95% posterior volume intervals.

Let $M=(2\pi\cdot16)^{-1/2}$. For proposal draw $i$, let $W_i$ be the complete averaged weight divided by $M$, and $A_i(x)$ the weighted sum of conditional Gaussian probabilities of log volume at or below $x$, including the same component weights and divisor. For a survival, use conditional upper probabilities directly. Then $0\le A_i\le W_i\le1$ and the target probability is $p(x)=E[A_i(x)]/E[W_i]$. All 24 possible components are combined **within** a draw. For $0<q<1$ calculate

$$
E_+(q,x)=\frac1{14}\sum_{j=1}^{14}\prod_i[1+2^{-j}(A_i(x)/q-W_i)],\quad
E_-(q,x)=\frac1{14}\sum_{j=1}^{14}\prod_i[1+2^{-j}((W_i-A_i(x))/(1-q)-W_i)].
$$

At the true probability both statistics are nonnegative with expectation one by independence. The same holds at the true $q$-quantile when the probability function is the CDF and $q$ is fixed. By Markov and the union bound, simultaneous coverage is at least 0.95 by retaining scalars for which neither statistic reaches $2K/0.05$. No independence across the 189 comparisons is required.

Use log products, stable normal tails and monotone inversion. For quantiles $E_+$ increases and $E_-$ decreases with $x$. For a fixed threshold and varying $q$, $E_+$ decreases and $E_-$ increases. Return outward ends from brackets of width at most $10^{-7}$ in log volume or $10^{-8}$ in probability. Widen the probability endpoint to zero or one when a rejection boundary is closer than $10^{-12}$ to the edge. Retain unbounded intervals and numerical failures. Report whether each interval contains the pilot estimate. For the probability of exceeding 100 km³ report position relative to 0.025. For a claim comparing two such estimates using these intervals require strict non-overlap. Further exact implications based on the prior shape or continuous tail bounds must be identified independently.

## Checks

1. On a tiny discrete proposal enumerate every possible draw sequence and verify the unit-expectation identities. Check monotonicity, log products against literal products, complement symmetry, vanishing conditional scores and endpoint safety. Include a conditional distribution independent of proposal label and a nontrivial weighted normal mixture.
2. Recompute all pilot quantiles and survivals by a second implementation on the pilot scalar draws. Require agreement to $10^{-8}$ absolute (log volume or linear probability). Cross-check representative conditional calculations using one-dimensional quadrature. Verify each endpoint against the specified acceptance inequalities and preserve the successful bracketing residuals. Check fixed control evidences against exact values.
3. Reconstruct the six proposal CDFs and replay the independent uniforms from the new seeds. Report any changed sampled label or plateau. Retain the [precision protocol](../PRECISION.md), signed inputs and all source controls. No field forecast, model promotion or change to the eruption volumes is licensed by these checks.
