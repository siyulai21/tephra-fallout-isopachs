# Fresh simulation for the two unresolved historical decisions

The original [precision calculation](truth.csv) was inconclusive about `multi_lobe-91` under normalized transport and tapered advection. The [paired methods](paired-truth.csv) also left both unresolved. These two cases were selected **after** examining the earlier simulations. The follow-up uses new random variates independent of those simulations and conditions on this selection. The target is the posterior CDF at the frozen total volume in the [historical inputs](../../known-inputs/multi_lobe-91/identity.json) under the same fitted model and final integration rule.

Refit this survey with the [candidate engine](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8d94fc059fb97d7c1b5330801848731edc29dcab), retaining the same posterior checks as the archived study. Use the [Enco replay code](../../../../benchmarks/wrapped_angular/enco_draws.py) to reproduce both archived production populations. Require agreement of each draw to relative tolerance $10^{-7}$ before attributing a new result to this fixed posterior. Use the usual annuli including the maximum survey radius. The primary grid has 20 radial nodes and 144 angles at phase 0.25. For the first budget also report the change in estimated CDF and maximum relative volume discrepancy at 28 nodes and 192 angles, phase 0.625, using the same simulated fields. This is a descriptive check on spatial quadrature.

## Condition on every coefficient except the intercept

Use the archived order of mixture components with one independent uniform draw per equal-probability bin and two independent populations per budget. For each selected Gaussian component move the intercept to the last coordinate and apply the Cholesky factor of the permuted coefficient covariance. Require a positive definite factorization. Sample all standard normals except the last. Every grid cell has basis value 4 for the intercept. Therefore the volume given these draws is

$$
V=V_0\exp(4L_{dd} Z),\qquad Z\sim N(0,1),
$$

where $V_0$ is the quadrature volume with the intercept set to its conditional mean and $L_{dd}$ the last diagonal of the factor. If $v$ is the frozen truth, save

$$
U=\Phi\left(\frac{\log v-\log V_0}{4L_{dd}}\right).
$$

This conditional expectation of the threshold indicator is a bounded observation. Its mean over bins is the desired CDF. For comparison, also sample $Z$ independently and record the indicator. Assess variance reduction by the ratio of mean squared differences within pairs for $U$ and for these indicators. Keep the direct indicator counts as a diagnostic.

Use total budgets $N=8192,32768,131072,524288$. Each population has $m=N/2$ bins. Use fresh PCG64 streams seeded by the tuple `(829171, mode, N, population, block)`, with mode 1 for normalized transport and 2 for tapered advection, populations 0 and 1, and zero-based blocks of up to 32,768 successive bins within each population. Use a separate stream for the final comparison normal by appending 1 to the tuple. Stop each method at the first decisive budget or at the largest budget. Any computational failure or still-indeterminate decision is reported.

## Simultaneous decision rule

Use $\alpha=0.05$ across both methods, four possible looks and five one-sided inequalities per look. Set $B=\log(2\cdot4\cdot5/\alpha)$. Reuse the [binary Chernoff bound](PLAN.md) for both tails of the average of the $U$ values. It holds for independent variables in $[0,1]$ with unequal means by the secant bound $\exp(tU)\le 1-U+U\exp(t)$ and concavity of the log moment bound.

For pair $i$ compute $D_i=(U_{i1}-U_{i2})^2$. It lies in $[0,1]$, with expectation twice the bin variance. Apply the one-sided Chernoff upper bound to $\sum_i D_i$ with sample count $m$ and penalty $B$, then halve it and cap at $1/4$. This gives an upper confidence limit on average variance per draw. Use this limit in [Bennett's inequality](PAIRED.md#independent-comparison-by-variance) with budget $N$ and penalty $B$ for each tail. Intersect the two CDF intervals. Report a conflict if the intersection is empty.

An interval contained in $[0.025,0.975]$ supports inclusion in the conditional equal-tail volume interval. An interval disjoint from that range supports exclusion. Otherwise report unresolved. Do not combine these draws with the previous studies or alter the original coverage scores. These are two numerical decisions conditional on this one synthetic survey and the model and grid, with no general claim of superiority for either continuation.
