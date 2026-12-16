# Simulation precision for whole-field volume quantiles

The [rank calculation](../../benchmarks/wrapped_angular/calibration_ranks.py) bounds a quantile of a **fixed numerical law** using independent draws, one per equal-probability bin, possibly with independent repetitions. It can use previously saved volumes. It measures sampling error only. Keep the reported estimate, refinement checks, spatial error, fitting uncertainty and [historical analyses](../../comparisons/wrapped-angular-covariance/calibration/monte-carlo/README.md) separate.

Suppose each of 29 fitted laws provides two independent populations of 1,024 field integrals. To cover three quantiles per law and all five possible sample budgets together at 95%, run this from the repository root.

```python
from fractions import Fraction
from benchmarks.wrapped_angular.calibration_ranks import quantile_ranks

limits = [quantile_ranks(2048, Fraction(i, 40), targets=29 * 3, budgets=5)
          for i in (1, 20, 39)]
assert limits == [(26, 82), (937, 1112), (1967, 2023)]
```

Use the **one-based** ranks in each law's sorted whole-field volumes without interpolation. For a nonnegative volume replace rank zero by zero and rank $n+1$ by infinity. For instance the lower 2.5th percentile uses array elements 25 and 81. The corresponding quantile may exist even if its finite upper limit is unavailable. Interpolated empirical percentiles can still be the reported point estimates.

## What qualifies

Within each budget let $F$ be the average CDF of $n$ independent scalars. The [regional sampler](../../src/empirical_isopach/models/wrapped_angular/field.py) jitters once per equal bin of component probability in each population. Under independent random variates, grouping by design assigns independent normal vectors conditional on selection. Returning each result to its original position preserves independence. The bin CDFs need not be identical. Their average equals the fixed mixture CDF. Condition on the fit, retained components, covariance factors and final spatial rule. Count one integral per draw. Never count its grid cells, the same field on another grid, or another factor applied to the same random vector as independent draws.

Verify those conditions for every application. An optional local source with shared random proposals may require conditioning on the proposal banks and checking the resulting pooled target. This does not control error in those banks. Unequal weights, dependent draws, changed grids or refitting can change the argument. [Scale-stratified sampling](../../comparisons/wrapped-angular-covariance/enco-tail/methods.md) uses a different construction. Count all looks that could lead to reporting, including rejected earlier budgets. The union bound allows dependence across looks, cases and probabilities. Do not pool looks, select the narrowest among separate 95% analyses or drop failed simulations.

## Can a change of factor explain the coefficients?

The [catalogue replay](../../comparisons/wrapped-angular-covariance/calibration/monte-carlo/README.md#replay-of-the-31-survey-catalogue) compares indexed draws and separately tests a small stored sample. It checks the stored strata, designs and shapes against a new draw with the original seed. The selection of a specific mixture row inside a stratum is **inferred** from the random stream. Several rows may have the same labels and different means.

In one covariance group, stack the two populations. Let $X$ be the matrix of stored coefficient rows minus their inferred means, $Z$ the regenerated standard normal rows and $C=LL^\top$ the positive definite covariance. Is there a **single** factor $A$ with $AA^\top=C$ and $X=ZA^\top$? In exact arithmetic this is equivalent to

$$
(XL^{-\top})(XL^{-\top})^\top=ZZ^\top.
$$

Indeed every such $A$ is $L$ times an orthogonal matrix. Conversely, equal row inner products define an isometry between row spans that extends to an orthogonal map on the full space. Both populations must use the same map. The [test](../../tests/test_calibration_precision.py) flips one population alone to show why separate comparisons can miss a discrepancy.

The [implementation](../../benchmarks/wrapped_angular/calibration_precision.py) uses a Cholesky solve and divides the Frobenius norm of the difference by the larger of the two norms, returning zero for two zero matrices. Small residuals establish numerical compatibility with the assumed picks and streams. They cannot identify a unique factor, validate unobserved directions or establish that a different seed used the same factor. For instance any 64 vectors in 65 dimensions leave a direction orthogonal to all of them. Reflection along that direction fixes all 64 vectors and preserves a standard normal law. A fresh vector almost surely changes. This [counterexample](../../tests/test_calibration_precision.py) is why a passing quick check cannot certify the volume draws.

## Tail argument

Use $Q=\inf\{x:F(x)\ge p\}$. Take an error allowance $\delta=\alpha/(2BT)$ for each tail with $B$ possible budgets and $T$ targets. Let $L$ be the greatest integer $0\le L\le np$ such that $\Pr[\mathrm{Bin}(n,p)<L]\le\delta$. Let $U=n+1-L(1-p)$ by reflection. If $X_{(L)}>Q$, the **inclusive** count at $Q$ is at most $L-1$ and its mean is at least $np$. If $X_{(U)}<Q$, the **strict** count there is at least $U$ and its mean is at most $np$. Each failure has probability at most $\delta$ by the comparison below and binomial monotonicity. This covers ties and atoms. It suffices to protect the fixed true quantile at each look.

For a truth value $v$ test inclusion in the interval defined by two such quantiles. If $v$ lies above or at the upper limit on the lower endpoint and below or at the lower limit on the upper endpoint, inclusion is resolved. Strict separation outside both possible endpoints resolves exclusion. Otherwise retain uncertainty. This reuses the quantile limits without extra CDF tests. A CDF evaluated on only one side of an atom can misclassify equality.

### Why the binomial comparison works

This is [Hoeffding's inequality for the Poisson binomial CDF](https://doi.org/10.1214/aoms/1177728178), also [Tang & Tang, theorem 2.1(1), p. 2](https://arxiv.org/abs/1908.10024). Here is the lower-tail proof.

For a sum of independent Bernoulli variables with mean $\mu$, fix $0\le k\le\mu-1$. Among vectors of probabilities summing to $\mu$, maximize $\Pr(S\le k)$ and break ties by minimizing the sum of squared probabilities. Compactness gives a minimizer. The endpoint means are trivial. Otherwise the homogeneous vector has positive lower tail, excluding a deterministic maximizer. With two probabilities $a,b$ varied at fixed sum and remaining count $R$, the objective is a constant plus

$$
ab\,[\Pr(R=k)-\Pr(R=k-1)].
$$

If two interior values differ, a negative coefficient favors moving apart and a nonnegative one favors averaging, using the tie rule at zero. Thus all $m$ interior values equal $q$. Suppose a boundary value $b$ remains and there are $s$ ones. For the pair $q,b$, the remaining count is $s-b+\mathrm{Bin}(m-1,q)$. The relevant index $t=k-s+b$ satisfies $0\le t\le mq$ since $s\le k$ and $\mu=s+mq$. The binomial mass at $t$ is at least that at $t-1$ by the ratio of adjacent terms. Averaging the pair again contradicts optimality. All probabilities therefore equal $\mu/n$. Complementation proves the upper-tail statement for $k\ge\mu+1$.

The margin matters. At $k=1$, probabilities $(1,1/2)$ give lower tail $1/2$, above $7/16$ for the homogeneous pair. The helper keeps the one-count guard even when a different near-mean inequality might help.

For $p=a/b$ the calculation compares integer masses $\binom{n}{i}a^i(b-a)^{n-i}$ to the integer part of $\delta b^n$. Stepping down multiplies by $i(b-a)/[(n-i+1)a]$, with exact division. This ratio decreases, so a geometric bound can certify the remaining sum early. A numerical quantile only initializes the search. [Tests](../../tests/test_calibration_ranks.py) exercise bad initial proposals, exact tail equality, miss probabilities with ties, sentinels and a large draw budget.
