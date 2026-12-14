# Fast marginal quartiles with a check on log thickness

[Solver study](../../../benchmarks/wrapped_angular/enco_quantile.py) · [Matched timings](timings.csv) · [Numerical regressions](../../../tests/test_enco_quantile.py)

The published maps use quantiles of a weighted Gaussian mixture in natural log centimetres. A probability error can be small while a predicted thickness is wrong by orders of magnitude. The candidate inverts the complete distribution, with a separate check on how far the solution could move in log thickness.

## Two counterexamples

1. Give equal weight to normals with means 0 and 300, and standard deviations 1 and 2. The exact median is 100 because the standardized distances to the component means must be opposite. The [archived algorithm](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/src/empirical_isopach/core/distributions.py) accepts 150 from its weighted initial value. A double-precision CDF returns exactly 0.5 at both points.
2. Give equal weight to unit normals centred at $-5.8$ and $5.8$. At zero the density is $1.98\times10^{-8}$. For the double-precision target $0.5+5\times10^{-13}$ the correct log location is about $2.529\times10^{-5}$. Returning zero would pass a probability tolerance of $10^{-12}$. An independent signed-tail root in the tests recovers the location.

These are synthetic numerical stress cases. They establish a weakness in a stopping rule. They give no evidence that any archived contour shifted by the same amount.

## Candidate iteration

Let $m(p)$ be the weighted empirical quantile of the component means at a given location, $z_p=\Phi^{-1}(p)$, $a=[m(.75)-m(.25)]/(2z_{.75})$ and $b^2$ the weighted mean of the component variances. Start the solve at

$$
x = m(p) + z_p\left(\sqrt{a^2+b^2}-a\right).
$$

This expression gives the true quantile for a continuous normal distribution of means with equal Gaussian noise. In the finite mixture this is only a starting value. An earlier experiment used a subset of components sampled at equal probability intervals as a starting approximation. It frequently needed many further iterations in outer cells. The reported candidate sorts all means once per location and shares this order across all requested probabilities. The individual component quantiles of the **complete mixture** bracket its quantile. The solve inside this bracket always evaluates the full weighted CDF $F(x)$, including normalization by the total mass. Components of zero mass can be skipped.

Use Halley's update for $F(x)-p$ where the curvature correction is modest, with Newton or bisection elsewhere. Continue working on unresolved locations as columns converge. If the CDF is nearly flat or the iterations stall, solve a scalar signed equation in log space.

### Location check

Let $\delta=10^{-9}$ log units and let $\sigma_*$ be the smallest component standard deviation, at least $10^{-8}$ by the archived variance floor. Suppose the mixture density $f$ was last evaluated at $x_0$. At every point in $[x-\delta,x+\delta]$ each standardized distance has changed by at most $h=(|x-x_0|+\delta)/\sigma_*$. All terms more than twelve standard deviations away at $x_0$ together contribute at most $\phi(12)/\sigma_*<3\times10^{-24}$ to $f(x_0)$, with $\phi$ the standard normal density. Every remaining term retains a fraction of at least $\exp(-12h-h^2/2)$ of its former density. Thus the CDF changes by at least

$$
L = \delta\,\exp(-12h-h^2/2)\max(0,f(x_0)-3\times10^{-24})
$$

between $x$ and either endpoint. In exact arithmetic, $|F(x)-p|\le L$ places the root within $\delta$ of $x$. The candidate requires an absolute CDF residual below $10^{-12}$ and adds a numerical allowance of $8\times10^{-14}$ to the residual before comparing it to $L$. For uncertain sums on shallow slopes, it can recompute the residual as a compensated sum of signed terms, with an allowance of $4\times10^{-15}$. These allowances are engineering safeguards. They do not constitute interval arithmetic or a formal proof of floating point error bounds. The benchmark independently evaluates both bracket endpoints through the public CDF.

### Signed equation for nearly flat regions

Write $z_i=(x-\mu_i)/\sigma_i$ and $S=\{i:z_i\ge0\}$. The sign of $F(x)-p$ is the sign of

$$
\left(\sum_{i\in S} w_i - p\sum_i w_i\right)
 +\sum_{i\notin S}w_i\Phi(z_i)-\sum_{i\in S}w_i\Phi(-z_i).
$$

The solver places the supplied binary weights on a common integer grid and subtracts the target using its exact binary numerator and denominator. This keeps even the constant term accurate when the component weights sum to slightly more or less than one. The positive and negative tail sums use log probabilities. Comparing the log of the positive terms to the log of the negative terms retains a sign even when every ordinary tail probability underflows. A bracketed scalar solve on this difference handles cases like the first example. The reported accuracy is limited by floating point spacing at extremely large log magnitudes.

## Matched computation

The [timing script](../../../benchmarks/wrapped_angular/enco_timing.py) reproduces the [29-case revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4) solver in the benchmark so the comparison can survive changes to the active method. Follow the [data restoration instructions](../enco-tail/reproduce.md) to set the frozen root and thread limits. Run the command from the repository root.

~~~sh
python -m pytest -q tests/test_enco_quantile.py
python -m benchmarks.wrapped_angular.enco_timing --root "$old" --output "$out/quantiles"
~~~

Use 96 locations per block, matching the published Earth integration batch size. Test locations near the vent, near the survey edge, in the middle of the outermost annulus, near the antipode and spread across the full integration grid. For each block, invert probabilities 0.25, 0.5 and 0.75 three times per solver on the same precomputed mixture. Alternate solver order, require identical answers over repeats and report median single-process CPU time. These measurements exclude posterior construction and rendering. Shared hardware, cache state, compiler and BLAS can influence timings.

Across 7,200 quartiles, all 7,200 independent endpoint checks bracketed the requested probability. The smallest margin at either endpoint was $2.88\times10^{-14}$. The largest candidate CDF residual was $9.999\times10^{-13}$ and the largest difference from the archived log thickness was $7.31\times10^{-10}$, near Enco's antipode. Every solved value repeated exactly on this system. The timings sum the block medians. They describe this workload only.

| Eruption | Components | Archived CPU s | Candidate CPU s | Speed ratio | Range across blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mocho Enco | 31,715 | 19.264 | 6.695 | 2.88 | 1.29–4.59 |
| Hudson 1991 | 8,192 | 3.104 | 1.906 | 1.63 | 0.89–2.12 |
| El Chichón 1982 | 17,302 | 6.576 | 3.981 | 1.65 | 1.03–2.27 |
| Mount St. Helens 1980 | 249 | 0.129 | 0.072 | 1.79 | 1.02–2.42 |
| Vesuvius Pollena | 9,118 | 4.507 | 2.356 | 1.91 | 0.85–2.85 |
| Combined | | 33.579 | 15.010 | 2.24 | 0.85–4.59 |

The candidate took 13% longer near the Hudson vent and 17% longer near the Pollena vent. It was faster on the other 23 blocks. The gain was largest at remote locations where widely separated component means make a weighted mean a poor initial guess. These regions can have extremely small physical thicknesses. A large speedup there says little about the adequacy of the transport model. The experiment covers existing catalogue quartiles. It does not measure total fit time or the performance of arbitrary probabilities, especially levels very close to zero or one.
