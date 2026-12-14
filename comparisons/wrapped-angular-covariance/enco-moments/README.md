# How often can an entire field exceed a large volume?

[Design and inequalities](design.md) · [Sector lower bounds](lower.csv) · [Disk comparisons](comparison.csv) · [Every moment order](orders.csv) · [Implementation](../../../benchmarks/wrapped_angular/enco_moments.py)

**At Enco, either transport revision reduces the probability of exceeding 10,000 km³. The effect at 100 km³ remains unresolved.** Under the original model the probability above 100 km³ is at least 4.38%, so the 97.5th percentile of whole-field volume exceeds 100 km³. Both revised models have a 97.5th percentile at or below 10,000 km³. These statements concern a model conditioned on a historical survey. They do not establish how much material the eruption deposited.

![Lower and upper mathematical bounds on whole-field exceedance probability for Enco and Pirehueico](bounds.png)

Each component of the original discrete prior enters these calculations. Both surveys keep their reported minimum at the specified endpoint. Enco has a point-valued likelihood. Pirehueico also has three intervals, whose latent readings are integrated over their joint event. The bounds precede both component screens and any posterior sampling. They apply to the volume of one spatially coherent field integrated over the whole Earth. The integral of a pointwise quartile map answers a different question.

## Which probabilities can be ordered?

The tables round lower values down and upper values up. A pair gives a mathematical enclosure. An original-model entry gives only a lower bound. The revised ceilings use 2,048 cells over the Earth. The largest threshold is the volume of a sphere with the area of the WGS84 ellipsoid, approximately $1.08321\times10^{12}$ km³. It tests the extrapolation of the equations far beyond any physically meaningful deposit size.

| Enco threshold | Original lower | Planar normalization | Tapered advection |
|---|---:|---:|---:|
| 100 km³ | 0.04382 | 0.009974 – 0.2196 | 0.0005644 – 0.1922 |
| 10,000 km³ | 0.01878 | 0.0006702 – 0.01391 | 0.00001399 – 0.003548 |
| 1,000,000 km³ | 0.01360 | $3.055\times10^{-5}$ – $8.033\times10^{-4}$ | $7.925\times10^{-8}$ – $5.149\times10^{-5}$ |
| Earth volume | 0.002413 | $8.528\times10^{-12}$ – $3.526\times10^{-9}$ | $3.564\times10^{-20}$ – $5.034\times10^{-13}$ |

At 10,000 and 1,000,000 km³ both revised upper bounds lie below the original lower bound. The two revised enclosures still overlap each other. At Earth volume all three separate. Even the largest compatible tapered probability is below the normalized lower bound. At 100 km³ each revised enclosure straddles 0.025 and also overlaps the original range. Those overlaps cannot establish equality or a direction of change.

| Pirehueico threshold | Original lower | Planar normalization | Tapered advection |
|---|---:|---:|---:|
| 100 km³ | 0.009811 | 0.004658 – 0.3428 | 0.002111 – 0.3382 |
| 10,000 km³ | $9.075\times10^{-4}$ | $1.151\times10^{-4}$ – 0.007491 | $9.678\times10^{-6}$ – 0.005976 |
| 1,000,000 km³ | $7.523\times10^{-5}$ | $6.628\times10^{-6}$ – $2.195\times10^{-4}$ | $7.208\times10^{-9}$ – $4.411\times10^{-5}$ |
| Earth volume | $1.087\times10^{-8}$ | $1.456\times10^{-13}$ – $7.282\times10^{-10}$ | $2.685\times10^{-20}$ – $4.531\times10^{-13}$ |

At Pirehueico the tapered probability is smaller than the original at 1,000,000 km³. Both revised probabilities are smaller than the original at Earth volume. The revised enclosures overlap each other at all four thresholds. At 100 and 10,000 km³ none of the three models can be ordered from these bounds. Both revised 97.5th percentiles are at most 10,000 km³. The original lower bound at 100 km³ is too small to locate that percentile.

For a strict exceedance $\Pr(V>t)>0.025$ implies the 97.5th percentile exceeds $t$. An upper bound at or below 0.025 establishes that this percentile is at most $t$. A lower bound below 0.025 alone is inconclusive. These calculations use no finite draw count. They leave the [archived Monte Carlo results](../enco-tail/README.md) unchanged.

### A retrospective implication for Enco after screening

The [previous component accounting](../enco-tail/enco-screen.csv) gives less than 0.000054 omitted posterior probability for each Enco transport **after both filters**. The first screen keeps a descending prefix covering at least 0.99999 of the point-likelihood mass. The second removes entries with weight at most $10^{-8}$ after normalizing that prefix. The bound here uses their combined loss. No latent observation sampling follows in this point-only case. For an event with full probability between $L$ and $U$, retaining a subset of mass $1-\delta$ and exactly renormalizing the same component laws implies

$$
\frac{\max(0,L-\delta)}{1-\delta}
\ \le\ \Pr(V>t\mid\text{retained})\
\le\ \min\left(1,\frac{U}{1-\delta}\right).
$$

Indeed the omitted components can contribute at most $\delta$ to the full event probability. At 10,000 km³ the original retained lower bound still exceeds 0.01873. The normalized and tapered upper bounds are below 0.01391 and 0.003549. The original-versus-revised ordering survives at the two larger thresholds as well. At Earth volume, however, the normalized full lower probability is far smaller than the omitted mass. This argument leaves the two revised retained probabilities unordered.

This is a consequence of the full-model result and the earlier point-likelihood weights. It concerns idealized screening alone. It provides no bound on the error from sampling, changing the likelihood, integrating on a finite Earth grid or omitting a small probability when calculating an unbounded expectation.

## What tightens the bounds?

The [whole-disk calculation](../enco-envelope/README.md) bounds expected volume. Applied after summing all component expectations, Markov’s inequality can give a probability ceiling of one. A rare component may have an enormous expected volume but can contribute at most its posterior probability. The first improvement caps the joint exceedance contribution of each component by its own event probability ceiling. The second uses Minkowski’s integral inequality and Markov’s inequality at orders 1, 1.5, 2, 3, 4, 6 and 8. The most informative order can differ by threshold and component.

| Enco transport and threshold | Global first moment | First moment with component caps | Best common order with caps | Best order per component |
|---|---:|---:|---:|---:|
| Normalized, 100 km³ | 1 | 0.2310 | 0.2310 | 0.2196 |
| Normalized, 10,000 km³ | 1 | 0.01443 | 0.01443 | 0.01391 |
| Tapered, 10,000 km³ | 0.006273 | 0.003928 | 0.003928 | 0.003548 |
| Normalized, Earth volume | $1.384\times10^{-8}$ | $7.493\times10^{-9}$ | $3.642\times10^{-9}$ | $3.526\times10^{-9}$ |
| Tapered, Earth volume | $5.791\times10^{-11}$ | $5.791\times10^{-11}$ | $7.038\times10^{-13}$ | $5.034\times10^{-13}$ |

At Enco the caps alone suffice to order the original and normalized probabilities at 10,000 km³. At Earth volume the tapered first moment remains inconclusive against the normalized lower bound even after capping. Higher orders resolve that comparison. At 100 km³ the first-moment caps help substantially, but none of these orders controls the upper tail tightly enough to distinguish the revisions.

For the lower bound, the area mean of log thickness on a sector is Gaussian conditional on the shape, covariance and exact readings. Jensen’s inequality gives a whole-volume lower contribution. Each component uses the best of 32 sectors for each threshold separately. Adding sector probabilities would require accounting for overlap of the exceedance events, even for disjoint geographic areas. The [sector table](lower.csv) keeps the original 24-sector control separately. At Enco the new covariance contraction inequality increases the original 24-sector log floors over the [previous row-sum treatment](../continuous-volume/full.csv) by at most 0.000349 in the nine comparable calculations. The extra eight sectors improve the Enco log floors by less than 0.0008.

**Strict ties.** The [frozen design](design.md#lower-bound-including-intervals) specifies the larger standard deviation when the lower bound $b$ on the log margin is nonnegative. At $b=0$ this needs a qualification. If the smallest admissible standard deviation is zero, a constant at equality is possible and the lower probability of a *strict* exceedance is zero. Every positive deviation gives probability one half at equality. The implementation uses the smaller deviation for $b\le0$ and the larger for $b>0$, with the strict indicator for a constant. The [test for this boundary](../../../tests/test_enco_moments.py) includes zero, positive and uncertain deviations. The precomparison design is preserved.

## Checks and limitations

- Each model used all 225,792 components, as well as the historical vent, observation sequence and input hashes. The regularized underlying observation likelihood, local directional support and shape priors follow the [event protocol](../enco-censored/design.md). The bounds assume the fitted covariance and reported constraints. They cannot establish geological independence of the field reports.
- The two complete meshes have 512 and 2,048 cells. Their exact area includes the unsurveyed centre and antipodal rim. Every global first-moment ratio reproduced the [independent expectation ceiling](../enco-envelope/ceilings.csv) to within $10^{-8}$ on the log scale. All orders were checked for nonincreasing upper bounds on subdivision. The meshes are bounds on each integral. Their difference is not a quadrature error estimate.
- The [analytic control](analytic.csv) and [joint moments](analytic-moments.csv) use an isotropic 100 cm transport kernel with known unperturbed volume 0.86998 km³ and a shared random log amplitude chosen to give median volume 100 km³. All 48 probability checks and 56 moment checks enclosed the independent controls. The two revised kernels agree exactly on this geometry. With no event the exact exceedance probability at 100 km³ is 0.5. The sector lower bound is only about 0.0193 and the disk upper bound is one. This deliberately diffuse case shows how loose the inequalities can be near the centre of the distribution. The [control code](../../../benchmarks/wrapped_angular/enco_oracle.py) integrates the one-interval case by 32- and 64-point positive Gaussian quadrature and separately evaluates the closed-form tilted moments.
- An additional [independent review check](../../../tests/test_enco_moments.py) conditioned on two correlated interval readings by a Schur complement and integrated directly in their original coordinates. For nine perturbations of the basis, three components, three volume thresholds and seven moment orders, the $32^2$ and $64^2$ Gauss–Legendre calculations agreed within $2.2\times10^{-14}$ on the log scale. Each event probability, joint exceedance probability and joint moment satisfied the corresponding inequalities. This check was added after the historical comparison.
- The [numerical tests](../../../tests/test_enco_moments.py) include perturbed basis corners, coincident readings, noninteger orders, singular limits, degenerate equality and tiny tail probabilities. A first synthetic decimal interval ending at −0.1 exposed an outward-rounded box edge at −0.09999999999999998. The check stopped before returning a bound. The shared box routine now shortens only an escaped width by one floating-point step towards zero. It rechecks both edges and rejects collapse. Observation endpoints remain unchanged.
- To avoid evaluating subnormal exponentials, the upper sums replace a scaled cell log below −700 by −700 after subtracting the largest cell log. This increases each sum by at most $2047\exp(-700)$ times the largest summand on the finer disk. The calculation keeps all component log weights. The inequalities precede floating-point rounding. These checks do not constitute certified interval arithmetic.

## Reproduce

Use the [frozen evidence and single-thread environment](../enco-tail/reproduce.md#restore-the-frozen-evidence) from a checkout containing the comparison code. Run from the repository root.

~~~sh
python -m pytest -q tests/test_enco_moments.py tests/test_enco_moment_study.py
python -m benchmarks.wrapped_angular.enco_oracle --output "$out/moments"
python -m benchmarks.wrapped_angular.enco_moments --root "$old" --output "$out/moments"
python -m benchmarks.wrapped_angular.enco_probability_plot \
  --tables "$out/moments" --output "$out/moments/bounds.png"
~~~

The historical calculations took about 431 CPU seconds in the sector and disk routines, including 96.9 and 106.8 CPU seconds for the two fine meshes at Pirehueico. The separate analytic controls took about 5 CPU seconds including startup. Wall time depends on concurrent work. To reproduce a single historical panel, add a case and mode to the third command and use a fresh output directory. The figure requires all six survey and transport combinations.
