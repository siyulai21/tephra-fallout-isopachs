# Convexity narrows the Enco volume range and separates two 95th percentiles

[Design](design.md) · [All probability bounds](decisions.csv) · [Conditional limits](caps.csv) · [Multiplier checks](prices.csv) · [What every pairing implies](COUPLINGS.md)

The original Enco model puts **between 1.99136% and 3.13550%** of its posterior probability above 10,000 km³. The previous ceiling was 3.59401%. The improvement leaves the primary question open. A ceiling below 2.5% would place the 97.5th percentile at or below this threshold. Its available bracket remains above 100 and at most one million km³.

**Later result.** [Translation and one-coordinate integration](../enco-projection/README.md) lower the upper bound to 2.17272%. The 97.5th percentile is below 10,000 km³ under that historical law. The values here retain the earlier comparison.

At 100 km³ the original and planar-normalized models now separate. The original puts at least 5.02544% above this threshold. Planar normalization puts at most 4.23480% there. Thus **the 95th percentile is above 100 km³ in the original model and at most 100 km³ under planar normalization.** This percentile consequence was identified after computing the registered threshold bounds. These are distributions under alternative model assumptions. Neither model provides a measurement of Enco's actual fallout volume.

## Results for all four thresholds

The tables give exceedance probabilities in **parts per million**. The displayed values round outwards across the nominal and adverse calculations. $P$ is the original model and $Q$ the planar-normalized model. “Earlier” refers to the preceding [conditional moment study](../enco-moment-transfer/README.md). We keep its ceiling whenever the new calculation gives a weaker one.

### Enco

| Threshold in km³ | $P$ floor | Earlier $P$ ceiling | Current $P$ ceiling | $Q$ floor | Earlier $Q$ ceiling | Current $Q$ ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 50,254.49 | 115,229.16 | 85,560.04 | 13,342.88 | 72,117.11 | 42,347.96 |
| 10,000 | 19,913.65 | 35,940.01 | 31,354.92 | 1,002.20 | 6,633.35 | 4,953.18 |
| 1,000,000 | 13,605.15 | 18,120.40 | 17,179.99 | 30.54 | 321.99 | 229.36 |
| Earth volume | 2,413.77 | 12,118.34 | 11,526.76 | 0 | 0.02 | 0.02 |

The original survival probability is higher at **each** threshold. At 100 km³ the original floor exceeds the normalized ceiling by more than 0.7906 percentage points. At 10,000 km³ it exceeds that ceiling by a factor greater than four. The earlier [sector comparison](../enco-sector-sums/README.md) already separated the models at 10,000 km³. The new ceiling completes the comparison at 100 km³. Planetary volumes expose extreme extrapolation by a mathematical model. They are physically untenable.

The following consequences use the unrounded limits and were identified after the runs. Define each percentile as the smallest volume reaching its cumulative probability.

* From the 95th through the 95.7th percentile, every original-model volume exceeds 100 km³ and is at most 10,000 km³. Every corresponding normalized percentile is at most 100 km³. For example, the original probability above 100 exceeds 0.05 while the normalized ceiling is below 0.043. The [earlier tapered model](../enco-interpolation/decisions.csv) also put its 95th percentile at most at 100 km³.
* The 99th percentile in the original model exceeds one million km³, while its normalized counterpart is at most 10,000 km³. This separation was already supported by the earlier bounds. No statement of ordering at every percentile follows.
* Subtracting an upper survival limit at the larger threshold from a lower one at the smaller threshold gives a floor on the probability between them. The original model assigns more than 1.8899% to $(100,10^4]$, more than 0.2733% to $(10^4,10^6]$ and more than 0.2078% to $(10^6,V_{\rm Earth}]$ in km³.

### Huilo

Huilo tests the extension to one upper and one finite-interval reading. The main comparison uses 256 subdivisions of the reading event. The 64-subdivision control gives the same threshold decisions. No positive lower bounds were supplied here. The reported zero floors carry no information about the actual probabilities.

| Threshold in km³ | Earlier $P$ ceiling | Current $P$ ceiling | Earlier $Q$ ceiling | Current $Q$ ceiling |
| --- | ---: | ---: | ---: | ---: |
| 100 | 9,551.88 | 9,551.88 | 9,686.87 | 9,686.87 |
| 10,000 | 50.11 | 50.11 | 51.16 | 51.16 |
| 1,000,000 | 15.88 | 15.83 | 11.13 | 11.11 |
| Earth volume | 0.43 | 0.37 | 0.02 | 0.02 |

At Huilo the new calculation gives little improvement. At 100 km³ the direct original-model ceiling is about 6.62%. Applying the external normalized-model constraint reduces this to about 1.07%. The earlier 0.956% ceiling remains stronger. At one million km³ and Earth volume, the new original-model ceilings improve slightly. All previous 97.5th-percentile decisions at both surveys remain unchanged.

## Why spatial convexity constrains volume

The calculation preserves the earlier [model, geometry and conditioning](../enco-moment-transfer/README.md). $P$ denotes the original historical crosswind-polar law, $Q$ its planar-normalized alternative. We use every one of the 225,792 native labels per survey under its own unscreened posterior mass in each model. The variable $V$ integrates coherent regional thickness across the Earth in km³. Additional bed noise does not enter that integral. The Enco likelihood uses point readings only, including the reported minimum at its stated depth. Huilo has two bounded readings. These are diagnostic posterior statements, conditional on the chosen model and historical observations. They cannot establish an eruption's physical volume.

Conditional on the exact reports and one label, the log field is affine in finitely many standard normal coordinates. Its exponential integrates to volume. Hölder's inequality makes $f=\log V$ convex. A remaining independent intercept moves the whole log field by the same amount. Let $\sigma>0$ be its standard deviation after fixing even the completed readings and all nonintercept coefficients.

Let $A$ be the convex reading event and $Z$ the Gaussian coordinates under $Q$. Take $A$ to be the entire space at Enco. Translating $Z$ by $\delta$ gives the corresponding law under $P$ before imposing $A$. For the normalized law itself use zero shift. The [registered derivation](design.md) uses

$$
F(t,v)=\Pr(f(Z+v)\le t,\ A(Z+v)).
$$

For convex Gaussian sections, Ehrhard's inequality makes $\Phi^{-1}F(t,v)$ concave in $(t,v)$. Hence the inverse $t=q(z,v)$ at probability $\Phi(z)$ is jointly convex wherever $\Phi(z)<\Pr(A(Z+v))$. One must leave the mass of the reading event in this calculation.

A [counterexample](normalization.csv) illustrates why. Take independent standard normals $X,W$, define $f=(X+W)/\sqrt2$ and impose $A=\{X\le0\}$. Then $f$ and $(W-X)/\sqrt2$ are independent standard normals, and $A$ says that the first is smaller. The conditional CDF of $f$ is the CDF of the minimum, $1-\Phi(-t)^2$. Its probit at zero is **below** the average at −1 and 1, violating concavity. Multiplying that CDF by the event mass of one half gives the joint probability used above and retains the required direction.

At the target threshold $\log T=q(z,\delta)$ the slope $\ell=q_z$ is at least $\sigma$. The gradient in the translation coordinates has norm at most $\ell$, with its intercept component equal to $\sigma$. If $c$ is the intercept component of $\delta$ and $b$ the norm of its remaining coordinates, then the gradient dot product with $\delta$ is at most $\sigma c+b\sqrt{\ell^2-\sigma^2}$. Here $c=u\sigma/4$ for the earlier [intercept tilt](../enco-overlap/README.md) of size $u$. The factor four is the intercept column in the whitened regional basis.

To use the support plane, integrate its exponential at zero translation with respect to the standard normal density up to the probit $a$ of the source reading probability. Let $x$ be an upper bound on $E_Q[V1_A\mid\mathrm{points,label}]/T$. The resulting inequality is

$$
z\ \ge\ \inf_{t\ge\sigma}
\frac{t^2/2+\log\Phi(a-t)-\sigma c-b\sqrt{t^2-\sigma^2}-\log x}{t}.
$$

This is where the integrated [first-moment upper numerator](../enco-overlap/means.csv) enters. Divide the **per-label** numerator by its point weight and $T$. The event probability enters separately. A lower source event probability suffices in $a$. Given a lower bound $z_-$ and an upper target event probability $\alpha_+$, the conditional upper survival is $1-\Phi(z_-)/\alpha_+$. Using an already event-normalized probability in the convexity argument could reverse a conclusion.

### Numerical evaluation and aggregation

* The [tangent calculation](../../../benchmarks/wrapped_angular/enco_convex_volume.py) uses a global affine minorant of the numerator at each proposed slope. Root finding proposes slopes. Every evaluated tangent is valid independently of root-finding accuracy. We lower the inferred probit by $10^{-7}$ and guard against invalid or unresolved probability differences. A closed-form check is available for zero shift and an unrestricted reading event. A search ending at slope 64 can return a weaker bound than the unlimited analytical optimum.
* In the [per-label calculation](caps.csv) we skip this particular improvement at log posterior upper masses below −40 or finite source event probits below −40. The new limit at such a label is one. Unconditional normalizers still include every native label. All preceding conditional bounds remain available. Tiny contributions below $\exp(-700)$ receive separate allowances in weighted sums. The survey and group tables check the old mass arrays, the complete reading likelihood, the intercept variance in two coordinate systems and the displacement norm.
* The normalized-model ceiling combines the new conditional bound with the earlier Gaussian-amplitude bound at that label. For $P$ we also take the minimum of its new limit and the Gaussian likelihood-ratio transfer of the normalized size. Under the shared cost constraint in the [earlier calculation](../enco-moment-transfer/design.md), a size can be clipped at the inverse transfer of the new original-model bound without reducing the permitted reward. This is a surrogate variable for optimizing the upper bound. We never use that clipped size as a probability ceiling for $Q$. The [price comparison](prices.csv) retains all four proposed multipliers including zero, adds a correction for any evaluated loss from numerical inversion and compares with the direct sum.
* Adverse inputs enlarge unnormalized log masses and moment numerators by $10^{-7}$ per endpoint, lower the independent log-amplitude standard deviation by $10^{-8}$ and enlarge nonzero-target comparison distances by $10^{-8}$. The displacement when calculating $Q$ itself stays zero. The earlier external ceilings retain their own adverse changes or at least $10^{-8}$ above nominal up to one. The new calculations add $10^{-8}$ after using enlarged inputs. Competing floors are lowered separately by $10^{-8}$ down to zero. These perturbations are numerical sensitivity checks without directed-rounding certification.

### Checks and reproduction

[Source files and hashes](sources.csv) · [Surveys](surveys.csv) · [Covariance groups](groups.csv) · [Moment and event checks](means.csv) · [Worker](../../../benchmarks/wrapped_angular/enco_convex_volume_study.py)

The [Gaussian tail checks](mills.csv) compare log CDFs and inverse Mills ratios against scaled positive integration down to a normal score of −104. The [56 affine cases](affine.csv) include known equality at a minimizing slope and an optimum at the minimum variance. The [36 two-patch cases](patches.csv) use Gaussian contributions with opposing slopes, direct and reversed integration, translated and untranslated targets, and unrestricted, one-sided and finite reading events. Sharpness in an abstract Gaussian affine family says nothing about the attainability of that exact field in a volcanic dispersal model.

The largest discrepancy in the 512 pairs of independent amplitude variance calculations was below $1.20\times10^{-14}$. The unrestricted, unshifted conditional probability controls agreed within $1.70\times10^{-11}$. Some tangent searches ended at the upper trial slope or produced a unit ceiling. At most 117,322 labels in any comparison lay beyond the search boundary. We kept the resulting weaker bounds. No event difference required the equality fallback. The upper posterior weight skipped by the new tangent calculation was below $1.43\times10^{-14}$ in every comparison, charged at a unit ceiling.

The study took 81.5 CPU seconds on one numerical thread. This includes 27.2 seconds for Enco and 46.6 seconds for Huilo after setup and controls. At Enco the extra aggregate constraint changed no direct upper bound materially. Numerical corrections for the clipped surrogate were below $7.67\times10^{-18}$. The adverse probability margin of $10^{-8}$ dominates some of the smallest results at Earth volume.

Use the same historical restoration and thread settings as the [conditional study](../enco-moment-transfer/README.md), retaining the [overlap blocks](../enco-overlap/README.md) in the previous output directory. Start with a fresh destination.

~~~sh
python -m benchmarks.wrapped_angular.enco_convex_volume_study \
  --root "$old" --previous "$out/overlap" --output "$out/convex-volume"
python -m pytest -q tests/test_enco_convex_volume.py \
  tests/test_enco_convex_volume_transfer.py tests/test_enco_convex_volume_study.py
~~~

The table arithmetic is testable directly from the public tree. Recomputing the complete Gaussian comparisons additionally requires the historical inputs and numerical checkpoints described above.
