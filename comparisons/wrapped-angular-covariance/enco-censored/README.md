# How much expected volume can limited observations hide?

[Study design and equations](design.md) · [All results](bounded-surveys.csv) · [Coordinate checks](shared-positions.json) · [Hudson roundoff check](hudson-roundoff.md) · [Program](../../../benchmarks/wrapped_angular/enco_censored.py) · [Tests](../../../tests/test_enco_censored.py)

The [Enco investigation](../enco-tail/README.md) found extreme expected volumes under the archived field model. Most catalogue entries also have interval observations or upper limits. The published fitting procedure integrates their joint likelihood approximately and removes components of small probability. This calculation uses all 225,792 components and bounds the joint Gaussian likelihood without drawing from the unobserved measurements. It tests the archived model before either approximation.

**The point controls show the strongest failures.** Under the historical model a narrow downwind sector alone contributes at least $8.45\times10^{43}$ km³ to the expected integral for Enco and 1,408 km³ for Pollena. Of eight surveys with interval or upper limits, the largest lower bound is 15.67 km³ for Pirehueico. The calculation is inconclusive about the size of its upper tail. A lower bound on an expectation does not establish a lower bound on a credible interval, a typical volume or an exceedance probability.

## Original model

The event probability conditions on the point observations. It covers the joint set of bounded rows, including the two-sided intervals. The lower and upper limits are rounded outward in the table. Both volume columns are lower bounds on the same expectation in bulk km³, rounded down. The first uses a 1° sector at 800–900 km. The second adds disjoint 50 km bands at 100–1,250 km. The sector follows each component's bearing in the equal-area projection. The two columns overlap and cannot be added.

| Survey | Rows | Intervals | Upper limits | Probability of all events | Single sector | Combined bands |
|---|---:|---:|---:|---:|---:|---:|
| Mocho Pirehueico | 30 | 3 | 0 | 0.000523–0.002992 | 2.22 | 15.67 |
| Sakurajima Bunmei | 113 | 5 | 3 | 0.00000436–0.000132 | 0.000159 | 0.00116 |
| Hudson 1991 | 123 | 1 | 0 | 0.06354–0.06433 | 0.000104 | 0.00104 |
| Askja 1875 | 136 | 1 | 0 | 0.06885–0.06905 | $9.73\times10^{-16}$ | $2.03\times10^{-13}$ |
| Sakurajima Satsuma | 57 | 0 | 2 | 0.3341–0.7048 | $5.46\times10^{-7}$ | $1.91\times10^{-5}$ |
| Mocho Huilo | 37 | 1 | 1 | 0.1219–0.4793 | 0.0589 | 0.332 |
| Mocho Neltume | 63 | 3 | 0 | 0.000430–0.001731 | 0.000108 | 0.000765 |
| Sakurajima An-ei | 97 | 7 | 1 | $2.79\times10^{-9}$–$4.39\times10^{-7}$ | $5.83\times10^{-8}$ | $1.00\times10^{-6}$ |
| Enco | 42 | 0 | 0 | 1 | $2.35\times10^{43}$ | $8.45\times10^{43}$ |
| Vesuvius Pollena | 123 | 0 | 0 | 1 | 200 | 1,408 |

At Pirehueico, the largest single contribution to the combined floor is 2.99 km³, from a component with a 192 km core, 300 km reach and eccentricity 0.98. The same large core and eccentricity appeared in Enco's pathological upper tail. This resemblance motivates scrutiny of the distal field. It cannot establish the actual eruption volume. For Bunmei the lower bound is small despite the [large expected value of the archived approximation](../enco-tail/README.md#how-far-does-the-problem-extend). The bound loses information through conservative choices for the probability, the field in a small sector and the omitted variance. It cannot resolve whether approximation explains that discrepancy.

## Interpretation and checks

- The [fixed protocol](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6123989771825dfd51b4c9089cbaa4c30aa9b90f/comparisons/wrapped-angular-covariance/enco-censored/design.md) specified this cohort before calculation. These are development examples. The [archived convention](../../../docs/methods/reported-minimum-fitting.md) fits a reported lower-only minimum as its stated reading. Pollena has 86 such rows. Alternative treatments of those readings could affect conclusions.
- No two fitted rows in these ten files share exactly the same projected coordinates. This check cannot rule out repeated measurements with position uncertainty or common preservation errors. The Gaussian likelihood explicitly allows correlated local deviations and adds independent scatter to each accepted row. The results assume this model throughout.
- The complete CSV includes both experimental kernels for every survey. At Enco the ceilings for planar normalization and tapered advection are $8.89\times10^{11}$ and $1.08\times10^{11}$ km³. Both are far below the original lower bound. For the eight bounded surveys the ceilings are too large to order the models. Small floors alone cannot demonstrate improvement.
- The expectation and probability sums use log weights. In one combination 63,516 point-conditioned component weights would underflow if exponentiated individually. Retaining their logs avoids treating them as absent. The analytic inequalities hold before floating point rounding. The two point controls reproduce the earlier [single-sector calculations](../enco-tail/point-wedges.csv). Tests also check event probability inequalities against direct integration of correlated bivariate examples, including an exponential tilt.
- The [follow-up study](../enco-tilt/design.md) keeps the Gaussian variance and bounds the area-averaged log field separately by bearing. At [Pirehueico](../enco-tilt/pirehueico.md) this resolves much larger contributions than the initial 15.67 km³ lower bound.
- The [high-precision Hudson check](hudson-roundoff.md) identifies a small numerical undershoot of one component’s event ceiling. The independent Gaussian solve puts that interval more than 399 standard deviations above its conditional mean. The effect on the total event probability is negligible at the displayed precision.

## Reproduce

Restore the archive and set the thread limits as in [the point-survey study](../enco-tail/reproduce.md#restore-the-frozen-evidence). Use the same environment and run these commands from the repository root.

~~~sh
python -m pytest -q tests/test_enco_censored.py
python -m benchmarks.wrapped_angular.enco_censored --root "$old" --output "$out/box" --alternatives
~~~

Each input hash, vent and ordered fitted row list must agree with the archived report before calculation. The log bounds are natural logs. Columns describing the largest contribution identify its transport parameters. The ceiling columns apply only to the two experimental transport means with established global envelopes.
