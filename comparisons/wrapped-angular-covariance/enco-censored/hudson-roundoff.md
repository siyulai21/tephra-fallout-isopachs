# Why did a computed Hudson probability exceed its upper bound?

[Joint event study](README.md) · [Original inequalities](design.md#joint-likelihood-bound) · [Stage values](hudson-roundoff.csv) · [Independent replay](../../../benchmarks/wrapped_angular/enco_roundoff.py)

A [separate screening calculation](../../../benchmarks/wrapped_angular/calibration_events.py) found a discrepancy of $1.0040822\times10^{-8}$ in **natural log probability** against the calculated event ceiling. This is a retrospective investigation of the largest observed discrepancy in that check. The comparison uses the same historical Hudson (1991) survey and tapered advection. The affected shape and covariance combination is zero-based component 17,099, group 19 and shape 341.

Hudson has one finite interval and 122 point observations. Conditional on the points, the interval is a single Gaussian event. An upper bound from the marginal probability equals the event probability in exact arithmetic. For this component the interval runs from about **399.108 to 400.183 standard deviations** above its conditional mean. A change of $10^{-11}$ in the standardized lower endpoint can therefore change the log probability by about $4\times10^{-9}$.

## What changed

The independent check holds the original binary64 coordinates, log readings, observation errors, basis entries, correlation entries and transport means fixed. It reassembles the regularized covariance and applies scalar Cholesky and triangular substitution using 58 and 76 significant decimal digits. The common reference log probability is −79,650.69221407118746. Each subsequent step introduces the indicated binary64 operation while keeping later operations in high precision. The table gives the change in log probability **from the preceding step** for each route.

| Operation | Point block then Schur complement | Joint Cholesky |
|---|---:|---:|
| Assemble the covariance | $+6.58\times10^{-11}$ | $+6.58\times10^{-11}$ |
| Calculate conditional mean and deviation | $+3.40\times10^{-9}$ | $-6.63\times10^{-9}$ |
| Standardize both interval endpoints | $+6.88\times10^{-13}$ | $+3.37\times10^{-12}$ |
| Evaluate the log interval probability | $-1.66\times10^{-11}$ | $-2.98\times10^{-11}$ |

In the first route the conditional variance is a difference of covariance terms after solving the point block. The second route reads the conditional factor from the full Cholesky decomposition after moving the bounded reading to the end. The two binary64 covariance assemblies gave the same high-precision result when solved independently. The difference arose almost entirely during **Gaussian conditioning**. The final binary64 values were −79,650.692214067734 and −79,650.692214077775. They reproduce the two reported log probabilities in the test environment.

The high-precision reference lies between those two values. Thus the floating-point joint Cholesky result undershoots the reference, even though the inequality holds for the mathematical model. A small numerical tolerance is needed when auditing long lists of component bounds. This example gives no universal guarantee on roundoff elsewhere.

## Consequences for the aggregate

One component’s weight conditional on the points is at most one. The full event probability, conditional on the points over all components, has [log lower bound](bounded-surveys.csv) greater than −2.76 for this survey and transport. The flagged component therefore contributes less than $\exp(-79647)$ of the event-conditioned probability, even using the largest of these numerical values. A last-digit error in that component cannot affect the displayed aggregate event probabilities. A probability-mass argument alone does not control an unbounded volume moment.

## Independent tail evaluation

For $x>0$ the Gaussian Mills ratio has an alternating expansion from successive integration by parts,

$$
\frac{\Phi(-x)}{\phi(x)}
=\frac1x\left(1-\frac{1}{x^2}+\frac{3}{x^4}-\frac{15}{x^6}+\cdots\right).
$$

The remainder has the sign of the first omitted term and smaller absolute value. The replay retains terms through $x^{-41}$, verifies that the first omitted term is below $10^{-66}$ of the retained sum, and evaluates the difference of the two tails in log space. A [separate test](../../../tests/test_enco_roundoff.py) compares these values with Laplace’s continued fraction. Repeating the replay at 58 and 76 decimal digits changed no log probability by $10^{-40}$ or more. This precision check isolates arithmetic after the fixed geometric inputs are supplied. It does not certify the input coordinates or the entire model to that accuracy.

## Reproduce

Use the [single-thread archive setup](../enco-tail/reproduce.md#restore-the-frozen-evidence) with the study code. Different binary64 libraries can change the direction and size of the last-digit discrepancies. Recheck the high-precision control against the same represented inputs on that system.

~~~sh
python -m benchmarks.wrapped_angular.enco_roundoff --root "$old" --output "$out/roundoff"
python -m pytest -q tests/test_enco_roundoff.py
~~~
