# How much can component screening change the seven-report probability?

**The observed event and the smooth field need different checks.** In an exploratory review one omitted component outweighed the entire retained mixture for two extremely small smooth-field tails. The same component contributed almost nothing to the observed inequalities. We therefore checked all 224,859 omitted components for the observation calculation. Keep the smooth tail estimates in [the numerical record](ratio.json) only as diagnostics of the retained set.

[Study and scope](README.md) · [Calculation](../../../../../../benchmarks/wrapped_angular/calbuco_screen.py) · [Numerical results](screen.json) · [Controls](../../../../../../tests/test_calbuco_withheld.py)

## A counterexample to relying on the retained mass

The training screen kept 933 of 225,792 combinations. Its nominal mass of 0.99999008 comes from a product approximation to correlated events. Even a high posterior coverage would not establish coverage of a rare event.

A reviewer identified zero-based group 63, shape 803 after the first calculation. This group uses a 3 km scale, amplitude and power 2, log scatter 1.4 and half its variance in a local field with a 300 km scale. Reconditioning on this single component with two separate scrambles at power 14 gives a training weight near exp(−31.24) relative to the retained proposal normalizer. Multiply its weight by its conditional event probability. For the smooth field this single contribution exceeds the estimated retained sum by **9.17 log units at Cz.9 and 21.33 at Cz.19**. The changes from using the corrected retained normalizer are below 0.001 log unit. The corresponding contributions for the actual observations are more than 28 log units below the retained estimates. These are numerical comparisons for one component. They do not recover either full smooth tail.

## Bound each omitted observation likelihood

The following calculation was developed after finding the counterexample. It uses the same Gaussian model at each grid component, including the numerical diagonal additions of $10^{-9}$ on training and numerator rows and $10^{-11}$ on bounded rows in the likelihood integration. The equal prior factor common to all components cancels. Include the archive and shape weights on both sides.

Let $X$ contain the 137 exact natural log depths and the 60 readings known only within intervals. Let $x$ contain the exact readings and interval midpoints, $w_i$ the full interval widths in log cm, and $\delta$ a displacement within this box, zero at exact coordinates. At a component, $X$ has density $f$ with covariance $K$ and mean $\mu$. Write $\alpha=K^{-1}(x-\mu)$. The concavity of a Gaussian log density gives

$$
f(x+\delta)\le f(x)\exp(-\alpha^T\delta).
$$

For the remaining one-sided observations subtract each log threshold, reversing the sign for an upper limit. The desired residual vector $Z$ is componentwise positive. Use just Cz.17 for the denominator, and add the seven withheld inequalities for the numerator. Gaussian conditioning gives $Z\mid X=x+\delta$ mean $m+B\delta$ and covariance $V$.

Take any fixed vector $t\ge0$ per component. Tilting the conditional Gaussian by $t$ shifts its mean by $Vt$. Its original positive-orthant probability equals

$$
\exp\{t^T(m+B\delta)+t^TVt/2\}
\,E_{\rm tilted}[\mathbf{1}_{Z>0}\exp(-t^TZ)].
$$

To bound the expectation, integrate one coordinate conditional on the others. Its density is at most $1/(\sqrt{2\pi}s_j)$ with $s_j^2=1/(V^{-1})_{jj}$. Integrating the exponential over the positive half-line gives the cap $\min(1,1/(t_j\sqrt{2\pi}s_j))$, taking 1 at zero tilt. After marginalizing that coordinate, conditioning on fewer variables only increases the other conditional variances. The original caps therefore still apply. Multiply them to obtain $C$. No independence of the coordinates is required.

Combine the inequalities and integrate over the box. With $u_i=w_i|(-\alpha+B^Tt)_i|/2$ the component likelihood is at most

$$
f(x)\exp(t^Tm+t^TVt/2)\, C
\prod_{i\ {\rm interval}} w_i\,\frac{\sinh u_i}{u_i}.
$$

The quotient is one at zero. Near zero use $\log(\sinh u/u)\le u^2/6$, from $(2k+1)!\ge6^k k!$ term by term. Four sweeps of constrained coordinate minimization choose a nonnegative tilt for the quadratic exponent at the midpoint. Its optimality affects tightness only.

## What the check establishes

Sum the weighted bounds outside the exact ordered training support in [ratio.json](ratio.json). The omitted log masses are bounded above at about −303.56749 for training and −332.98135 for the numerator. The respective ratios to the retained **pre-correction** normalizers are below 0.000078 and 0.000341. Denote the bounds by $B_D,B_N$ on the original scale, and the true retained integrals by $D,N$. Restoring the omitted components changes the log joint probability by an amount in

$$
[-\log(1+B_D/D),\,\log(1+B_N/N)].
$$

Using the power-14 **estimated** integrals gives approximately −0.0000772 to +0.000341 natural log units. The inequality holds in exact arithmetic. These endpoints use floating-point calculations and simulated retained masses. They isolate screening and do not certify simulation error, model validity, event selection, field comparability or the latent smooth and local tails.

The [tests](../../../../../../tests/test_calbuco_withheld.py) compare the envelope to normal probabilities via Owen’s T function and one-dimensional quadrature. They include both correlation signs, a noncentral interval and conditional means that change across that interval. The [screen results](screen.json) also list the upper masses for individual observation events and the exploratory calendar subsets, always retaining the training upper limit.
