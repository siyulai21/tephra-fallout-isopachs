# Does retained screening mass bound the posterior probability omitted?

This design precedes the correlated-event calculations. It tests the first selection of discrete components in [SourceField](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/models/wrapped_angular/regional.py). The candidate set is evaluated using the joint Gaussian likelihood **before** expectation propagation, the later weight cutoff or sampling. No eruption fits, station lists or held-out scores are changed.

## Inputs and target

Use the [29-case edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4) and the [candidate-enabled numerical model](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8d94fc059fb97d7c1b5330801848731edc29dcab). Include every archived survey with exactly one or two bounded observations. Hudson and Askja each have one interval and serve as exact one-event controls. Huilo has an interval and an upper limit. Sakurajima Satsuma has two upper limits. Use local-direction throughout and repeat both two-event cases with normalized-transport and tapered-advection. Match the original local-direction mode, number selected and screening mass against each archived report.

Use natural-log centimetres, original row IDs and the surveyed coordinates. Treat every reported minimum as a point at its quoted value under the fixed project policy. An upper limit is $Y\le c$ and an interval is $l\le Y\le h$. At each of 225,792 components, let $A_j$ be its prior times the joint density of the observed point readings. A common multiplicative constant cancels. Use the production mean, coefficient basis $B$, bed correlation $R$, local fraction $f$, scatter $s$ and supplied site errors $e$. The screen's covariance of readings is

$$
K = BB^\mathsf{T}+f s^2R + \operatorname{diag}((1-f)s^2+e^2+10^{-9}).
$$

Condition the bounded coordinates on all point readings using the Gaussian conditional mean and Schur complement. Use the full conditional covariance between distinct bounded coordinates. The later proposal's extra $10^{-11}$ diagonal adjustment is outside this test. Let $p_{ij}$ be a single conditional event probability. Rank components by $A_j\prod_i p_{ij}$ as in production. Keep the smallest prefix reaching 0.99999 of this mass, subject to a minimum of 96 components. Call this set $S$. Reproduce the ranking with the production screen for the archived data.

The primary result is the actual omitted posterior probability

$$
L = \frac{\sum_{j\notin S} A_j P_j}{\sum_j A_j P_j},
$$

where $P_j$ is the **joint** event probability. Also report the change in log evidence, total variation distance between the two full normalized component distributions, and the number needed under an exact joint ranking at the same target. Compare $L$ with the nominal $10^{-5}$ and the separate published numerical check of $2\times 10^{-5}$. A value within the final quadrature change of a threshold is unresolved relative to it. Even a very small $L$ does not control expectations of unbounded quantities.

## Low-dimensional integration

For a single event use its exact normal mass. For two events, let $X$ be the interval variable if one exists, otherwise use the more restrictive upper limit in standardized coordinates. Let $Y$ be the remaining standardized upper event, with limit $b$ and conditional correlation $\rho$. Write the first event as $l\le X\le h$, allowing $l=-\infty$. If $l>0$, switch to $-X$, bounds $[-h,-l]$ and correlation $-\rho$. With $p=\Phi(h)-\Phi(l)$ after any reflection,

$$
P=p\int_0^1\Phi\left(\frac{b-\rho\Phi^{-1}((1-u)\Phi(l)+u\Phi(h))}{\sqrt{1-\rho^2}}\right)du.
$$

Use log probabilities in the tails. Apply Gauss–Legendre quadrature with $u=\sin^2[(x+1)\pi/4]$ for $x$ on $[-1,1]$. Check the highest posterior weight and the largest omitted posterior weight independently by adaptive integration in the first standardized coordinate. Check sign and limits against independent events, perfect positive dependence and the zero-threshold identity $P=1/4+\arcsin(\rho)/(2\pi)$.

## A stress test of correlated upper limits

For each of the four [analytic shapes](../DESIGN.md) use the fixed inspected survey at seed 72437. Keep the exact detections. Compare two choices of a single bounded coordinate from that survey, first the upper limit nearest the vent and then the upper limit farthest from its nearest exact detection. Use authalic chart distances and original row ID to resolve ties. Report the chosen IDs. Hold the local-direction geometry and priors fixed on these distinct coordinates.

At the chosen position study $m=1,2,4,8,16,32$ hypothetical readings, all below the same 0.2 cm threshold. This is an analytic limit for a cluster, with **one** shared location and independent measurement scatter. It adds no stations or observations to the catalogue. In a component with conditional latent variance $v$ at this coordinate and independent reading variance $d=(1-f)s^2+e^2+10^{-9}$, the standardized upper limit is $a=(c-\mu)/\sqrt{v+d}$ and $\rho=v/(v+d)$. The product screen uses $\Phi(a)^m$. Compare the joint probability at that correlation and in the limits $\rho=0$ and $\rho=1$, holding the marginal and fitted geometry fixed.

For conditional standard normals $Y_i=\sqrt{\rho} Z + \sqrt{1-\rho}\,\epsilon_i$ with independent $Z,\epsilon_i$, integrate one of the following equivalent expressions. Use the common variable at correlations up to 0.5 and the maximum of the independent noises above 0.5.

$$
P_m = \int \phi(z)\Phi\left(\frac{a-\sqrt{\rho}z}{\sqrt{1-\rho}}\right)^m dz
= \int m\phi(w)\Phi(w)^{m-1}\Phi\left(\frac{a-\sqrt{1-\rho}w}{\sqrt{\rho}}\right)dw.
$$

Use the exact single-event and endpoint limits. Truncate both Gauss–Legendre integrals at ±12 standard deviations. The excluded probability is at most $2m\Phi(-12)$. Check that the corresponding bound relative to the aggregate probability under normalized point weights is below $10^{-10}$.

As a constructed limiting check, assign a total prior of 0.01 equally to 96 components with marginal event probability 0.99 and the remaining 0.99 to one component with marginal probability 0.5. Use 32 events with correlations 0, 0.5, 0.9, 0.99 and 1. This establishes what the screening statistic alone can guarantee. Its parameters are deliberately adversarial.

## Numerical and decision checks

Double quadrature order from 64 through 2,048 until the absolute changes in log evidence and omitted mass and the total variation change in normalized joint weights are each below $10^{-7}$. Require the independent adaptive integrations in the two real event cases to agree in log probability within $10^{-5}$ for the two selected components. Retain any failures as unresolved and report the refinement history. These tolerances measure numerical stability. They are not rigorous bounds on integration error.

For a conservative comparison use the marginal bounds $U_j=\min_i p_{ij}$ and $B_j=\max(0,1-\sum_i(1-p_{ij}))$. Then $B_j\le P_j\le U_j$ for arbitrary dependence. With $U_O=\sum_{j\notin S} A_j U_j$ and $B_S=\sum_{j\in S} A_j B_j$, the loss satisfies $L\le U_O/(U_O+B_S)$ whenever the denominator is positive. If the lower bound vanishes, the check can be uninformative. Compare the cost of sorting by $A_j U_j$ and retaining at least 96 components until this bound falls to $10^{-5}$, keeping all components if necessary. Evaluate the tradeoff before recommending any change to production.
