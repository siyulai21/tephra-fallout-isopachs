# Can convex ordering bound volume tails after censored readings?

[Two-reading model](../enco-huilo/design.md) · [Rearrangement](../enco-rearrangement/design.md) · [Vertex integration](../enco-interpolation/design.md)

## Question and scope

The first Huilo comparison found a very large posterior mean despite a small archived grid estimate. Its expectation bounds imply only a loose ceiling near 100 km³. Can conditioning and label-specific limits establish that the 97.5th percentile of **continuous regional volume** is at most 100 km³? Keep Satsuma as the second two-reading comparison. This is a new development study. No archived fits, accepted rows, catalogue estimates or earlier choices change.

Use both historical inputs, packets and the exact original crosswind polar law from the two-reading design. Require the saved continuation including the sixteen angular variances, point likelihood, two residual readings, observation variances and their $10^{-9}$ addition. Keep the five historical Satsuma minima at their endpoints. Reconstruct the first prefix, weight cutoff and positive occupied labels. Repeat the packet identities, exact two-reading brackets and four nested populations from the earlier comparison. No stored completion changes a conditional target. No other transport, survey or structural correction enters.

## Scalar convex order within one label

Condition on point readings. Let $\beta$ denote the remaining Gaussian coefficients and let $A$ denote a **convex** event of the remaining jointly Gaussian readings $Y$. Write $p=P(A)$. A zero-probability event contributes zero likelihood and leaves its conditional law undefined. When $p>0$, put $X=w^\top\beta$, $m=E[X\mid A]$ and $s^2=\operatorname{Var}(X)$ **before** the event. For $Z\sim N(0,1)$ and any integrable convex $g$,

$$
E[g(X)\mid A]\le E[g(m+sZ)].
$$

At $s=0$ equality holds. Otherwise the density of $X\mid A$ divided by that of $m+sZ$ is a positive exponential of an affine function times $P(A\mid X=x)/p$. The latter factor is log-concave by Prékopa's marginal theorem, integrating a Gaussian residual on an affine slice of the convex event. A singular conditional residual can be represented using independent standard normals on its support. Thus the density difference is positive on at most one interval. Unless the laws agree, both endpoints are finite since equal mass and equal means preclude a single crossing. Subtract from $g$ the chord through those endpoints. The resulting function is nonpositive inside and nonnegative outside. Its expectation under the conditional law minus the comparison law is nonpositive. The affine part cancels.

In particular the call payoff $g(x)=(e^x-t)_+$ is convex. For any event $B$ with $q=P(B\mid A)$, minimizing $tq+E[(e^{m+sZ}-t)_+]$ over $t\ge0$ gives

$$
E[e^X\mathbf1_B\mid A]\le
\exp(m+s^2/2)\Phi\{s+\Phi^{-1}(q)\}.
$$

Use $t=\exp(m-s\Phi^{-1}(q))$ for $0<q<1$ and endpoint limits otherwise. This also holds with a deterministic $X$. Multiplication by the transported field and integration give the [rearrangement crossing](../enco-rearrangement/design.md) for $B=\{V>T\}$, with strict $qT$ inequality when $q>0$. Similarly $g(x)=\exp(kx)$ for $k\ge1$ gives the moment ceilings by Minkowski. The same comparison applies to the convex functions used for bilinear [interpolation](../enco-interpolation/design.md) since the comparison coefficient law is one Gaussian with shifted mean and unchanged covariance.

An indicator of exceedance is generally nonconvex. Neither the convex order nor a smaller moment establishes stochastic dominance. Do not pool different Gaussian labels before applying the argument or assume a Gaussian law for log integrated volume.

## Locating the conditional mean

Keep $Y\sim N(\mu,HH^\top)$ and $\beta\sim N(b,C)$ and write $\operatorname{Cov}(Y,\beta)=HD$. Put $r=E[H^{-1}(Y-\mu)\mid A]=H^\top\nabla_\mu\log p$. Then $E[\beta\mid A]=b+D^\top r$. For $A=\{l_j<Y_j<h_j,\ j=1,2\}$, let $R_j(y)$ be the marginal Gaussian density at $y$ times the conditional probability of the other reading's interval given $Y_j=y$. Translation or integration by parts gives $\partial_{\mu_j}p=R_j(l_j)-R_j(h_j)$, with an infinite endpoint contributing zero. A positive-definite observation covariance is required.

Enclose the signed derivatives divided by $p$ using the [256-interval brackets](../enco-huilo/design.md). Use log Gaussian interval masses and a stable signed difference. Independently $\|r\|\le K=\sqrt{-2\log p^-}$ by applying conditional Jensen to $\exp(r^\top H^{-1}(Y-\mu))$ and bounding its unnormalized expectation by the unconditional one. Intersect with this limit. Where two finite boundary logs differ by at most $10^{-7}$, a derivative overflows, or cancellation remains unresolved, use the unconditional box $[-K,K]^2$ for $r$ and count the fallback. Extremely small positive ratios below $\exp(-700)$ may be enclosed by $[0,\exp(-700)]$ before restoring the sign. If $p^-=0<p^+$ is genuinely unresolved, retain the label with probability ceiling one and flag it. Do not interpret binary underflow as an impossible event.

Let the conditional coefficient mean lie in $b_*\pm d_b$ by interval arithmetic. For a basis box $c\pm d$, upper quantities are

$$
m^+=c^\top b_*+d^\top|b_*|+(|c|+d)^\top d_b,\qquad
(s^+)^2=c^\top Cc+2d^\top|Cc|+d^\top d .
$$

The variance allowance uses $0\preceq C\preceq I$. No variance reduction from censoring is presumed.

## Fixed comparisons

1. Use thresholds 100, 10,000 and 1,000,000 km³ and the volume of the authalic Earth. Keep the earlier aggregate Markov limits. For each retained label reproduce the 2,048-cell exponential-tilt ceiling $U_i$ for $E_i[V\mathbf1_A]$. Check the aggregate ceilings for retained and occupied labels, then cap each conditional tail at $\min(1,U_i/(T p_i^-))$.
2. Use the shifted-mean convex comparison on the same 2,048 cells and separately with 2,112 perturbed vertices, four transport subdivisions per coordinate and 64 radial error strips. Restore the original spatially constant amplification in each shape as in the two-reading study. Compute first-moment, best of orders 1, 1.5, 2, 3, 4, 6 and 8, rearrangement and combined upper bounds for each threshold. Preserve both score spacings 0.5 and 0.25 and the secant check on the **implicit ceiling only**. Combine by minima within a label before aggregating. Record component counts, missing secants, mean fallbacks, numerical discrepancies and CPU time.
3. Use probability ceiling one for every label omitted before the retained population. For each exact population separately, let $a_i$ denote its prior times point likelihood and $u_i$ a conditional probability ceiling. Maximize $\sum a_i p_i u_i/\sum a_i p_i$ over $p_i\in[p_i^-,p_i^+]$. Sort descending in $u_i$ and consider every prefix assigned the upper probabilities with the remainder assigned lower probabilities. This suffices because increasing $p_i$ improves the ratio exactly when $u_i$ exceeds the current ratio. Sum positive terms stably without subtracting nearly equal totals. Retain the simpler upper-numerator over lower-denominator control. No stored Gaussian approximation enters a weight. A bound $\le0.025$ establishes a corresponding percentile ceiling. Otherwise report unresolved unless an independent lower bound proves the opposite.

## Checks

* Test finite intervals, upper limits, deterministic or independent targets, covariance signs, almost cancelling endpoint densities, a symmetric matched-mean example and nonconvex survival probabilities crossing in both directions. Use independent positive integration of conditional means, convex calls, exponential moments and a manufactured two-location volume. Include joint Gaussian upper orthants below $-8,-20,-40$ standard deviations at correlations $-0.5,0,0.5$. Check the far-tail shift against rescaled quadrature and its asymptote. Report loose intervals even if the exact value remains enclosed.
* Verify the robust ratio by enumerating small interval vertices with ties and repeated labels. Check membership counts, assignment hashes, 256-interval evidences and original 2,048-cell sums against the prior receipts. Verify the original transport offset and integrated weights independently on a reduced geometry, including seam, vent and antipodal limits.
* Investigate departures exceeding $10^{-7}$ in component log probabilities or conditional means, $10^{-8}$ in log integrals or aggregate probabilities, and any change of a registered comparison near a threshold. The mathematics holds in real arithmetic. Numerics use floating point without certified rounding. Keep inconclusive controls explicit.
