# Expected shortfall bounds for a whole Gaussian field

[Whole-disk moments](../enco-moments/design.md) · [Enco point likelihood](../enco-tail/methods.md)

The first comparison failed to separate exceedance probabilities around 100 km³. Minkowski and Markov inequalities retain only selected moments. The upper tail integral of a Gaussian log thickness is known at every site. Can a calculation using that entire marginal tail give a tighter bound without specifying independence between locations?

## Fixed experiment

Test the original historical Enco input under both revised transport laws and the full 225,792 components. Retain the exact point likelihood including the reported minimum, support, shape prior and covariance structure in the earlier study. Use the 512- and 2,048-cell disk partitions, the same upper bounds on pointwise mean and variance, and the four earlier volume thresholds. Test two nested grids of normal scores, from −32 through 6 at spacings 0.5 and 0.25, with exact limiting tangents at probability one. Keep both resolutions and the previous seven orders. Compare the following in sequence.

1. Reproduce the prior first moment, clipped first moment and componentwise order-optimized bounds for every threshold and mesh.
2. Apply the tangent bounds below separately within each component. Record the bracket on the limiting implicit upper bound, the maximum mixture-level log gap and monotonicity of the nested grids.
3. Combine upper bounds by taking the minimum with the existing moment calculation **before** summing over the prior, so the finite set of tangents cannot degrade a previous bound.
4. Compare to the earlier Enco lower bounds and to any already frozen stronger lower bounds. A probability ordering requires the larger model’s lower bound to exceed the other model’s upper bound at the same threshold. Keep inconclusive comparisons and retain every case. Report the implication for the 97.5th percentile at 100 km³ without reporting a tail probability estimate.

This is a development investigation. The proposed interpolation of the basis and the extension to interval measurements are separate questions. Do not compare those variants in this calculation.

## Marginal rearrangement

Fix a component and condition on the point readings. Let $X(x)$ be log thickness in cm and $V=\int e^{X(x)}dD$ the continuous volume, where $dD$ is geographic area in km² times $10^{-5}$. At a location $X=m+sZ$, where $Z$ is marginally standard normal and $s\ge0$. Write $B=\{V>T\}$, $q=\Pr(B)$ and $z_q=\Phi^{-1}(q)$. We do not assume that $B$ is measurable with respect to the local thickness alone.

For any event of probability $q$, the largest possible expectation of $e^X$ on that event comes from the upper $q$ fraction of the marginal distribution. Indeed replacing $\mathbf1_B$ with $\mathbf1_{\{Z>-z_q\}}$ preserves the mean of the indicator. Its difference times $e^X-e^{m-sz_q}$ is nonnegative pointwise. Completing the square then gives

$$
E[e^X\mathbf1_B]\le E[e^{m+sZ}\mathbf1_{\{Z>-z_q\}}]
=e^{m+s^2/2}\Phi(s+z_q).
$$

The formula also holds at $s=0$ by direct multiplication, including the constant case. At $q=0$ or 1 use the limits. Given pointwise upper values $m_j,s_j$ in cell $j$, set $M_j=D_j\exp(m_j+s_j^2/2)$ and $G_s(q)=\Phi(s+\Phi^{-1}(q))$. Both the Gaussian moment and $G$ increase in $s\ge0$. For $q>0$, therefore,

$$
qT<E[V\mathbf1_B]\le H(q)=\sum_jM_j G_{s_j}(q).
$$

The left inequality is strict for the strict exceedance. $G_s$ is concave since $G_s'(q)=\exp(-s z_q-s^2/2)$ is nonincreasing, and $G_s(0)=0$. Thus $H(q)/q$ is nonincreasing and the largest compatible $q$ is bounded by its crossing with $T$, or one if there is no smaller crossing. If all $s_j=0$ and $\sum M_j\le T$, the strict exceedance has probability zero.

The crossing bound is at least as strong as the previous point-only calculation in exact arithmetic. For every $p\ge1$, Hölder gives

$$
M_jG_{s_j}(q)\le D_j\exp(m_j+p s_j^2/2)q^{1-1/p}.
$$

This is exactly the earlier cellwise Minkowski bound after the common event probability factor is removed. Substituting in the sum and rearranging gives $q\le(R_p/T)^p$ for every $p$. The argument requires only the marginal law and the fixed pointwise enclosures. It does not establish the optimal bound among all dependence structures.

## Computable tangent bounds

Any $0<r<1$ gives the tangent bound $G_s(q)\le A_s(r)+qB_s(r)$, where

$$
B_s(r)=\exp(-s\Phi^{-1}(r)-s^2/2),
\qquad A_s(r)=G_s(r)-rB_s(r)\ge0.
$$

Hence for each grid value with positive denominator,

$$
q\le \frac{\sum_j M_j A_{s_j}(r)}{T-\sum_j M_j B_{s_j}(r)}.
$$

The $r=1$ limiting values are $A=1,B=0$ for $s>0$, and $A=0,B=1$ for $s=0$. Include the first-moment bound explicitly as well. Add a secant check from below on the **implicit crossing** by interpolating between the two adjacent grid values of $H(r)-rT$ with opposite signs. The graph of the concave function lies above this chord. This is a lower bound on the ceiling obtained by solving the implicit equation. It supplies no lower bound on the true exceedance probability.

Evaluate $A$ in log space using a stable difference, handling $s=0$ separately. Rescale each shape’s $M_j$ by its largest term or by a positive upper sum, guarding vanished denominators. The deviations $s_j$ are shared within a covariance group, which permits dense matrix products against the 882 vectors of upper cell moments. Include every component in log space.

For the tangents, replacing a scaled cell log below −700 by −700 increases the right-hand side. For the secants use zero for such an entry, so that the resulting ordinate is a lower bound on the exact upper function. The coefficient $B_s(r)$ is at most $\exp(512)$ on this grid by maximizing its quadratic log over $s\ge0$. Guard any near cancellation in $A$ by a conservative upper term or by direct higher-precision evaluation. Include the point $(0,0)$ for secants. If the first positive grid point already has negative residual, a secant lower limit of zero is admissible. If $H(1)\ge T$, the trivial implicit ceiling is one except in the purely deterministic equality case. A vanishing lower limit makes the log gap unresolved. Record such cases explicitly. Check all nested-grid and crossing statements on the **unclipped** implicit limit before comparing the combination with the seven moment orders. Preserve any numerical exceptions.

The primary comparison uses the complete prior. For a secondary consequence at Enco, distinguish the first prefix and the later relative weight floor using the [same point-likelihood rules](../enco-pollena/design.md#keep-the-three-posterior-populations-distinct). Verify the final counts and masses against the [existing Enco table](../enco-tail/enco-screen.csv). From a full probability enclosure $[L,U]$, report only the corresponding conservative bounds $[\max(0,L-\delta)/(1-\delta),\min(1,U/(1-\delta))]$ for idealized renormalization after each stage with total omitted mass $\delta$. This implication cannot establish the error of any Monte Carlo quantile. The first-stage and cumulative omitted probabilities must be labeled separately.

## Independent controls

- For the isotropic shared-amplitude kernel used in the earlier study, the entire integral is lognormal. Check the true Gaussian probability, a separate scalar root of the implicit upper equation using the exact volume, the disk-envelope scalar root, both sets of tangents and the seven-order formula. Include 20 and 300 km³ with the four primary levels.
- Test one deterministic and one random contribution, all deterministic contributions including equality, perfectly correlated and opposed lognormal regions, two independent Gaussians, unequal means and deviations, widely separated weights and simultaneous extremely small and large tail probabilities. Compare the implicit envelope to direct scalar root finding for known component laws. Require the true probability to be below the bounds. A tail so small that the checks only resolve the upper inequality must remain identified.
- For reduced wrapped priors use an independent positive quadrature of the production kernels as a diagnostic. Confirm the old global and componentwise first moments and chosen moment orders before interpreting gains, and retain all discrepancies. The inequalities precede binary64 rounding.

## Possible extension after review

For bounded readings $u$ in a finite rectangle $A$, let $q=\Pr(V>T,A\mid y)$, $p=\Pr(A\mid y)$ and $a(u)=\Pr(V>T\mid y,u)$. With pointwise ceilings on the conditional log mean valid uniformly over $u\in A$ and the fixed conditional covariance, the same inequality and concavity give

$$
tq<\sum_j M_j \int_A G_{s_j}(a(u))\,dP(u)
\le p\sum_j M_jG_{s_j}(q/p)
\le U\sum_j M_j G_{s_j}(q/U)
$$

for any component event ceiling $U\ge p$, using $G_s(0)=0$. Its impact depends on the tightness of the common mean enclosure in the event rectangle. It does not automatically dominate an earlier moment inequality integrating the Gaussian event density by a separate tangent. A bilinear interpolation can also be applied to the fixed-event expectation, which is convex in the basis vector. Both extensions require separately fixed controls before any numerical comparison.
