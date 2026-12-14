# What is fixed at the vent, and what remains free around it?

[Prior variance study](../enco-radial-prior/design.md) · [Original regional law](../../../src/empirical_isopach/models/wrapped_angular/geometry.py) · [Fixed historical inputs and packets](../enco-tail/reproduce.md#restore-the-frozen-evidence)

The [prior study](../enco-radial-prior/README.md) found 60 of 96 still-air examples in which a mean ratio exceeded one on its fixed distance grid, even after a covariance contraction preserving the vent gradient. A broad still-air source on a sampled grid leaves open what happens arbitrarily close to the origin. Conversely a mathematical extremum at a point can say little about measurable contrasts at a finite distance. Compare the derivative conditions with separate finite-distance probabilities.

Neither a point maximum at a model vent nor monotone thinning is treated as a requirement. A vent may lie inside a crater or caldera where extrapolated regional thickness lacks a stratigraphic counterpart. Off-vent maxima and changes of direction can be real. This diagnostic assigns no surveyed crater dimensions and uses no vent observation.

## Fixed scope

Use all 29 historical regional packets in [61df518f](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). Check the input hashes, vents, training rows and packet hashes against the earlier study. Reconstruct the survey geometry and check the coefficient groups, all stored weights and shape indices before computing any reported quantities.

1. Evaluate the **prior** under the original law, planar normalization and tapered advection. Use the full discrete prior at each survey's fixed continuation. Sum analytically over repeated observation and bed-noise settings since the regional field prior is independent of them. Keep the branch weights, including those zero under perfect opposing-ray support. Separate the four source scales when describing the local behavior.
2. Evaluate the archived **Gaussian coefficient mixture** using its actual groups, component weights, covariance matrices, and stored conditional means. It contains the original transport only. This is an exact calculation for the represented law up to numerical arithmetic, conditional on the archived point convention, both screens and any finite approximation used for bounded readings. Do not infer probabilities for excluded labels or for an unapproximated joint posterior. Never use the coherent illustration bank as that posterior. No refits, new field evidence, maps or model changes.
3. Use the original Gaussian residual basis throughout. For still air, determine analytically if the regularity alternatives from the earlier study change the **leading** radial term in the mean within-field thickness ratio. No contracted fit or new family of competing priors enters.

## Limiting derivatives

Work in the physical disk coordinates $x=(r\sin\theta,r\cos\theta)$ of the model. For log thickness $X=\log Y$ in a given component write $X(x)-X(0)=g^\top x+O(r^2)$. Denote directional support by $u$, source scale by $s$, reach by $L$, eccentricity by $e$, unit transport vector by $a$, and $\alpha=1/[L(1-e)]$. Let $z$ be the pair of first local-harmonic Gaussian coefficients, ordered to match the coordinates. The gradient is

$$
g=\mathbf 1_{\text{original or normalized}}\,\alpha e a+
u(1/3-1/s)z .
$$

All wrapped angular bands start with the product of a step $O(r^2)$ and at least one factor of $h_s=O(r)$. Extra angular dilution and the common polar cubic start at order two. If $u>0$ and $s>3$ the local dipole has a nondegenerate Gaussian gradient conditional on each component. Positive observation noise leaves positive posterior variance. This case has a nonzero gradient with probability one, regardless of the deterministic term. Otherwise the first derivative is deterministic.

If the gradient vanishes structurally, the second local harmonic also vanishes because it requires $u>0$ and $s>3$. Then

$$
X(x)-X(0)=\tfrac12 K r^2+O(r^3).
$$

Let $U$ be the opposing variance for this shape’s bearing, $H=e/(1-e)$, and $I_b$ be one for either extra dilution branch and zero for ordinary dilution. In terms of the seven zero-harmonic coefficients $\beta_j$,

$$
K=-3/s^2-\alpha^2/(1+\alpha s)-3H(U/8+I_b)/s^2
+\frac{2A}{\sqrt{3}}\sum_j
\left[t'_j+\frac{1-\gamma_p}{2s^2}t_j\right]\beta_j.
$$

Here $A$ is amplitude and $\gamma_p$ is the ratio of the wrapped first-harmonic energy to its zero-harmonic energy at angular power $p$. For the inner radius $r_*$ and squared radial coordinate $y=r^2$, let $t_j$ and $t'_j$ denote the value and derivative with respect to $y$ at zero of the continued radial transition. The [prior notation](../enco-radial-prior/design.md#three-different-lognormal-effects) uses a tilde for this transition. With $D_j=3\cdot4^j$ km and $z_j=r_*^2/(r_*^2+D_j^2)$,

$$
t_j=z_j^3,\qquad
t'_j=\frac{D_j^2(1+2z_j)}{(r_*^2+D_j^2)^2}.
$$

This follows by differentiating the radial continuation and the normalized zero harmonic. The tapered directional term is $O(r^3)$ near the vent. The common polar cubic is included in every branch. The curvature loading cannot vanish identically. If $r_*=0$ every $t'_j$ is positive and $t_j=0$. Otherwise the ratios $t'_j/t_j=D_j^2(3r_*^2+D_j^2)/r_*^6$ differ across bands.

For each population report probability of a nonzero gradient, a strict local maximum and a strict local minimum. Where the gradient is structurally zero, $K$ has a univariate Gaussian law. Use $K<0$ for a strict local maximum and $K>0$ for a strict local minimum. The exceptional random-gradient zero set and zero-curvature set have probability zero under their nondegenerate laws. Verify every required covariance before applying this conclusion. The same signs hold on the thickness scale. A local maximum need not be global.

In still air the prior log median ratio has quadratic term $-\tfrac12(3/s^2+1/[L(L+s)])r^2$. The log mean of the **realized** ratio adds $\tfrac12 u^2(1/3-1/s)^2 r^2$ from the variance of the random dipole. The radial coefficients vary only as $O(r^2)$. Thus an anchored contraction with derivative equal to the identity at zero leaves this leading mean term unchanged. Report signs across surveys, scales and reaches, including any equality, with no inference of a finite distance from this expansion.

## Separate finite contrasts

Choose physical authalic surface distances of 0, 0.1, 1, 3 and 10 km. Evaluate **all ten pairs** of inner and outer distances. Include the six nonzero-inner comparisons to illustrate what changes when the central point is omitted. Use 16 equally spaced fixed geographic bearings in projected coordinates, clockwise from north, beginning at zero. These are scenarios for distance and bearing. They do not assert crater edges, real site presence or a meaningful deposit on every ring. Count station rows inside each distance, and preserve the nearest station distance as context.

For each ordered pair of distances on one ray, the joint model gives an exact Gaussian law of the log contrast conditional on component identity. For basis and transport differences $\delta w,\delta M$ and coefficient law $N(m,C)$,

$$
D=X(x_{\rm outer})-X(x_{\rm inner})\sim
N\left(\delta M+\delta w^\top m,\ \delta w^\top C\,\delta w\right).
$$

Use this law to integrate the **strict** probabilities $P(D>\log f)$ for $f=1,2,10$ over every component, with the exact comparison if variance is zero. Keep all 16 rays, their equal-weight average, and a separate bracket on the event that **at least one** of the 16 rays exceeds the threshold. For this event first take the maximum marginal and the clipped sum of marginals **within each component** as lower and upper bounds, then integrate those bounds. The rays share coefficients. No independence or interpolation between bearings is assumed. The upper bound is only for the finite set. A nontrivial lower bound also applies to the continuum event.

Report both the local classifications and the finite probabilities for all cases, including unchanged or inconclusive comparisons. In particular, compare the probability of a local maximum with the bracket for any increase and any doubling from 0 to 1 km, and compare with 1 to 3 and 3 to 10 km. Do not condition the finite events on local classification. An average over rays is a distinct event probability from the union over them.

## Independent checks

* Derive gradients and curvatures independently from production log trends and explicit basis values at successively smaller symmetric displacements. Include interior and zero inner radii, all source scales, all branches and powers, zero, partial and unit local and opposing support, and non-axis directions. Verify signed convergence for selected prior and deterministic test coefficients. Test the still-air leading mean term separately using direct Gaussian moments under the unchanged covariance and both earlier contractions.
* Check covariance symmetry, positive definiteness, weight normalization and completeness. Compare direct contrast variances with the corresponding combination of two marginal variances and a cross-covariance. Compare univariate probability calculations to direct normal integration on synthetic examples. Include a deterministic threshold tie, perfectly aligned and opposed rays with analytically known union probability, and a manufactured nondegenerate Hessian case.
* Check angular rotation in the isotropic reference, first-order signs in the no-local limit, and analytic cancellation of the common planar offset in finite prior contrasts. The two priors with the same gradients must agree. Test component-weight aggregation at all scales and the inequality between average-ray and union probabilities.
* Preserve numerical tolerances in code and report absolute discrepancies. Investigate probability or variance discrepancies above $10^{-8}$, or derivative discrepancies above $10^{-5}$ in their respective log units per km or km². Treat finite-difference truncation and cancellation separately. Do not change the scientific comparison to resolve a numerical discrepancy. Record all failed checks and corrections. No derivative or contrast is a measurement of total erupted volume.
