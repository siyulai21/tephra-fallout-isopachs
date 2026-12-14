# Repeat readings or extend the survey?

The [first experiment](README.md) showed weak discrimination between two diffuse pulses when the two outer rings were removed. This follow-up asks whether repeating measurements at visited sites can compensate. The primary results are already known. Use no fitted predictions or reconstruction scores in this calculation.

## Matched designs

Use the three layouts and three pairwise contrasts with 50 km³ in the [two-point protocol](PLAN.md). Give the observer the same information as there, including knowledge of the two possible noiseless fields, the survey design, reporting policies and noise law. Draw fresh Gaussian errors for each hypothetical survey. The observer may use all previous measurements but cannot see the hidden hypothesis, underlying noises, or a seed revealing them.

Start with one reading at each of the 72 positions in the first six rings. Compare two ways of collecting 24 more readings.

1. **Repeat.** Add readings at those same 72 sites in any allocation. Allow locations to be chosen adaptively after earlier observations. For a separate check, put all 24 at one site, possibly chosen after the first 72 readings. Give this design the advantage of seeing exact noisy log thicknesses at every visit, including below the threshold.
2. **Extend.** Measure once at each site on the two omitted rings, as in the inspected survey. Use the actual upper-limit rule and rounding to ten decimal places on log thickness. Use only summaries of those 24 new readings to obtain a lower bound on information available from all 96.

The primary comparison uses 0.2 cm at every position. As sensitivity checks, change only the eighth ring's threshold to 0.1 or 0.4 cm. These are idealized detection rules. They cannot diagnose historical detection practices, geographic variation in preservation, co-located collecting effort, field costs or correlated decisions about where to visit.

## Noise law

Let $\mu,\nu$ be the two vectors of noise-free log thickness on a set of sites, and $\Delta=\nu-\mu$. At site $i$, visit $j$ has error

$$
\sigma\{\sqrt{f}U_i+\sqrt{1-f}Z_{ij}\},
\qquad U\sim N(0,K),\qquad Z_{ij}\overset{\rm iid}{\sim}N(0,1)
$$

with $U$ independent of all $Z$. The spatial effect persists at a site across every repeat. The independent part refreshes at each visit. Use $f=0$ once and $f=0.5$ at the three scales 3, 30 and 300 km. Use the [fixed model's Matérn kernel](../../../../src/empirical_isopach/models/wrapped_angular/geometry.py) on chord distances in the same equal-area metric. These four covariance choices and scatter $\sigma=0.30,0.55,0.90,1.40$ come from the [model grid](../../../../src/empirical_isopach/models/wrapped_angular/regional.py). Include the parent design's $\sigma=0.40$ in all four settings. Keep each law fixed under both alternatives. Evaluate all 180 cases at each of the three threshold settings, without combining them into a posterior mixture.

These scenarios separate the effect of spatial correlation and repeated measurement under a specified law. They do not show how much error would actually refresh in a second field reading. Duplicate reports of an identical reading supply no fresh noise. A deterministic copy adds no information.

## Upper distance for all repeat allocations

Set $c=1-f$. For fixed extra counts $r_i$ summing to 24, the within-site residual contrasts have identical distributions under both hypotheses and are independent of the site averages. The latter have covariance $\sigma^2 C(r)$ with

$$
C(r)=fK+\operatorname{diag}(c/(1+r_i)), \qquad
Q(r)=\Delta^\mathsf T C(r)^{-1}\Delta.
$$

The uncensored total variation distance is $2\Phi(\sqrt{Q(r)}/(2\sigma))-1$. For $f=0$, maximize $Q$ by adding all 24 at a site with the largest $|\Delta_i|$. For $f>0$, the site-mean variance there remains $\sigma^2(f+c/25)$. Compare all 72 single-site allocations and retain the largest distance in this subclass.

For a bound over all allocations, allow nonnegative real counts. With $BB^\mathsf T=fK$, the identity

$$
Q(r)=\min_u\left\{u^\mathsf T u+\sum_i(1+r_i)(\Delta_i-(Bu)_i)^2/c\right\}
$$

follows by substituting $u=B^\mathsf T C(r)^{-1}\Delta$. The minimum of affine functions of $r$ is concave. At $v$, set $x=C(v)^{-1}\Delta$ and $g_i=c x_i^2/(1+v_i)^2$. The supporting plane gives

$$
\sup_r Q(r)\le Q(v)+24\max_i g_i-\sum_i g_i v_i.
$$

Use the smallest bound from the zero allocation, a greedy integer path and a continuous optimization. In the greedy path add one count maximizing actual gain at each of 24 steps, resolving ties by row order. For a site with diagonal noise reduction $d_i=c/[(1+v_i)(2+v_i)]$ the gain is $d_i x_i^2/(1-d_i[C(v)^{-1}]_{ii})$. Start SLSQP at that integer solution and maximize $Q(v)/Q(0)$ with its analytic gradient, bounds $[0,24]$, sum 24, tolerance $10^{-12}$ and up to 500 iterations. Clip any finite solution to the box and normalize its nonnegative counts to sum to 24 before evaluating the tangent. Keep optimizer status, feasible solutions and gap to the upper bound. An optimization failure need not invalidate a bound from any feasible tangent. Retain the available tangents and flag a failure.

### Why adaptivity is covered

Include any auxiliary randomization independent of the field in the observer's information. Conditional on all previous observations, use the same policy under both hypotheses. Each innovation is a unit normal $Z_t$ under the original law with conditional alternative mean $\delta_t$. The conditional variance is the same under both laws. The standardized conditional mean difference depends on the previous and current positions. It is known before observing this innovation. The log likelihood ratio increment is $\delta_t Z_t-\delta_t^2/2$.

For each realized path, whitening the corresponding fixed sequence of observations gives $\sum_t\delta_t^2=Q(r)/\sigma^2$. Repetition is legal because $c>0$ keeps the covariance positive definite. Write $H$ for a deterministic upper bound on this sum, using the relevant allocation class. Extend the experiment with one independent innovation under the original law whose alternative mean is $\sqrt{H-\sum_t\delta_t^2}$ given the history. Now the total squared shift is exactly $H$. For every real $s$ the product of the factors $\exp(s\delta_t Z_t-s^2\delta_t^2/2)$ has expectation one by iterated conditioning. Thus under the original law the extended log ratio is $N(-H/2,H)$ and its distance is $2\Phi(\sqrt{H}/2)-1$. Dropping the artificial innovation cannot increase this distance.

This argument covers all 24 readings concentrated at a single site selected from previous readings, by using the maximum single-site bound for that entire class. It also covers stopping early by adding and ignoring unused visits under the same constraints. The policy cannot depend on the true label except through data available to both observers. Conditioning only on final adaptive counts as if they had been fixed in advance would lose that information.

## Lower distance from the new sites

Use two sets of binary indicators on the 24 outer positions. Let $a_i$ be the applicable log detection threshold. Use cutoffs $b_i=a_i$, and separately $b_i=\max(a_i,(\mu_i+\nu_i)/2)$. Both indicator vectors are functions of reported data. Compute first for continuous values before rounding. Changing to rounded values affects an indicator only within $10^{-10}$ of its cutoff. Deduct $4\cdot24\cdot10^{-10}/(\sigma\sqrt{2\pi})$ from each lower distance bound for the two laws by a union bound.

For each vector compare all single-site and two-site laws by direct total variation. Under independence also compute the exact distance on all twelve indicators of the final ring, enumerating the 4,096 outcomes. In all cases compute the following moment bound using all 24.

Let $p_0,p_1$ and $G_0,G_1$ be the mean vectors and covariance matrices of the indicators under the two laws. Take the scalar statistic $T=w^\mathsf T X$ with $w=(G_0+G_1)^{-1}(p_1-p_0)$, rescaled if necessary. Write $d=w^\mathsf T(p_1-p_0)$ and $S=w^\mathsf T(G_0+G_1)w$. Center $T$ at the midpoint of its expectations. By Cauchy–Schwarz with measure $P_0+P_1$,

$$
d^2\le (S+d^2/2)\int\frac{(dP_1-dP_0)^2}{dP_0+dP_1}
\le (S+d^2/2)\cdot 2\,\mathrm{TV}.
$$

Thus the variation distance is at least $d^2/(2S+d^2)$. Use the largest of the valid lower bounds from both cutoff choices, clearing rounding as specified. They are deterministic inequalities for these fixed observation laws.

## Numerical controls and decision

* Compute indicator covariances from the bivariate Gaussian density integrated over correlation from zero to $\rho=fK_{ij}$ at the two standardized cutoffs. Compare Gauss–Legendre orders 16 and 32. Use order 32. For each law and nonzero spatial fraction independently verify the largest off-diagonal covariance by direct conditional-normal quadrature. Require absolute disagreements below $10^{-9}$. Check the reconstructed pair probabilities and the positive definiteness of both full measurement and standardized indicator covariance sums.
* For the greedy and best all-at-one-site solutions compare $Q$ from site averages against whitening the full sequence of 96 measurements. Require relative agreement within $10^{-9}$ and no feasible count information exceeding its bound by more than $10^{-9}$ relative. Under independence require agreement with the closed form. Compare the baseline uncensored Gaussian distances for 72 and 96 positions against the parent study at $f=0,\sigma=0.40$. Check that the binary lower bound at that setting and a constant threshold does not exceed the parent distance ceiling. No extension lower bound may exceed its full uncensored upper bound by more than $10^{-8}$.
* Increase each repeat upper distance and decrease each extension lower distance by $10^{-8}$ for numerical comparisons, clipping to $[0,1]$. Report a strict separation only when the final lower distance for the extension exceeds the upper distance for all repeats. Otherwise report unresolved. Show every numerical failure and withhold the affected comparisons. Include the single-repeat-position upper bound separately. Preserve every combination and threshold. Neither padding nor agreement certifies floating-point arithmetic.

Separation implies that the 96-position design can distinguish this **pair** better under equal prior odds, in the stated Gaussian experiment, than any allowed repeat policy with 96 readings. Lack of separation is inconclusive. No general ranking of field campaigns, volume estimators or interval procedures follows.
