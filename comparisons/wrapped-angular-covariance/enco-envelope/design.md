# Can the corrected transport laws rule out the original expectations?

[Full-prior tilted lower calculation](../enco-tilt/design.md) · [Earlier global ceilings](../enco-tail/methods.md#a-mesh-independent-comparison-of-likelihood-reweighting)

The development tests at Enco and Pirehueico revealed large lower bounds on expected volume under the archived model. For Enco the initial ceilings for both transport alternatives suffice to order expectations. For Pirehueico they are too high. A finite event rectangle permits a stronger calculation using the covariance after all reported rows and a pointwise field enclosure on the complete disk. This test is motivated by the observed failures. It is not an independent test of the geological model.

## Comparisons fixed before computation

Use both [transport alternatives](../transport-normalization/design.md) and every one of the 225,792 shape and covariance combinations for the archived Pirehueico and Enco inputs. Require the same observation hashes, ordered row IDs, source location and handling of lower-only minima as in the [first joint-event study](../enco-censored/design.md). Pirehueico has three finite event intervals. Enco is the point-only control. Keep each survey's continuation, unobserved-direction variances, shape priors, dependence model, regularization and local support fixed across its calculations. Conditioning on a subset of the measurements is only a block operation on this model.

1. Compare the resulting upper bounds on the corrected expectations with the original model's lower bounds. For Pirehueico first compare to 51,318 km³, a conservative rounding of the initial 256-cell estimate. Also report the comparison with any independently verified stronger lower bound. A valid upper bound below the original lower bound orders these model expectations. If they overlap, the test is inconclusive.
2. At Enco use Markov's inequality to compare the pre-screen corrected-model upper probabilities for exceeding the volume of an Earth-area sphere. Compare with the separate lower bound for the continuous original model under the same conditioning and probability population. Report the ceilings even if unable to order probabilities. Do not present an upper bound or expectation as an estimate of erupted volume.
3. Start with 32 equal angular divisions and radii 0, 1.5 km, successive doublings through 12,288 km and the physical disk rim. Include the inner continuation radius as an additional edge if inside the domain. Repeat with 64 angular divisions and bisect each radial interval. Use the exact area of each sector. A further nested split is permitted if the original question remains unresolved. Report the partition and every attempted result. Each calculation must independently enclose the full integral. Investigate increases on subdivision beyond rounding.
4. Check sector enclosures against direct evaluations across azimuths, dilution blocks, the vent, inner continuation and antipodal rim. Check the event calculation against independent low-dimensional Gaussian integration and its point-only limit. Preserve any discrepancy, numerical guard or failed comparison.

## Pointwise basis and transport envelopes

Use area coordinates $(r,\theta)$ in the determinant-one rescaling of ellipsoidal Lambert azimuthal equal area, with $\theta$ clockwise from north. Let $s$ be core scale, $q=\sqrt{s^2+r^2}$, $g(r)=\sqrt{\max(0,1-r^2/R^2)}$ for the model's antipodal diameter $R$, $e$ eccentricity and $L$ reach. Set $\alpha=1/[L(1-e)]$. In a cell $[a,b]$ times an angular interval, let $C$ be the maximum cosine of deviation from the transport bearing and

$$
k=e C\,\begin{cases} g(a),&C\ge0,\\ g(b),&C<0.\end{cases}
$$

Then the advective coordinate times eccentricity is at most $kr$. The log prefactor $\log(100)+\log(1+\alpha q)-\log(1+\alpha s)-3\log(q/s)$ decreases with radius. Bound it at $a$. For planar normalization the quadratic-root term $q-s-kr$ reaches its minimum at $sk/\sqrt{1-k^2}$ clamped to the radial interval. Multiply that minimum by $-\alpha$ and subtract the usual planar normalization. For tapered advection the exponent is bounded above by $-\alpha(q(a)-s)(1-kf)$ with $f=b/q(b)$ for $k\ge0$ and $f=a/q(a)$ otherwise. The additional log dilution is nonpositive. It may be dropped or enclosed using separate lower bounds on each nonnegative factor in the stretch, including the minimum deflection $1-Cg(r)r/q$ bounded by the same endpoint products.

For the basis enclose each entry pointwise in $c\pm d$. Bound the factors $r/q$, $g(r)$, the radial transitions and matching variances by monotone endpoints. The inner continued radial transition, divided by its amplitude, is

$$
1-\frac{B^2}{u_0+B^2}(1+z+z^2),\qquad
z=\frac{u_0-r^2}{u_0+B^2}
$$

inside the boundary of squared radius $u_0$ for band $B$. It increases up to the ordinary transition. For every harmonic use the extrema of the sine or cosine over the angular interval, including interior extrema. A single cell can contain directions of either sign. Bound the optional local contrast with the same nonnegative radial power differences and decreasing envelopes as in the [sector implementation](../../../benchmarks/wrapped_angular/sector_probability.py). Use pointwise ranges throughout. Area-averaged log thickness alone would give a lower bound by Jensen.

## Integrating the event rectangle

Use the notation $b_0,C_0,T,H,\mu$ for the point-conditioned coefficient mean, covariance, whitened event basis, conditional event factor and event mean in the [tilt derivation](../enco-tilt/design.md#conditional-identity). Let $q_0$ denote the event rectangle midpoint and $h$ its half widths. At $u=q_0+t$ the posterior coefficient law has mean $m+A^\top t$ and covariance $V$, where

$$
A=H^{-\top}T,\qquad m=b_0+A^\top(q_0-\mu),\qquad V=C_0-T^\top T.
$$

Use $0\preceq V\preceq I$ and check positive definiteness. For any basis $w\in c\pm d$,

$$
w^\top m+\tfrac12 w^\top V w\le
c^\top m+d^\top |m|+\tfrac12c^\top Vc+d^\top|Vc|+\tfrac12\lVert d\rVert^2.
$$

Let $v=|Ac|+|A|d$ and let $U$ be an upper bound on the joint event probability given only the points. Since $|Aw|\le v$, the integral of the conditional event density times $\exp(t^\top Aw)$ is at most $U\exp(h^\top v)$.

For a second upper bound integrate the tangent plane of the log density at $q_0$. Set $a_0=(HH^\top)^{-1}(\mu-q_0)$ and $F=\log f(q_0)+\sum_j\log(2h_j)$. The log integral is bounded above by

$$
F+\sum_j\log\operatorname{sinhc}(h_j(|a_{0,j}|+v_j))
\ \le\ F+\tfrac16\sum_j h_j^2(|a_{0,j}|+v_j)^2,
$$

where $\operatorname{sinhc}(x)=\sinh(x)/x$ with limiting value one. The last inequality follows by comparing the power series with $\exp(x^2/6)$, since $(2k+1)!\ge6^k k!$. The cheaper quadratic version can be combined with the first bound by taking their minimum. When no event is present these log terms vanish.

Combine the log transport ceiling, the coefficient inequality, the event integral bound and the known area times $10^{-5}$ for centimetres to km³. Weight by each point likelihood times prior and sum all cells and components in log space. Divide by a lower bound on the total event evidence using the earlier finite-box and midpoint Jensen inequalities. All mathematical claims precede numerical rounding. The calculation does not require sampling, screening, acceptance of pseudo-observations or an Earth quadrature error estimate.
