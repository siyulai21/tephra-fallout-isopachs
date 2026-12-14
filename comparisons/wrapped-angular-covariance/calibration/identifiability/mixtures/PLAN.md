# Bounds from annular means under continuous mixtures of exponential thinning

## Question and scope

How tightly would **complete annular means** constrain volume if each mean were known within an explicit tolerance? Does the answer depend on excluding the longest scales? This analytical comparison uses no fitted fields, forecast archives or eruption records. Register it before computing the numerical extrema. The [earlier alternatives](../README.md) and analytical forms of the [synthetic pulses](../../DESIGN.md) are known. No result can change the prospective challenge.

An ideal observer reports one mean in cm over each complete circle at fixed equal-area radius $r$. An incomplete survey with directional fallout generally cannot supply this information. Treat the tolerances as deterministic sets of possible means, without a sampling interpretation. No reconstruction model sees these reports. The problem concerns bulk fallout volume on the specified disk, with no correction for preservation, compaction or rock density.

## A shape assumption for the angular mean only

Use projected equal-area radius in km on a disk of radius $D=12742.014361836948$ km. This is the maximum projected radius $2R$ for the authalic sphere. Its area is $\pi D^2$. The decimal value is fixed for this calculation. Suppose the annular mean in cm is

$$
M(r)=\int_B e^{-\beta r}\,d\mu(\beta),\qquad 0\le r\le D,
$$

where $\mu$ is a finite nonnegative measure in cm and $B$ is a closed rate interval in km$^{-1}$. Use all nonnegative mixtures, including discrete and continuous measures, with no bound on the number of components. The mean is nonincreasing and log convex for nonzero $\mu$. This follows from positivity and Hölder's inequality. A thickness maximum away from the vent on a particular ray need not violate the condition on the angular average. The restriction on averages may itself be wrong.

The resulting bulk volume in km³ is $V=\int_B F(\beta)\,d\mu(\beta)$. With $C=2\pi\,10^{-5}$,

$$
F(\beta)=C\int_0^D r e^{-\beta r}\,dr
=\begin{cases}
 C\left[1-(1+\beta D)e^{-\beta D}\right]/\beta^2 & \beta>0,\\
 10^{-5}\pi D^2 & \beta=0.
\end{cases}
$$

Rate zero assigns uniform mean thickness to the entire finite disk. It has finite volume and serves as a limiting stress test. Do not assign that component a physical frequency. For $0\le a\le \beta$,

$$
0<F''(\beta)=C\int_0^D r^3e^{-\beta r}\,dr
\le C D^4 /4,
\qquad
F''(\beta)\le 6C/a^4\quad\text{if }a>0.
$$

Use the smaller available bound. The first is valid on intervals containing zero.

Only angular means enter this experiment. Any feasible mean defines a continuous axisymmetric field. Alternatively, multiply it by the analytical field's positive thickness divided by that field's own angular mean. This preserves the same angular structure in relative units, including the direction-independent vent and rim limits. Thus changing the mean need not remove anisotropy. Agreement on ring means need not imply agreement with actual site measurements.

## Exact observations illustrate why the number of components matters

Let the true mean have $p$ distinct positive-mass rates. On any finite interval containing them, $2p+1$ distinct exact ring observations determine its measure even among arbitrary nonnegative mixing measures. To see this, any nonzero combination of $m$ exponentials $e^{-r_i\beta}$ with distinct $r_i$ has at most $m-1$ real zeros counting multiplicities. Factor out one exponential and differentiate. The derivative uses at most $m-1$ exponentials, so Rolle's theorem and induction give the count. The exponentials are linearly independent by the same induction.

With $2p+1$ rings choose a nonzero combination vanishing to order at least two at each true rate. The $2p$ homogeneous equations leave a solution. It has exactly these double zeros and constant sign elsewhere. Orient it to be nonnegative. Its integral under any matching measure must be zero, so all mass lies on those rates. The masses are unique since the $p$-by-$p$ matrix on any $p$ rings is nonsingular by the zero count. Uniqueness on a larger rate interval also rules out any exact solution on a smaller one omitting a true rate.

With exactly $2p$ rings and all true rates in the interior, arbitrary mixtures can produce different volumes while matching the rings exactly. Add a small mass $\varepsilon>0$ at another rate $b$ and adjust the $p$ positive masses and $p$ distinct rates smoothly to keep the observation vector fixed. The Jacobian in these $2p$ variables is nonsingular. A left null vector would give a combination of $2p$ exponentials with $p$ double zeros. The implicit function theorem thus gives positive solutions for small $\varepsilon$. The derivative of volume at zero is

$$
F(b)-\sum_{j=1}^{2p}c_j e^{-r_j b},
$$

where the combination matches $F$ and its derivative at the original rates. This follows by differentiating the ring equations and substituting the matched values and derivatives. It is nonzero for some interior $b$, since an identity on an open interval would extend to all positive rates by analyticity, while $F(b)\sim C/b^2$ and all the ring exponents $r_j$ are strictly positive. The six-ring, three-component fork exemplifies this ambiguity without any observational error. This argument concerns exact, unrounded means. It supplies no quantitative stability guarantee.

## Fixed inputs and comparisons

* Use all four analytical shapes and three layouts in the [registered design](../../DESIGN.md). For each layout recover the eight nominal radii before rounding Cartesian coordinates. Start the same PCG64 stream, discard its orientation draw and form $r_j=4\cdot 2^j\exp(U_j)$ for $j=0,\ldots,7$, $U_j$ uniform on $[-0.18,0.18]$. Round radii to nine decimal places in km. Preserve their exact decimal strings. Use the first six and all eight rings. Reuse the same first six in both cases.
* For each constituent with volume $v$, gamma shape $k$ and length $s$, let $G_k(t)=1-e^{-t}\sum_{a=0}^{k-1} t^a/a!$. Sum the constituent means
$$
\frac{10^5v(r/s)^{k-2}e^{-r/s}}{2\pi s^2(k-1)!\,G_k(D/s)}.
$$
The angular factors integrate to one in probability units. Round the summed mean $t_j$ to twelve significant decimal digits and use that exact decimal number. The single, fork and diffuse means have one, three and two exponential components respectively. A component of the secondary mean has shape 11. Check it on the same grids as every other field.
* Report deterministic limits $\ell_j=(1-\epsilon)t_j$ and $h_j=(1+\epsilon)t_j$ for $\epsilon\in\{0.005,0.05,0.20\}$. For each, compare $B=[1/L_{\max},1/3]$ for $L_{\max}\in\{300,3000,10000,\infty\}$ km, interpreting $1/\infty=0$. These are sensitivities to the permitted range of decay lengths. They do not import a particular transport formula or prior.
* Retain all $4\times3\times2\times3\times4=288$ combinations. For each, seek the smallest and largest $V$ subject to $\ell_j\le M(r_j)\le h_j$. Distinguish **demonstrated infeasibility**, **feasible** and **unresolved**. Incompatible means provide evidence against the assumed shape and tolerance together. They supply no volume interval. A failed optimizer or a failed numerical check cannot by itself diagnose infeasibility.
* For feasible cases report the attainable lower and upper example volumes, the outward bounds, their separate numerical gaps and the ratio of the largest to smallest volume, with a conservative ratio bracket. Preserve the atoms of each example. Compare results by shape, tolerance, longest scale and layout. Keep the two ring counts paired. At fixed arms report the full range across layouts, rather than averaging overlapping experiments as independent replicates. Include the true total, mark whether its **radial law** is known to lie in the class, and show when the true total lies outside the bounded range even though there is a feasible law.

The complete secondary radial law lies outside this class, though its finite reports may be compatible with a mixture. Both the pulse mean and any bounded-rate mixture are real analytic in $r$. Agreement on the disk would imply agreement on the whole positive line. The secondary mean is asymptotic to a positive multiple of $r^9 e^{-r/22}$. Any positive mass on rates below $1/22$ would eventually dominate this mean. Without such mass, $M(r)e^{r/22}$ is bounded by total mass, again impossible. This distinguishes the scientific assumption from its observable consequences on finitely many rings.

## Certifying a continuum of rates

The feasible set, when nonempty, has bounded total mass since $e^{-r_*\beta}$ has a positive minimum on $B$. On this compact rate interval the feasible measures form a weakly compact set and both continuous linear volume objectives attain their extrema. The moment vector including volume is in the conic hull of the curve of $n+1$ continuous integrands. By finite-dimensional convexity it can be realized by at most $n+1$ nonnegative atoms. Indeed normalize the measure, apply the convex hull theorem and eliminate any linearly dependent generators by reducing a coefficient to zero without changing the vector. The optimization can still require rates between all the initial grid points.

For coefficients $c_j$ define $H(\beta)=\sum_jc_j e^{-r_j\beta}$ and

$$
A_-=\sum_{c_j\ge0}c_j\ell_j+\sum_{c_j<0}c_jh_j,\qquad
A_+=\sum_{c_j\ge0}c_jh_j+\sum_{c_j<0}c_j\ell_j .
$$

Any feasible measure has $A_-\le\int H\,d\mu\le A_+$. Each of the following is sufficient for the corresponding claim.

| Condition on all of $B$ | Consequence |
|---|---|
| $F-H\ge0$ | $V\ge A_-$ |
| $H-F\ge0$ | $V\le A_+$ |
| $-H\ge0$ and $A_->0$ | Infeasible |

For the last test use the equivalent slack $-e^{r_*\beta}H(\beta)$ to avoid extremely small values, where $r_*$ here denotes the innermost radius. Each candidate is checked directly. There is no need to assume the continuous dual attains an optimum.

To verify an inequality for slack $s$ on $[a,b]$, obtain lower bounds on both endpoint values. If $s''\le K$ throughout, then

$$
s(x)\ \ge\ \min(s(a),s(b))-\tfrac18 K(b-a)^2 .
$$

Subtract a quadratic with second derivative $K$ and use concavity. Take $K\ge0$ by adding only positive curvature contributions. A positive coefficient $d$ multiplying $e^{-r\beta}$ contributes at most $dr^2 e^{-ra}$. For the shifted infeasibility witness replace $r$ by $r-r_*$. Use the bound on $F''$ above if $F$ has a positive coefficient. Bisect any unresolved segment up to depth 80 and a total of 100,000 segments per witness. A witness is accepted only if its checked leaves cover the complete closed interval without a gap. Failure to certify a witness leaves that claim unresolved.

Use directed decimal interval operations for the final checks, including the decimal inputs, rational rate endpoints, powers, exponentials and $\pi$. Enclose $\pi$ by consecutive decimals with at least 60 digits. For a correctly rounded nearest exponential widen by a neighboring representable decimal on either side. Use precision of at least 50 decimal digits. Keep unrounded certificate strings and replay them independently from the solver. These are mathematical implications subject to the stated arithmetic and implementation, without formal verification of the code.

## Solver policy and failure handling

Use finite-grid linear programs only to **propose** witnesses and feasible measures. Begin with rates spaced in $\log(1+D\beta)$ and include the endpoints and all constituent rates in range. Use at least 128 intervals. Work in scaled units by dividing each row by its target and allowing atom mass measured in volume units. Search for violations between grid points, insert additional rates and repeat up to 40 rounds per objective. A feasibility program can minimize the largest relative discrepancy and supply candidate separating coefficients. For the extremal solutions allow a small inward tolerance change in the primal proposals. Certify the displayed measures against the original limits. A small rescaling of proposed coefficients can give a strictly positive slack for the outward certificate. For a separating witness one may decrease the innermost coefficient. Record the checks after any adjustment. Solver status, a dense grid or a positive value at every sampled rate is insufficient as evidence on the whole rate interval.

Store all reported rates, masses, coefficients, validated interval endpoints, convergence diagnostics and failures. Require nonnegative measures supported within $B$ and all ring intervals satisfied in the directed check. Require the gap between each feasible example and the corresponding outward bound to be no greater than $10^{-4}$ times the larger of 1 km³ and the example volume. Distinguish feasibility from whether both extrema meet this accuracy requirement. Withhold unverified endpoint or ratio comparisons. Preserve failed attempts and any contradictions between a primal example and a separating witness.

## Controls

1. Compare the registered mean formula to direct angular averages in thickness units on every ring, using at least 512 equally spaced bearings. Check the exact disk radius against the original projection and the pulse totals by independent positive radial quadrature. Require relative agreement within $10^{-9}$.
2. Verify $F$ by independent radial quadrature at rates $0,10^{-12},10^{-8},10^{-4},1/300,1/3$ in km$^{-1}$, within $10^{-9}$ relative. Include the uniform field and compare finite differences of its limiting derivatives against the integral moments. Use analytic manufactured one- and two-component examples, a deliberately incompatible outward increase and a witness positive at sampled endpoints but negative inside. Check that the interval test rejects the latter. Verify all reconstruction and primal-dual checks before interpreting the suite.
3. Require compatible results when assumptions are relaxed. Adding rings cannot convert a proven contradiction into a feasible law. Increasing tolerance or the scale ceiling cannot invalidate an earlier feasible example. For nested feasible problems the interval cannot shrink upon relaxation. Test these implications using the numerical brackets, allowing only overlapping numerical uncertainty. Check that known generating mixtures pass their specified observation intervals whenever the true rates lie inside $B$.
4. Archive the full input and certificate digests, source revisions, tested environment, effort, exact status counts and replay commands. Investigate numerical exceptions. Record any protocol change before exposing affected results. Report the costs of the long-scale assumptions and of incomplete ring coverage separately from the effects of a specific reconstruction model.
