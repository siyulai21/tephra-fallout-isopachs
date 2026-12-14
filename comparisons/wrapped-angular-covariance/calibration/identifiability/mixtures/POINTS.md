# What can a set of isolated readings say about volume?

The [bearing study](BEARINGS.md) optimizes a worst case over reports. Here the reports themselves are fixed. Under two explicit smoothness assumptions the compatible volumes form an interval with calculable endpoints. Even a single site per radius can constrain volume, **provided** one can independently justify both assumptions. This deduction uses no field fits.

Use the same equal-area disk and units as [the log-slope study](SLOPES.md). Assume jointly measurable positive thickness $T$ on $0<r<D$, and the following bounds.

* At each radius the angular variation satisfies $|\log T(r,\theta)-\log T(r,\theta')|\le K d(\theta,\theta')$ for known finite $K\ge0$, where $d$ is shortest distance in radians.
* For $M(r)$, the arithmetic mean over the full circle, require $e^{-\beta(s-r)}M(r)\le M(s)\le e^{-\alpha(s-r)}M(r)$ for $0<r\le s<D$, with known $0\le\alpha\le\beta<\infty$ per projected kilometre.

There is **no** analogous radial bound on the thickness along a particular bearing. Both restrictions are sensitivity assumptions. In particular a rising radial mean violates the second. Coordinates and vent are treated as known.

Suppose a finite nonempty set of readings constrains thickness in cm at each positive interior radius $r_i$ and bearing $\theta_{ij}$ by closed intervals $[\ell_{ij},u_{ij}]$. Require $0\le\ell_{ij}\le u_{ij}$, finite $\ell_{ij}$ and $u_{ij}>0$, allowing $u_{ij}=\infty$. For example a known deterministic error $|T-y|\le\epsilon y+a$ gives $\ell=\max(0,(1-\epsilon)y-a)$ and $u=(1+\epsilon)y+a$. A one-sided bound needs only its appropriate endpoint. A reported zero is compatible only if the upper bound permits positive thickness. Group sites at exactly equal radii, keeping every repeated bearing in that circle's constraints, and sort the distinct radii. A random detection mechanism cannot automatically be replaced by a deterministic interval.

## Two successive envelopes

**First work on each circle.** Form the profiles

$$
l_i(\theta)=\max_j \ell_{ij}\,e^{-K d(\theta,\theta_{ij})},\qquad
h_i(\theta)=\min_j u_{ij}\,e^{K d(\theta,\theta_{ij})}.
$$

If $l_i(\theta_{ij})>u_{ij}$ anywhere, the constraints conflict. Otherwise $l_i\le h_i$ everywhere by the triangle inequality. When positive and finite, each profile satisfies all the site bounds. The multiplicative comparison uses the same positive factor $e^{Kd(\theta,\theta')}$ for all candidates, so maxima and minima preserve it. Let $a_i,b_i$ be the respective angular means. All positive means in $[a_i,b_i]$ are attained by convex combinations of the two profiles. If $l_i=0$ or $h_i=\infty$ identically, scale the finite positive profile down or up, respectively. If both are vacuous use constants.

**Then work in radius.** With $x_+=\max(x,0)$, form

$$
m(r)=\max_i a_i\,e^{\alpha(r_i-r)_+-\beta(r-r_i)_+},\qquad
p(r)=\min_i b_i\,e^{\beta(r_i-r)_+-\alpha(r-r_i)_+}.
$$

The constraint $m(r_i)\le b_i$ at every radius is necessary. It implies $m\le p$ everywhere since the radial rate inequalities propagate limits between any two radii. Both envelopes obey those inequalities when positive and finite. Thus they give admissible means, as does any convex combination. With one vacuous radial envelope scale the other down or up. If both are vacuous, scale $e^{-\alpha r}$ to any desired positive volume. A constant mean in this last case would fail for $\alpha>0$. Write $V(f)=2\pi\,10^{-5}\int_0^D r f(r)\,dr$ in km³. With an optional volume floor $V_0\ge0$, the **exact identified set** is

$$
[V(m),V(p)]\ \cap\ (0,\infty)\ \cap\ [V_0,\infty).
$$

A failed test above or an empty intersection means incompatibility. If the positive finite endpoints are $A,B$, the single estimate $\sqrt{AB}$ has the best possible worst-case multiplicative factor $\sqrt{B/A}$. The same statement holds using the infimum and supremum if the endpoints are open. A zero infimum or infinite supremum defeats every finite multiplicative guarantee.

The angular and radial integrals here are elementary. Split the bearing circle at all sites and their antipodes and the radial line at all observing radii. On each piece the log candidates are linear, so one can split again at pairwise crossings and integrate one exponential per piece, times $r$ for the area integral. Identical lines can be assigned either way. Zero and infinite profiles are handled separately.

### Realizing the bounds at the vent and antipode

The envelope argument is necessary on the punctured equal-area disk. To realize a chosen admissible radial mean on that disk, choose an angular profile of the prescribed mean at each observed radius and divide it by that mean. Interpolate these positive, mean-one profiles linearly in radius. Multiplication by the chosen radial mean then satisfies all constraints. In particular angular inequalities are preserved by convex combinations.

For a field continuous at **both poles** of these coordinates, add the constant profile one at the vent and at the rim before interpolation. The bounded log slope ensures finite positive limiting means at both endpoints. The normalized interpolation converges uniformly to one there, so the resulting thickness is continuous even after identifying all directions at the antipode. This establishes existence of an extension for every compatible volume. An arbitrary admissible field on the punctured disk need not extend. For instance a fixed nonconstant angular profile with angular log slope at most $K>0$, multiplied by any admissible radial mean, retains different directional limits. For any $K>0$, inserting either a constant one or a nonconstant mean-one admissible profile in an unsampled gap preserves every report and the volume, yielding different continuous maps.

### Strict reporting limits

For a strict bound, first check whether **any** field satisfies every strict inequality together with the other constraints. Equivalently, for some $\eta>0$ increase every strict lower limit by $\eta$ cm and decrease every strict upper limit by $\eta$ cm, then pass the closed tests with nonempty volume set. This equivalence uses a finite number of readings. If strict feasibility holds, the infimum and supremum coincide with those for the original closed intervals. Mix any closed feasible field with arbitrarily small positive weight on the strictly feasible field. The field and its full-circle mean preserve every required inequality.

There is also a direct finite test for attainment, including a finite endpoint. For a candidate positive finite volume perform the proportional interpolation between $m$ and $p$ giving that volume, then interpolate between $l_i$ and $h_i$ to give the resulting mean at each observed circle. Use the scaling rules above for vacuous endpoints. Test all the strict inequalities on these profiles.

A strict failure there is forced. At an endpoint of the original untruncated closed volume range, equality of the volume integrals and radial continuity force the corresponding extremal mean everywhere. At an interior volume, the interpolated mean is strictly between the radial envelopes except at coincident values. Consequently a ring mean equal to $a_i$ or $b_i$ is forced in either case. At a forced angular mean endpoint, continuity and equality of the angular integrals likewise force the extremal profile. Otherwise the angular interpolant lies strictly between the angular envelopes wherever they differ. Thus any failed strict bound at a site also fails for every field with this volume. The verdict is constant on the open volume range. Test the endpoints separately and retain the volume floor, which may itself lie inside that range.

For example, one observation $0<T<1$ cm with $K=\alpha=\beta=0$ and no positive volume floor gives the open interval $(0,\pi\,10^{-5}D^2)$ km³. Neither endpoint is possible. Treating an upper limit as inclusive could change the feasibility decision when the lower volume requirement is exactly the supremum.

## One site per radius

Set $x=\pi K$. For one reading at each distinct radius, $a_i=\ell_i Q$ and $b_i=u_i P$ with

$$
Q=(1-e^{-x})/x,\qquad P=(e^x-1)/x,\qquad P/Q=e^x
$$

and $P=Q=1$ at zero. With closed bounds and no positive volume floor, the smallest compatible angular bound is therefore

$$
K_{\min}=\frac1\pi\max\left(0,\ \max_{i,j}
\left[\log(\ell_i/u_j)+\alpha(r_i-r_j)_+-\beta(r_j-r_i)_+\right]\right).
$$

Indeed this is exactly the radial feasibility test after division by $Q$. Ignore terms with $\ell_i=0$ or $u_j=\infty$. The empty inner maximum is $-\infty$. A positive volume floor also requires $V(p)\ge V_0$. The inner maximum can be evaluated after sorting radii by keeping running maxima of $\log\ell_i+\beta r_i$ to the left and $\log\ell_i+\alpha r_i$ to the right. No bearing occurs in the formula. Distinct sampling radii permit the angular profiles to change arbitrarily rapidly in between.

At fixed $K$ one can instead test candidate slope bounds. Even for several sites at a common radius, once the angular tests pass, each pair $r_i<r_j$ requires exactly

$$
\beta\ \ge\ \frac{\log(a_i/b_j)}{r_j-r_i},
\qquad
\alpha\ \le\ \frac{\log(b_i/a_j)}{r_j-r_i}.
$$

Drop a condition involving a zero lower mean or infinite upper mean. Together with $0\le\alpha\le\beta$ and the volume floor test, these are sufficient. A negative upper limit on $\alpha$ rules out even monotone thinning at that angular bound.

The statement concerns the **smallest** $K$ compatible with the observations. It provides no upper bound on the actual $K$. At larger $K$, the untruncated lower and upper volume endpoints scale with $Q$ and $P$, respectively. Even where every site has an exact positive reading, letting $K$ grow without bound drives the upper endpoint to infinity.

Two exact readings of 1 and 4 cm at distinct radii with $\alpha=\beta=0$ illustrate the limitation. The required $K$ is $\log(4)/\pi$ no matter how small their radial separation or how close their bearings. At a common radius, bearings a distance $d>0$ apart require $K\ge\log(4)/d$ by the angular inequalities. Equality is attained by a distance cone about the higher site. At identical coordinates the two readings are inconsistent for every $K$. The sharp change arises from the absence of a bound on how a directional pattern changes in radius. It cautions against equating mathematical compatibility with physically credible interpolation.

[Manufactured checks](../../../../../tests/test_calibration_point_intervals.py) compare the one-site formula against all ordered pairs, exercise repeated radii and complementary gaps, integrate an interpolated profile, and check strict endpoint and vacuous cases. These are mathematical examples. Actual readings can have correlated errors, local bed variability and uncertain positions. No particular smoothness constants or deterministic reading intervals are implied for the catalogue.
