# Which complete threshold maps can constrain the unseen volume?

[Original tail family](../PLAN.md) · [Field definition](../../../DESIGN.md) · [Known-profile reconstruction results](../../../synthetic/RESULTS.md)

## Question and exposure

In the [earlier thought experiment](../PLAN.md), all values through 550 km and every contour at or above 0.5 cm can agree while volume varies. How much can a lower visibility threshold help? Retain the earlier profile family, anchored inner field, WGS84 equal-area disk and deterministic layout conditions. Compare eight visibility thresholds at exactly 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005 and 0.001 cm. Can **every** admissible field be recovered within a multiplicative factor of 1.10?

The family and thresholds are deliberate examples. The analytic shapes, survey layouts, previously published evidence on survey limits and all 252 reconstructed volumes and scores were available when specifying this extension. The appeal of lower levels comes partly from the diffuse volume error in those tests. The eight thresholds, single-contour pair and numerical search were written down before inspecting the separate 550 and 650 km tail calculations. Those results were available at registration, including the extent of the 288 realized stations and the earlier volume ranges. No result from the eight-level experiment was available. None of these observations provides evidence that the assumed rates or broad angular law hold for a real eruption. This exercise uses no field survey, new locations, regression fits or random numbers.

A **complete threshold map at $t$** means the locations and exact thickness of **every** point in the entire projected disk at which $T\ge t$, with all remaining points known to be below $t$. Equivalently it supplies the nested superlevel sets $\{T\ge u\}$ for every real $u\ge t$. Thickness at a visible point is the supremum of levels containing it. A single traced boundary, even with its filled footprint, is a different observation. Compare that weaker case separately.

## Class of fields

Write $R=550$ km and $D$ for twice the authalic radius. The exact nominal thickness in centimetres through $R$ agrees with the diffuse deposit. The original model and station locations are as in the [tail protocol](../PLAN.md). Shared survey noise and omissions conditional on the known inner field convey no additional information about the exterior.

Use its same $G_{K,a}$ angular multipliers on all radii. Put

$$
T(r,u)=N(r)G_{6,b}(r,u)+M(r)G_{0.8,b+52^\circ}(r,u)
$$

with $N=M_{28}$ fixed everywhere, $M=M_{1250}$ through $R$, $m_0=M(R)$, and

$$
\alpha=1/2500\le -(\log M)'\le 1/625=\beta
$$

almost everywhere on $[R,D]$. The log profile there is absolutely continuous. The rate bounds concern the broad radial mean only and have units of inverse projected kilometres. Derivative jumps are permitted. The broad and narrow angular laws, including both bearings and the concentration taper, are known. There is no renormalization of the exterior when its attenuation is changed. Let $c=2\pi\,10^{-5}$, so $c\int rM(r)\,dr$ gives bulk km³.

For either angular term $k=Kr(1-r^2/D^2)/(r+15)$. At fixed bearing,

$$
|(\log G)'|\le 2 |k'|\le 2K(15/R^2+2/D).
$$

The first inequality holds since the logarithmic derivative of $I_0(k)$ is a weighted mean of cosines. The second follows by the product rule. Check both strict inequalities $2(0.8)(15/R^2+2/D)<\alpha$ and $2(6)(15/R^2+2/D)<1/28$. Consequently **every radial ray** outside $R$ is strictly decreasing in both components. Neither a secondary maximum nor a direction rotating arbitrarily with radius is covered.

## Reducing an exact observation to one unseen onset

Suppose two fields give the same information. At each visible radius some bearing reaches threshold, so the exact $T$ there determines $M(r)$ by subtracting the known narrow term and dividing by the positive broad angular multiplier. The radii with any visible point beyond $R$ form an interval, by strict decrease of every ray and compactness of the circle. If visibility extends to $D$, the whole volume is known. Otherwise let $x$ be the last such radius, or $R$ when none exists. The fields share their entire profile through $x$. Continuity forces $\max_u T(x,u)\le t$, including $x=R$ when no exterior point is visible. When $R<x<D$ this maximum equals $t$.

Conversely, **any** two fields sharing their profile through $x$ with $\max_u T(x,u)\le t$ give the same complete map. Even a point exactly at the threshold at $x$ is shared and all later values are strictly lower. Equality of the maximum with $t$ is unnecessary for this direction. In particular a proposed indistinguishable pair can have a last visible radius smaller than its common join. This observation permits maximizing over admissible joins rather than enumerating all possible maps.

For $R\le x<D$, the endpoint $m=M(x)>0$ is feasible for such a pair exactly when

$$
m_0e^{-\beta(x-R)}\le m\le
\min\!\left\{m_0e^{-\alpha(x-R)},\,
q_t(x)\right\},\qquad
q_t(x)=\min_u\frac{t-N(x)G_{6,b}(x,u)}{G_{0.8,b+52^\circ}(x,u)}.
$$

If the interval is empty, that onset cannot give the required pair. Necessity follows from integration of the slope limits and the threshold constraint. Sufficiency follows from the profiles below.

## Sharp worst ratio

Measure volumes in units of $c$ for the next calculation. Let

$$
C=25/c+\int_0^R r M_{1250}(r)\,dr ,
\qquad
A_\tau(x)=\int_x^D r e^{-(r-x)/\tau}\,dr .
$$

$C$ includes the narrow pulse **over the entire disk**. Write $A_s=A_{2500}$, $A_f=A_{625}$. At fixed $x,m$ the smallest common interior broad mean on $[R,x]$ is

$$
m_*(r)=\max\{m_0e^{-\beta(r-R)},\,m e^{\alpha(x-r)}\}.
$$

The first lower bound propagates the fastest allowed decay from $R$. The second uses the slowest allowed decay back from $x$. The maximum is continuous with the two required endpoints and changes slope from $-\beta$ to $-\alpha$ on the log scale. Its switch is

$$
y=R+\frac{\log(m_0/m)-\alpha(x-R)}{\beta-\alpha}.
$$

The minimum common interior reduces the denominator of the ratio without changing the volume difference. Extend the smaller field at rate $\beta$ and the larger at $\alpha$ after $x$. Both stay strictly below threshold outside the join. With

$$
B(x,m)=\frac C m+\int_R^x r\max\{(m_0/m)e^{-\beta(r-R)},e^{\alpha(x-r)}\}\,dr ,
$$

the exact maximum ratio of larger to smaller volume at the join is

$$
K(x,m)=\frac{B(x,m)+A_s(x)}{B(x,m)+A_f(x)}.
$$

$B$ decreases with $m$, so $K$ increases with $m$ for $x<D$. At fixed $x$ use the upper feasible endpoint. Let $K_t$ be the supremum over feasible joins, including ratio one if no unseen tail is possible. The lower and upper constructions prove sharpness, even when the numerical bounds below do not coincide. The best uniform multiplicative factor is $\sqrt{K_t}$. For each observed map recover the broad profile through the last visible $x$ (using $R$ when the exterior is entirely hidden). Integrate the known interior and the two extremal continuations from its actual endpoint $m$ to obtain the compatible limits. At $x=D$ take the known total twice. Their geometric mean attains the minimax factor. Conversely no point estimate can beat the geometric-mean factor on a pair with identical information. The lower bound also applies in expected absolute log error as $\frac12\log K_t$ by the triangle inequality. Lowering $t$ can only reduce $K_t$ since it adds information.

## What survives without either angular or radial laws?

Let $V_{\rm seen}$ be the integral over the union of the known inner disk and the visible set, already converted to km³. Let $A$ be the remaining area in km². For a nonnegative measurable thickness field the complete threshold map gives
$$
 V_{\rm seen}\le V\le V_{\rm seen}+10^{-5}A t,\qquad A\le \pi(D^2-R^2).
$$
Only the right endpoint is strict if $A>0$. One can set any constant below $t$ in the hidden region, so these bounds are sharp without further restrictions. If an independently justified lower limit is $V_0>0$, the worst ratio between two compatible fields is at most $1+\pi\,10^{-5}(D^2-R^2)t/V_0$. This uses the upper bound on the difference divided by the smaller volume. As a check, take $V_0=25$ km³ in nominal units. At $t=0.001$ cm even the full-Earth area gives a difference below 5.11 km³ and a multiplicative factor below 1.10. The required map would have to resolve **all** values at or above 0.001 cm and know that every remaining point is below that level. The guarantee assumes exact registration, scale and footprint coverage.

**Finitely many exact nested footprints.** For this separate observation type let $0<t_1<\dots<t_J$ be the only levels mapped. The supplied areas must be those of the filled superlevel sets outside the known disk. A curve without its topology and inside labels is insufficient. Take $a_0$ the area below $t_1$, $a_j$ the area from $t_j$ inclusive up to $t_{j+1}$ exclusive, and $a_J$ the area at or above $t_J$. Assuming an independent finite ceiling $T_{\max}\ge t_J$, the unseen exterior volume, divided by $10^{-5}$, has sharp infimum and supremum
$$
 \sum_{j=1}^J t_j a_j,\qquad
 \sum_{j=1}^J t_j a_{j-1} + T_{\max} a_J.
$$
Here the unknown quantity is the entire exterior integral, including visible bands. On each band use its lower endpoint for the minimum, and approach its upper endpoint from below unless it is the top band where $T_{\max}$ is admissible. The upper limit is unattained if any strict upper band has positive area. Without a justified ceiling and with positive area at or above the last level, no finite upper limit follows. A separate floor on volume intersects this range. These rectangle rules assume only measurable nonnegative fields and exact areas, without a shape restriction. A finite number of levels leaves uncertainty within the bands in addition to the subthreshold contribution. An interpolated area estimate with rounding or registration uncertainty requires a different calculation.

## A single contour and a common scale error

**One contour.** Keep the known inner field and every complete contour at or above 0.5 cm. Add just the exact filled footprint at **0.001 cm**. Compare a pair which, starting at $R$, follow rates $\beta,\alpha$ and $\alpha,\beta$ in that order for two successive intervals of 1,500 km each. Beyond $R+3000$ both follow rate $\beta$. Their endpoint values agree. On the potentially different annulus the broad term alone is at least

$$
m_0\exp[-1500(\alpha+\beta)]\,\exp(-0.8-0.8^2/4)
$$

since $I_0(k)\le e^{k^2/4}$. Require this to exceed 0.001 cm, and require the common upper bound from the earlier study at $R$ to be below 0.5 cm. The annulus then belongs entirely to both lower footprints and neither higher one. Everywhere else the two fields agree. Evaluate both volumes and their guaranteed lower bound on the minimax factor. This is a witness only. A single threshold footprint need not always lose useful information. Where its edge crosses a circle the known angular law and boundary equality can identify that radius's mean.

**Common scale.** In an additional sensitivity let the entire nominal field, all supplied depths, limits and contour levels be in reported units. Physical thickness equals nominal thickness times a single unknown $g\in[1-\epsilon,1+\epsilon]$. Use $\epsilon=0.05,0.10$. The reporting process and all laws stated above hold in nominal units. The rates in kilometres are unchanged. The known 25 km³ narrow volume and mean amplitude are then **nominal** values too. No independent reference thickness or amplitude is supplied. For each observed map the same $g$ multiplies every candidate physical volume under that calibration. Since different true calibrations can give the identical reported map, the worst ratio increases by exactly $(1+\epsilon)/(1-\epsilon)$. The factor increases by its square root. With 10% uncertainty, even exact nominal volume cannot give factor 1.10. If any positive thickness is known in true units and exactly measured in reported units, that common scale is identified, and this argument for irreducible uncertainty no longer applies.

## Certifying the comparison

Use the previous directed arithmetic and disk normalization. Recheck its source and decision identities before any numerical threshold study. Require the previous receipt SHA-256 `a72784a8001a23e6cfc67c4c7d35b6e59ba12169e79c8ee72f51bbac3c387076` and station roster SHA-256 `abb9695582128f9234c95304af6dee7d772b7e359ac8843a32fc66f1f41de81e`. Require the real-radius arguments above separately from binary64 controls. The following bracket avoids optimizing on angle. Define

$$
G(x)= e^{k(x)}/I_0(k(x)),\qquad
k(x)=0.8x(1-x^2/D^2)/(x+15).
$$

The largest broad angular multiplier is $G(x)$. The narrow term is nonnegative and at most $N(x)e^6/10$. Hence
$$
(t-N(x)e^6/10)/G(x)\ \le q_t(x)\ \le t/G(x).
$$

The left inequality requires a nonnegative numerator, since it replaces a positive angular multiplier in the denominator by its upper bound. Require $N(R)e^6/10<0.001$ cm before using it. This covers the full tested range by monotonicity. If the condition fails, omit that lower bound and record the failure. The upper bound uses the broad axis directly. For nonnegative $k$, $e^k/I_0(k)$ increases. Evaluate $I_0(k)=\sum_{n\ge0}(k^2/4)^n/(n!)^2$ at each endpoint for $k\le0.8$. Sum through $n=19$, enclosing the remainder by the first omitted term divided by $1-0.16/21^2$. Use exact decimal constants, directed positive denominators, and at least 50 decimal digits.

**Upper.** Partition $[R,D]$ into 1,024 equal closed cells in normalized distance $(x-R)/(D-R)$. For a cell $[a,b]$ use an upper $m^+$ at least as large as every feasible $m$ in that cell, taking the smaller of $m_0e^{-\alpha(a-R)}$ and $t$ divided by a lower bound on $G$. A valid lower argument for $G$ is $0.8a(1-b^2/D^2)/(a+15)$, floored at zero. Exclude the cell only when $m^+<m_0e^{-\beta(b-R)}$ is established.

For every other cell $B(x,m)\ge B(a,m^+)$ by monotonicity in both arguments. To lower-bound $B(a,m^+)$ integrate the first branch through any $y\in[R,a]$ and the second after it through $a$. The formula for $y$ above, clipped to the interval with a downward bound for $a$, suggests a tight split even if $m^+$ itself is incompatible. The inequality holds for every chosen split. Use

$$
A_s(x)\le e^{\alpha(b-a)} A_s(a),
\qquad
A_f(x)\ge e^{-\beta(b-a)} A_f(b).
$$

These follow by enlarging or shrinking the integration range. Use exact $A_f(D)=0$ for the final cell. Substitute the same lower $B$ in numerator and denominator, the upper $A_s$ and lower $A_f$. This increases the ratio. Take the largest retained upper or one, whichever is larger.

**Lower.** At each cell's left endpoint choose a switch in $[R,a]$ giving an attainable profile fast through the switch then slow through $a$. Use $m_0 e^{-\alpha(a-R)}$ capped at $(t-N(a)e^6/10)/G(a)$ as the target endpoint, and the earlier inverse switch formula. Select the slowest profile at $a$ if already eligible. Otherwise round the inverse switch safely upward and verify its feasibility directly. Skip an unavailable candidate while recording the reason. Require the maximum-thickness upper based on $N(a)e^6/10+mG(a)$ to be at most $t$ at the join. Integrate the common interior and both extreme exteriors. Keep the largest lower factor including the trivial one. Preserve the switch, join and bounds for each winning witness and the controlling upper cell. Compare on the same fixed grid for all thresholds. There is no adaptive refinement, extra tested threshold or fitted calibration. Tighten the marginal bounds by the proven order across thresholds while preserving the unadjusted bounds.

**Checks and reporting.** Test the exponential integrals including zero-length intervals, both branches of a switch, the limit at the rim, the angular series and hand-built compatible and incompatible endpoints before comparing the assigned thresholds. Recompute each retained best witness and both single-contour profiles by independent binary64 scalar integration separated at the known joins. Require agreement within $10^{-7}$ km³ with the analytical volumes. Check the $t=0.5$ bounds against the earlier exact pair at $R$ and the 10% scale-only obstruction by rational arithmetic. Inspect every output for inverted or missing limits. Preserve all failed controls and withhold any dependent conclusion. Report every threshold and scale, the raw and tightened factors and whether the uniform factor 1.10 is established, impossible or unresolved. Status uses the upper limit at or below 1.10 for established and the lower limit strictly above 1.10 for impossible. Report a separate status on the isolated contour witness. Avoid converting these nominal thresholds into field detection requirements or making any claim about uncertain boundaries, spatial resolution, unknown local scale or a different eruption.
