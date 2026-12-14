# What can every mapped contour above a threshold miss?

[Analytic test fields](../../DESIGN.md) · [Earlier two-field experiment](../README.md) · [Slope assumptions](../mixtures/SLOPES.md)

## Exposure and question

This is a separate, retrospective extension of the registered diffuse example. The analytic shapes, approximate range of realized outer radii, their known volumes, the earlier contour integration study, the earlier indistinguishability calculations and the numerical completion status of the prospective trials were visible. The question and choice of 550 km were proposed after the scores had been generated privately, **before inspecting any prospective score or forecast**. The analytical study needs none of those outputs. It leaves the prediction tests, their truth sets and scoring rules unchanged.

The original two-field comparison varied an attenuation length everywhere. That changed the thickness inside the survey. Here give the observer **the exact entire inner field**, all station reports in every arm and every threshold footprint above a fixed level. Ask whether distinct bulk volumes can still give exactly those same data. The price of exact agreement is that the alternative fields may change their radial attenuation outside the observed region. The model of what can be hidden is deliberately explicit. Neither the rates nor the radial switch have physical validation for a real eruption.

## Fixed fields and observing experiment

Use the WGS84 authalic disk of the [registered construction](../../../../../benchmarks/wrapped_angular/calibration_design.py) at latitude 47°. Write $r$ for equal-area radius in projected kilometres, $D$ for twice the authalic radius and $u$ for bearing clockwise from north. A unit of thickness is 1 cm and integrated bulk volumes are in km³.

Keep both original angular multipliers

$$
G_{K,a}(r,u)=\frac{e^{k(r)\cos(u-a)}}{I_0(k(r))},
\qquad k(r)=K\frac{r(1-r^2/D^2)}{r+15}.
$$

They average to one at every radius. For $L=28,1250$ km put

$$
P_L(x)=1-(1+x/L)e^{-x/L},\qquad
M_L(r)=\frac{25\times10^5}{2\pi L^2P_L(D)}e^{-r/L}.
$$

Write $b$ for the known reference bearing. The field is

$$
T(r,u)=M_{28}(r)G_{6,b}(r,u)+M(r)G_{0.8,b+52^\circ}(r,u).
$$

The first pulse is entirely known. Through radius $R$ the second has $M=M_{1250}$. Beyond $R$ assume that $\log M$ is absolutely continuous on $[R,D]$ with the known boundary value and

$$
1/2500\ \le\ -(\log M)'(r)\ \le\ 1/625
\quad\text{a.e.}
$$

All rates are per projected kilometre. The restriction is on the **mean of the broad component**. A new distal peak, a different angular pattern or different rates could invalidate any upper limit. The narrow component stays normalized to 25 km³ over the complete disk. The broad component is anchored to its original central amplitude, **without renormalization after extension**. Holding its original total fixed would supply the very quantity to be inferred.

At fixed $R$ give the observation procedure the following information.

* All values on the closed disk $r\le R$, including the two known components and their law there.
* Exact superlevel sets $\{T\ge t\}$ for every $t\ge0.5$ cm, throughout the disk. This includes all four thresholds 0.5, 1, 8 and 32 cm. It also gives exact threshold memberships on the two numerical evaluation grids. It does not give the subthreshold grid values or integrals.
* All 96 potential report positions in each of the three layouts, whether inspected or omitted. Permit the entire joint noisy transcript, the original omissions and every reported bound. Noise can be redrawn as often as desired at the same sites under the specified common law. Site selection and reporting use only the layouts, common ancillary randomness and field values at these sites. The outer continuation is hidden. Knowing a globally fixed pulse law, the true total, the generator label identifying that law or any direct additional observation of the remote tail would define a different experiment.

Fix $R=550$ and 650 km separately. The former is for the three realized layouts. Check the latter for every possible placement in the stated ring recipe with the same 47° chart, including its six-decimal coordinate rounding. The unrounded outer radius may approach $512e^{0.18}$ km. The small set of realized positions does not bound that design allowance. Numerical conditioning limits and posterior recovery play no role in this thought experiment.

## Hidden thickness and visible control

At $r\ge R$ both means are bounded by their boundary values. The power series gives $I_0(k)\ge1+k^2/4$. The function $e^k/(1+k^2/4)$ is increasing for $k\ge0$ since $1+k^2/4-k/2>0$. Hence every tail value is bounded above by

$$
H(R)=M_{28}(R)\frac{e^6}{10}
      +M_{1250}(R)\frac{e^{0.8}}{1+0.8^2/4}.
$$

Check $H(550)<0.5$ and monotonicity for all larger $R$. This bound is uniform over the allowed rates and over bearings, not an estimate of the actual maximum. Under this condition the complete observed fields and all furnished contour sets agree for every continuation. At $D$ the angular dependence vanishes, yielding a continuous common value across bearings **within** each field. The different fields need not have the same value at that point.

For a countercheck at a finer threshold, compare the fast and slow exterior exponentials defined below at 1,000 km on the broad pulse's axis. Test whether the fast continuation lies below and the slow one above **0.2 cm**, for each $R$, including the 50 km smooth switches below. For the fast case use the same angular upper factors as in $H$. For the slow case ignore the narrow pulse and use $I_0(k)\le\exp(k^2/4)$ from the series, giving a lower multiplier $e^{k-k^2/4}$. Keep any unresolved comparisons. A strict separation at this point would distinguish those alternatives by a perfect lower contour. A noisy detection limit at a remote site would have a different interpretation.

## Sharp volume interval

Let $L=1250$ km. The smallest and largest admissible outer means are $M_L(R)e^{-(r-R)/\tau}$ with $\tau=625$ and 2500 km respectively. Integrating the derivative bounds proves both inequalities, with equality attainable under the stated absolute continuity condition. The resulting volumes are

$$
\begin{aligned}
A_\tau(R,D)&=\int_R^D r e^{-(r-R)/\tau}\,dr\\
&=\tau\big[(R+\tau)-(D+\tau)e^{-(D-R)/\tau}\big],\\
c(R)&=25\,e^{-R/L}/(L^2P_L(D)),\\
V_\tau(R)&=25+25P_L(R)/P_L(D)+c(R)A_\tau(R,D).
\end{aligned}
$$

Write $V_-=V_{625}$ and $V_+=V_{2500}$. Every intermediate volume occurs, for example by varying $\tau$ continuously. Equivalently a convex combination of two positive admissible means preserves the derivative bounds by averaging the two rates with weights proportional to those means. The reference $\tau=L$ must reproduce 50 km³ for every radius. A join at $D$ leaves no outer region.

The two endpoints have the same observation law. More strongly, using the same noise and survey randomization gives the very same input transcript for every intermediate volume. With absolute log error as loss, the point estimate $\sqrt{V_- V_+}$ has worst multiplicative factor

$$
B(R)=\sqrt{V_+(R)/V_-(R)}.
$$

No method can do better. The endpoint errors on the log scale sum to at least $\log(V_+/V_-)$ for each possible estimate, hence also in expectation. With randomization or noise, at least one endpoint incurs a multiplicative error of at least $B(R)$ with probability at least one half. This compares the larger of estimate over truth and truth over estimate. $B=1.10$ corresponds to the interval $[V/1.10,1.10V]$.

If a method reports a closed interval with at least 95% coverage under every admissible field, it must contain both endpoints with probability at least 90% under this shared law, by the union bound. By integrating coverage over log volume, the expected log width is at least $0.95\log(V_+/V_-)$. An interval with a nonpositive lower endpoint and positive upper endpoint is assigned infinite log width. The statement concerns honest repeated coverage over this class, not a credibility level within a selected prior.

Finally,

$$
V_\tau'(R)=c(R)(1/\tau-1/L)A_\tau(R,D).
$$

The fast value increases and the slow value decreases strictly for $R<D$. The requirement $B(R)\le1.10$ therefore has a unique first qualifying radius provided $B(550)>1.10$. Find the first integer radius at or above 550 km satisfying the bound, checking both that radius and its predecessor. Otherwise report the boundary result. Every radius in this comparison includes the realized surveys. It is the radius of a **perfectly known disk**, with all other assumptions retained. One distant measurement would not supply that information.

## Smooth joins and uncertain onset

The endpoint log slopes jump at $R$. If instead the continuation is required to join the known pulse smoothly through every derivative there, neither hard endpoint is attained for $R<D$. Attaining an endpoint forces that entire exponential by continuity and equality of integrals, contradicting the inner derivative. The bounds are still sharp as an infimum and supremum.

For $w>0$ and $J\ge R$ choose $\eta\in C^\infty$ equal to zero on $(-\infty,0]$, to one on $[1,\infty)$, increasing in between, with $\eta(x)+\eta(1-x)=1$. For instance divide $h(x)$ by $h(x)+h(1-x)$ with $h(x)=e^{-1/x}$ on $x>0$ and zero elsewhere. Use the original rate through $J$ and then

$$
-(\log M)'(r)=1/L+(1/\tau-1/L)\eta((r-J)/w).
$$

Relative to the hard switch at $J$, the change in log mean is

$$
(1/\tau-1/L)\int_J^r[1-\eta((s-J)/w)]\,ds.
$$

The integral is between zero and $w/2$, equal to $w/2$ from $J+w$ onward if that radius is in the disk. Thus the inner volume through $J$ stays fixed while the outer volume is multiplied by a factor between 1 and $\exp((1/\tau-1/L)w/2)$, ordered according to the sign. Report these bounds also for $w=50$ km and both assigned join radii. This establishes an attainable **lower** limit on the ambiguity with a smooth change of that duration, without claiming the interval formula itself is sharp for a fixed width. Smoothness here concerns the radial join. It imposes no differentiability at the two polar coordinate singularities.

With onset unknown in $[550,650]$ and arbitrary admissible attenuation after onset, all hard continuations are allowed by the earliest onset, so its endpoints remain sharp when only the first 550 km are known. For the two prescribed smooth ramp families at fixed width, later onset increases the fast-tail field and decreases the slow-tail field pointwise, since $\eta$ increases. Hence for any common $J$ in that interval the two 650 km formulas give conservative lower limits on separation. This uncertainty calculation gives the observer the original 550 km disk. Giving the exact disk through 650 km separately imposes its original 650 km boundary data.

With $J=R$ and $w\downarrow0$, smooth continuations converge uniformly to the hard extrema on this finite disk. Convex combinations of smooth profiles show that all open-interval volumes occur. The minimax worst loss as a supremum is unchanged. The probability assertion about a fixed endpoint transfers to any factor strictly smaller than $B(R)$ using sufficiently separated attainable profiles. For closed intervals with uniform coverage, the endpoint inclusion statements pass to limits under the common data law. Pointwise, containing infinitely many terms of a convergent volume sequence implies containing its limit. The expected width inequality follows on the open interval as well.

## Numerical protocol

Use no estimator outputs, fitted contours or new random numbers. Archive a self-contained calculation under this directory and record exact source and input digests. Retain every failed control and withhold any claim relying on it. All decisions use the following forward bounds.

1. Enclose the ideal WGS84 disk from $a=6378.137$ km, $f=1/298.257223563$, $e^2=f(2-f)$ and $D^2=2a^2(1+(1-e^2)\operatorname{atanh}(e)/e)$. Reconstruct the chart's axis scale $s$ using the [authalic area formula](https://github.com/siyulai21/tephra-fallout-isopachs/blob/8d94fc059fb97d7c1b5330801848731edc29dcab/src/empirical_isopach/core/earth.py#L20-L40). Check the source constants against the candidate snapshot by digest. Independently compute the disk and axis using ordinary double-precision numerical integration of the meridional area. Require absolute agreement within $10^{-8}$ km and $10^{-12}$ respectively.
2. Use the [archived input arrays](../../synthetic/inputs.npz) and [design receipt](../../design.json). Select inspected rows for the diffuse field, verify 96 distinct positions per seed, confirm every other retained position is in the corresponding layout and check all complete layouts for equality by station ID. The three layouts give 288 potential positions including those omitted in other arms. Do not count repeated arm or field uses as more stations. Treat stored binary lengths as exact for the verification. For each pair $x,y$ bound $\sqrt{(x/s)^2+(ys)^2}$, and report the maximum per layout and overall. Distinguish this maximum from the design allowance $512e^{0.18}+0.5\times10^{-6}\sqrt{s^2+s^{-2}}$ km including coordinate rounding under the mathematical projection.
3. Verify the angular upper factor at $R=550,650$ and the 1,000 km control. For both $R$ report the full interval $[V_-,V_+]$, the guaranteed multiplicative factor, the expected-width bound, the $w=50$ km smooth enclosures, and the guaranteed factor for the pair of smooth continuations using opposite inner endpoints. Check $R=D$ symbolically. Use monotonicity and integer bisection through 12,742 km, requiring $12742<D$ and a passing upper bracket. If an interval straddles a cutoff preserve it as unresolved.
4. Use outward interval arithmetic with at least 40 decimal digits for the limits. Bound elementary functions by rational convergent series with rigorous remainder or correctly rounded decimal exponential, square root and logarithm with extra outward padding. For the sine and cosine of $47^\circ$ and inverse hyperbolic tangent use alternating Taylor or positive-series remainder bounds and an independently justified rational bracket for $\pi$. The series for $\operatorname{atanh}(x)/x$ after $N$ terms has a tail at most $x^{2N}/((2N+1)(1-x^2))$ for $0\le x<1$. Compare divisions only with strictly positive denominator lower bounds. Keep exact decimal input constants, including rational rates. Do not report a value with more precision than the bounds justify.
5. Before running the assigned comparisons, exercise signs and interval operations on exact controls, unit angular mean by independent 512-point trapezoidal sums at $k=0,0.8,6$ within $10^{-12}$, and the radius derivative and finite-disk integral on a manufactured field. Check both switch signs, zero rate change, arbitrarily thin outer region, and the $\eta$ symmetry and smooth correction on manufactured profiles. On the assigned hard endpoints check the analytical totals independently by scalar numerical integration of $rM(r)$ over the finite disk with the join as a split. Require agreement within $10^{-7}$ km³ for the two chosen radii, the reference length and both ends of the final radius bracket. Keep binary64 comparisons separate from the interval calculations.

The [slope-only comparison](../mixtures/SLOPES.md) studies worst pairs with noisy ring means. Here all fields agree on a complete inner disk, a known narrow component and every superlevel set above the threshold. These stronger observations allow a direct calculation for one specified inner field. None of the conclusions identifies real distal thickness from archival maps.
