# Choosing complete ring radii under uncertainty about exponential thinning

## The question

How accurately could a volume be reconstructed in the **worst case** from a small number of full-circle mean thicknesses? Compare fixed sets of ideal radii, permitting arbitrary nonnegative mixtures of exponential thinning lengths. Seek a pair of different volumes compatible with exactly the same reports and a reconstruction rule whose worst multiplicative error is bounded for **every** compatible report. Register this plan before running the numerical comparisons.

The [earlier calculation](PLAN.md) optimized volume for given reports derived from particular analytical shapes. Its results motivated this question. No field readings, fitted surfaces or sealed model outcomes enter this comparison. A mean over a full circle is a different observation from a thickness at a point, an average over sampled land or the mean within an annulus of positive width. This experiment assumes access to the full angular mean at a precisely known equal-area radius, with all instrument, sampling and aggregation errors already included in its stated tolerance. It cannot establish how many sites are sufficient to estimate such means.

## Physical class and reporting convention

Use projected radius $r$ in km on the equal-area disk of radius $D=12742.014361836948$ km. For a finite nonnegative measure $\mu$ in cm and inverse length $\beta\in B=[1/L,1/3]$ in km$^{-1}$, define

$$
M_\mu(r)=\int_B e^{-\beta r}\,d\mu(\beta),\qquad
V_\mu=\int_B F(\beta)\,d\mu(\beta),\qquad
F(\beta)=2\pi\,10^{-5}\int_0^D r e^{-\beta r}\,dr .
$$

The integral gives bulk volume in km³. Set $1/\infty=0$, so $F(0)=10^{-5}\pi D^2$. The constant-mean contribution over the whole sphere is a limiting stress test. The class restricts angular means. All its members can be realized by axisymmetric fallout fields. Directional data could rule out particular models. The mean itself may not satisfy this assumption for real eruptions.

Assume a known threshold $V_\mu\ge V_0>0$. A report $y_i\ge0$ in cm at radius $r_i$ is admissible when

$$
|M_\mu(r_i)-y_i|\le\epsilon y_i+a,\qquad 0<\epsilon<1,\quad a\ge0.
$$

The fractional term is relative to the **reported** value. Both error terms are deterministic and may act in the same direction on every ring. There is no distribution on errors, rates or volumes. A zero report permits any mean up to $a$. Assuming $a=0$ requires relative accuracy even for vanishingly thin distal deposits. With $a>0$ and no positive lower bound on volume, zero reports allow arbitrarily small positive volumes as well as a fixed positive one, making any finite multiplicative guarantee impossible.

Set $\rho=(1+\epsilon)/(1-\epsilon)$ and $A=(1+\rho)a/V_0$. Write $w_i(\mu)=M_\mu(r_i)$ and $k_i(\beta)=e^{-r_i\beta}/F(\beta)$. Two laws $\mu,\nu$ share a report vector exactly when

$$
w_i(\mu)\le\rho w_i(\nu)+(1+\rho)a,\qquad
w_i(\nu)\le\rho w_i(\mu)+(1+\rho)a
$$

for all $i$. Indeed each compatible report lies in
$[\max(0,(w_i-a)/(1+\epsilon)),(w_i+a)/(1-\epsilon)]$. The two intervals intersect precisely under these inequalities.

## A sharp worst-case ratio

Let $R_*$ be the greatest possible ratio $V_\mu/V_\nu\ge1$ for two laws with common reports. Scaling both down until $V_\nu=V_0$ preserves the inequalities. The normalised mean vector $w(\mu)/V_\mu$ runs over the compact convex hull $C$ of $k(B)$. Integrating against $F\,d\mu/V_\mu$ gives one direction, and a finite convex combination gives the other. Each vector needs at most $n+1$ atoms for $n$ rings. A ratio $r\ge1$ is possible exactly when some $u\in rC$, $v\in C$ satisfy $u-\rho v\le A$ and $v-\rho u\le A$ componentwise. Compactness and the positive lower bound on each $k_i$ give a finite attained maximum. This concerns continuum rates even though each witness may have finite support.

For nonnegative coefficient vectors $x,z$ and scalar $t$, suppose

$$
G(\beta)=(x-\rho z)\cdot k(\beta)\ge1,\qquad
H(\beta)=(\rho x-z)\cdot k(\beta)\le t
\quad\text{on all of }B .
$$

Use $S=\sum_i(x_i+z_i)$, $R=t+AS$ and the explicit report statistic

$$
U(y)=(1+\epsilon)(x-z)\cdot y+a\sum_i(x_i+\rho z_i).
$$

Every admissible field obeys

$$
V_\mu\le \int G F\,d\mu\le U(y)
\le \int H F\,d\mu+(1+\rho)aS\le RV_\mu.
$$

The two middle steps use the report inequalities with the sign of each term. Thus $[\max(V_0,U/R),U]$ contains every compatible volume. The estimate $\max(V_0,U/\sqrt R)$ over- or underestimates by at most a factor $\sqrt R$. In the opposite direction, any two compatible volumes with ratio $r$ force at least a factor $\sqrt r$ for any single estimate on those reports.

The best such upper bound equals $R_*$. For any $r>R_*$ the compact convex set of vectors $(u-\rho v,v-\rho u)$ from $rC\times C$ is disjoint from the closed lower orthant with all coordinates at most $A$. Strong separation gives a nonzero nonnegative normal $(x,z)$ with $r g-h>AS$, where $g=\min_B G$ and $h=\max_B H$. The normal must be nonnegative since the orthant extends to minus infinity in each direction. Since $H-G=(\rho-1)(x+z)\cdot k\ge0$, we have $h\ge g$ and $g>0$. Divide $x,z,h$ by $g$ to obtain a valid upper certificate strictly below $r$. A minimizing sequence at bounded $t+AS$ has bounded $t$ and $S$ because $t\ge1+(\rho-1)S\min_{i,B}k_i$. Passing to a limit gives attainment. The minimax multiplicative factor over deterministic estimates is therefore $\sqrt{R_*}$. For numerical results only directly verified inequalities will be used.

## Analytic controls and what extra rings can change

* A single radius gives exactly $R_*=(\rho\max_B k_1+A)/\min_B k_1$. Use the two extremal rates for the smaller and larger fields respectively. For the upper bound take $x_1=1/\min_B k_1$, $z_1=0$ and $t=\rho x_1\max_B k_1$.
* For $b=1/L$ and innermost radius $r_1$, any design permits the ratio $\rho+A e^{b r_1} F(b)$. Give the smaller law mass $V_0/F(b)$ at $b$. Give the larger $\rho$ times this mass plus $(1+\rho)a e^{b r_1}$ at the same rate. Its difference from $\rho$ times the smaller mean is largest on the innermost ring. With $a=0$, even observing every radius cannot beat ratio $\rho$. With $b=0$ and all radii observed, integrating the report inequalities over the disk gives the matching upper ratio $\rho+A F(0)$. These limits quantify ambiguity due to reporting itself.
* Adding measurements with the same bounds cannot increase the worst ratio. Allowing longer scales, larger $\epsilon$ or larger $a$ cannot decrease it. Verify every applicable nesting relation among the declared designs using the ratio brackets. Flag contradictions, retaining overlapping numerical uncertainty as inconclusive for a strict comparison.

## Fixed numerical design

Hold $V_0=25$ km³ and compare $L=300,3000,10000,\infty$ km, $\epsilon=0.005,0.05$ and $a=0,0.005$ cm. These are illustrative tolerances on complete means and a scenario-specific minimum volume. They are not assertions about detection instruments or the actual volume of a deposit. Compare these five fixed designs, giving 80 conditions. Use these exact decimal radii in km.

| Design | Complete ring radii |
|---|---|
| Inner six | 4, 8, 16, 32, 64, 128 |
| Nearby additions | Inner six plus 256 and 512 |
| Distant additions | Inner six plus 1024 and 8192 |
| Wider spacing | 2, 6, 18, 54, 162, 486, 1458, 4374 |
| Twelve rings | $4\cdot2^j$ for $j=0,\ldots,11$ |

Compare the three eight-ring designs at equal ring count and both pairs added to the same inner six. Contrast the twelve-ring guarantee and the reporting floor above. The wider spacing also changes the innermost ring. Explicitly distinguish the consequences of reducing absolute error from those of extending the observed radius. No inference about equal field effort follows from equal ring counts. Do not search other designs in the primary comparison or interpret the best of these designs as globally optimal.

## Offline verification and failure policy

1. Search on a grid spaced in $\log(1+D\beta)$ with at least 128 intervals and both endpoints. Optimize the pair of nonnegative discrete laws in volume units normalized by $V_0$, with smaller total one, using both inequality directions and row scaling. Use LP duals or an explicit dual program to propose $x,z,t$. Search for violations between grid points, refine and solve for up to 40 rounds. The solver and floating-point evaluation only propose candidates. Permit a small **common** positive measure to repair numerical primal violations, retaining the actual final volumes. Permit slight enlargement of the dual inequality margins by scaling coefficients and raising $t$.
2. Store both finite measures, a common report at every ring, all coefficients, support, algorithm settings and diagnostics as replayable records. Treat decimal and rational witness strings as exact. Use the [dyadic and rational arithmetic](TANGENTS.md) in a standard-library verification pass, independent of the search. Check both masses, all rate supports, both volumes above $V_0$, nonnegative common reports and every report inequality using outward enclosures. Require strictly ordered example volumes. Use a lower enclosure of the larger volume divided by an upper enclosure of the smaller as the ratio lower bound.
3. Verify the dual on the entire rate interval via the same affine minorant construction as in [the tangent audit](TANGENTS.md#a-different-proof-on-the-complete-support). Use $F(G-1)$ and $F(t-H)$ as the two slacks. Retain leaf digests, depth and counts for each full partition. Limit each check to depth 80 and 100,000 tested segments. Require $x,z$ nonnegative and use exact $R=t+AS$. Keep exact ratio brackets and enclose their square roots by rational numbers whose squares prove the displayed limits.
4. Seek an upper-to-lower ratio no greater than $1.0001$. For each case distinguish proved examples, proved universal bounds and whether this precision target is met. Preserve failures with reasons and withhold any comparisons requiring an unverified claim. Never interpret a solver failure or missed tolerance as a lower bound or as incompatibility. Report the cost of each condition, source and data digests, environment and reproduction commands. These are checked numerical arguments, without a formal proof of the software.
5. Before running the 80 conditions, test a one-ring problem against its analytic optimum, including the finite reporting floor. For the one-ring control take $r=1$ km, for which $k_1$ is strictly increasing over the declared rate intervals. Indeed $(\log k_1)'=-1-F'/F$ decreases with $\beta$ since the derivative of $-F'/F$ is minus a radial variance. At rate $1/3$ the mean radius $-F'/F$ exceeds 5 km by the finite-disk formulas. Test manufactured multiple-ring reports and both error directions, the zero report, the known lower volume limit, signed coefficients, a dual valid at endpoints but invalid inside, and altered measures or reports. Check nesting logic on both consistent and deliberately contradictory brackets. Archive a standard-library replay for all conditions.
