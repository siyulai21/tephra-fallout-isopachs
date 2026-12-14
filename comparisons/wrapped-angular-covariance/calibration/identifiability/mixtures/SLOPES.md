# What changes if only the local rate of thinning is constrained?

In the [complete-ring experiment](MINIMAX.md), a mixture of exponentials describes the mean thickness around each circle. That assumption constrains how the rate of thinning changes with distance. Does its removal cost much information about volume? This supplement retains the original range of rates and allows arbitrary changes between them. Freeze the protocol before evaluating any of the twenty comparisons below. It uses no eruption data, fitted models, point samples or sealed trials.

## Physical assumptions and a counterexample

Let $M$ be a positive continuous full-circle mean in cm on the equal-area disk, $0\le r\le D=12742.014361836948$ km. Write $V(M)=\int_0^D w(r)M(r)\,dr$ in km³, with $w(r)=2\pi\,10^{-5}r$. For two inverse lengths $0\le\alpha\le\beta$ assume, for every $0\le r\le s\le D$,

$$
e^{-\beta(s-r)} M(r)\le M(s)\le e^{-\alpha(s-r)} M(r).
$$

Equivalently $\log M$ is absolutely continuous with $-\beta\le(\log M)'\le-\alpha$ almost everywhere. The displayed chord inequalities imply Lipschitz continuity of $\log M$. Integrating the derivative proves the converse. This admits changes in slope at corners. Derivative bounds almost everywhere **without** absolute continuity would be insufficient.

Every positive mixture from [the earlier class](MINIMAX.md#physical-class-and-reporting-convention) satisfies these inequalities for $\alpha=1/L,\beta=1/3$. Its log mean is convex, since its second derivative is the variance of the inverse length under the mixture reweighted by survival to radius $r$. The new class also permits a switch from slope $-\alpha$ to $-\beta$ when $\alpha<\beta$, violating that convexity. It still excludes a nonmonotone shoulder, a second concentration peak or a true cutoff in the mean. It imposes no angular regularity. Axisymmetric fields suffice to realize the example means.

Neither the observation design nor mere monotonicity implies this rate bound. For any first observing radius $r_1>0$, add $B\max(1-r/r_1,0)$ to a positive decreasing mean. Every sampled mean is unchanged, yet the field remains continuous and decreasing and the added volume grows without bound as $B$ increases. Without monotonicity one could also add a nonnegative bump strictly between sampled radii. A finite guarantee here cannot be used in those broader classes.

## Reducing the problem to the observed circles

Use the same deterministic errors and known volume floor as in [MINIMAX](MINIMAX.md). Radii $0<r_1<\cdots<r_n<D$ are fixed in the equal-area coordinate. The slopes are per projected kilometre in that coordinate, which differs from a geodesic arc length. Each report $y_i\ge0$ must satisfy $|M(r_i)-y_i|\le\epsilon y_i+a$, with $0<\epsilon<1$, $a\ge0$, and $V(M)\ge V_0>0$. Define

$$
\rho=\frac{1+\epsilon}{1-\epsilon},\qquad C=(1+\rho)a .
$$

Two fields with ring vectors $m,m'$ can share reports exactly when $m\le\rho m'+C$ and $m'\le\rho m+C$ componentwise. Order the two by volume. Multiplying both fields and all shared reports by $V_0/V_{\rm smaller}\le1$ preserves their ratio and rate bounds. This scales the absolute error allowance **down or leaves it unchanged**, so the rescaled reports still satisfy the original error law. The smaller volume may thus be taken as $V_0$.

Use $v$ for a ring vector of the smaller field and let $\mathcal C$ be the closed cone of nonnegative vectors satisfying the adjacent rate bounds, including zero. With $h_i=r_{i+1}-r_i$ these are

$$
e^{-\beta h_i}v_i\le v_{i+1}\le e^{-\alpha h_i}v_i.
$$

For each observing circle define the upper and lower radial extensions of a unit mean there by

$$
U_i(r)=\exp[-\alpha(r-r_i)_+ +\beta(r_i-r)_+],\qquad
L_i(r)=\exp[-\beta(r-r_i)_+ +\alpha(r_i-r)_+] .
$$

Here $z_+=\max(z,0)$. The smallest field through $v\ne0$ and the largest below the upper limits $\rho v+C$ are

$$
m_v=\max_i v_iL_i,\qquad
p_v=\min_i(\rho v_i+C)U_i.
$$

Each extremum preserves the chord inequalities. The adjacent conditions imply the inequalities for any pair of circles by multiplication. Hence $m_v(r_i)=v_i$ and $m_v\le v_i U_i$ everywhere, giving $p_v\ge\rho m_v$. At each circle $p_v(r_i)\le \rho v_i+C$. Thus both fields admit the reports $y_i=(v_i+a)/(1-\epsilon)$. This uses the actual means of $p_v$, **without requiring contact with every upper limit**. For example with $v_2=v_1 e^{-\alpha h_1}$ and $C,\alpha>0$, $(\rho v_1+C)e^{-\alpha h_1}<\rho v_2+C$. The first circle then forces a strict inequality at the second.

Write $F(v)=V(p_v)$ and $G(v)=V(m_v)$, extending the formulas continuously to zero. The largest ratio of compatible volumes is exactly

$$
R_* = \frac1{V_0}\max\{F(v):v\in\mathcal C,\ G(v)\le V_0\}.
$$

In one direction the scaled smaller field gives such a $v$, and the larger field has volume at most $F(v)$. For the other, the objective is concave and the size constraint is convex. Both are continuous. Each $G(v)\ge v_i V(L_i)$, so the feasible set is compact. A small strictly positive feasible vector improves on zero. On every positive ray $F$ strictly increases, and $G$ scales linearly. Consequently a maximizer has $G(v)=V_0$, where the two extremal fields realize its ratio. In particular there is no use of homogeneity of $F$ when $C>0$.

## A matching estimate from the reports

Partition $[0,D]$ into finitely many intervals, assigning each interval to one circle. Let $c_i$ be the integral of $w U_i$ over the intervals assigned to $i$. Use a possibly different partition for $d_i$, integrating $wL_i$. Allow also the closed convex hulls of these coefficient vectors, denoted $\mathcal U,\mathcal L$. Both are compact in finite dimension. For any field with ring vector $v$,

$$
d\cdot v\le V(M)\le c\cdot v .
$$

Also $F(v)=\min_{c\in\mathcal U}c\cdot(\rho v+C)$ and $G(v)=\max_{d\in\mathcal L}d\cdot v$. Indeed each pointwise extremum can use a finite partition. Between adjacent circles each pair of extensions has an exponential ratio, so they cross at most once unless identical. Ties can go to either circle.

For $c,d$ in these sets and $\lambda\ge0$ satisfying

$$
\rho c\cdot v\le\lambda d\cdot v\quad\text{for every }v\in\mathcal C,
\qquad R=\lambda+C\sum_i c_i/V_0,
$$

let $T(y)=c\cdot[(1+\epsilon)y+a]$. The reporting law implies

$$
V(M)\le T(y)\le \rho c\cdot v+C\sum_i c_i\le R V(M).
$$

It follows that $\max(V_0,T(y)/\sqrt R)$ has worst multiplicative error at most $\sqrt R$. A pair of common-report fields with ratio $R_*$ forces at least $\sqrt{R_*}$ on any single estimate.

**Why the best such bound is sharp.** Set $H(t)=\max\{F(v):v\in\mathcal C,\ G(v)\le t\}$. It is finite, concave and nondecreasing on $t\ge0$. At the interior point $V_0$ take a supporting slope $\lambda\ge0$, so $F(v)-\lambda G(v)\le H(V_0)-\lambda V_0=B$ on $\mathcal C$. Equivalently

$$
\min_{c\in\mathcal U,d\in\mathcal L}
\left[(\rho c-\lambda d)\cdot v + C\sum_i c_i\right]\le B .
$$

Let $\mathcal C^\circ$ denote vectors with nonpositive dot product with every member of $\mathcal C$. The compact convex set of $(\rho c-\lambda d,C\sum_i c_i)$ must intersect $\mathcal C^\circ\times(-\infty,B]$. Otherwise strong separation gives a vector $(v,s)$ whose minimum dot product on the compact set exceeds its supremum on the latter set. Finiteness forces $v\in\mathcal C$ by the bipolar theorem and $s\ge0$. If $s>0$, division by $s$ contradicts the displayed inequality at $v/s$. If $s=0$, the minimum slope along $v$ is positive, contradicting it at a sufficiently large multiple of $v$. The intersection gives $R\le H(V_0)/V_0=R_*$. The two-field argument prohibits a strictly smaller bound.

The cone inequality has a short independent check. For $b=\rho c-\lambda d$, start with $S_n=b_n$ and work backwards,

$$
S_i=b_i+\max(e^{-\alpha h_i}S_{i+1},e^{-\beta h_i}S_{i+1}).
$$

Then $S_1$ is the largest value of $b\cdot v$ at $v_1=1$, by maximizing each successive ratio over its interval. Requiring $S_1\le0$ verifies the inequality for the whole cone. Convex hulls and an optimal partition need not be calculated for this check.

## Twenty fixed comparisons

Reuse all [five sets of radii](MINIMAX.md#fixed-numerical-design) and $L=300,3000,10000,\infty$ km, keeping $\beta=1/3$ km$^{-1}$, $\alpha=1/L$ with $1/\infty=0$, $V_0=25$ km³ and **only** $\epsilon=0.05$, $a=0$. All twenty matching [original records](minimax/conditions.csv) have verified brackets. The relative-only choice isolates the effect of radial flexibility and permits an independent solution by scalar recursions. It inherits the implausibility of relative accuracy arbitrarily far into thin tails. The case $C>0$ is included only in the theorem and its analytical controls.

Report each checked ratio bracket and its implied factor, the matching mixture bracket, strict separations versus overlaps and every comparison at common length between equally numerous sets of eight circles. Test all nesting implications for ring containment and increasing $L$. For the same design the mixture optimum cannot exceed the slope-only optimum. Flag any contrary separated bounds. Preserve all unresolved outcomes, including missing numerical signs or failed controls. The controls below are separate from those comparisons. No additional layouts, redistribution of bearings or claims for noisy site measurements enter the primary comparison.

Use the original [80-record edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/80d1393f26b86896908abf919a3aba0f4c3b364d) with these SHA-256 digests. Neither of the two original interruptions is in this 5% comparison.

~~~text
1151351c6569109e76348bf5b0bdca27bf6c5f234647dc4cc08536f2f3dcc5e7  certificates.zip
ece8d42b0a3c81592d24183d3eb372038aef4afd3006865d4be5779c22da5e7a  conditions.csv
df02cf941f3ca004aba71698dbe35e246163a3d2eb3c59d3d0f6d654f6eda3bb  receipt.json
~~~

## How to propose and check both sides

For $\alpha<\beta$ and $C=0$, normalize an arbitrary positive profile by $v_1=1$. In gap $i$ choose a length $u_i\in[0,h_i]$ and set

$$
q_i=\frac{v_{i+1}}{v_i}=\exp[-\alpha u_i-\beta(h_i-u_i)] .
$$

Every admissible ratio is attained. With $p_v/\rho$ as upper field and $m_v$ as lower, the upper log slope is $-\alpha$ then $-\beta$, changing at distance $u_i$ from the left endpoint. The lower slope is $-\beta$ then $-\alpha$, changing at $h_i-u_i$. These formulas follow by matching the two extensions. The other circles cannot tighten either envelope in this gap by transitivity. Before the first and after the last circle use the only neighboring extensions. This determines both fields exactly from rational $u_i$, with no requirement that the $q_i$ themselves be rational.

1. **Search.** For a trial ratio $\lambda$, maximize $F-\lambda G$ with $v_1=1$. Start from the contribution beyond the last circle in units of $v_n$. Working backwards, let $J$ be the best remaining contribution per unit $v_{i+1}$. Maximize over one ratio the two gap integrals plus $q_i J$, all per unit $v_i$. Its derivative with respect to $q_i$ is
   $$
   \rho\int_{r_i+u_i}^{r_{i+1}} w U_{i+1}
   -\lambda\int_{r_{i+1}-u_i}^{r_{i+1}} wL_{i+1}+J .
   $$
   At each moving breakpoint the two values agree, so the boundary derivatives cancel. This expression decreases strictly with $u_i$. Choose an endpoint or bisect for a zero. Add the interval before the first circle at the end. The optimum changes sign at $R_*$. Start the outer bisection between $\rho$ and a one-circle upper bound at the first radius. Use at least 48 decimal digits for proposing, 64 outer bisections and 64 inner bisections when the endpoints do not decide. Retain the final trial's partitions, objective values and history. The search alone gives no guaranteed inequality.
2. **Pair.** Store exact rational $u_i$ and hence symbolic real $q_i$. Integrate both profiles with rigorous outward arithmetic. Multiplying both means by $V_0/G(v)$ makes the smaller volume exactly $V_0$, with common reports $V_0v_i/[(1-\epsilon)G(v)]$. Enclose the larger volume and each report. A lower enclosure of $F(v)/G(v)$ supplies a worst-ratio lower limit. Use a separate outward upper for $F(v)/G(v)$ when proposing a universal estimator.
3. **Rule.** The same two sets of breakpoints assign each gap segment to its active circle and give partitions for $c,d$. Use outward upper $c^+$, nonnegative outward lower $d^-$ and the displayed cone recursion, propagating upper endpoints with both possible multipliers including their signs. Require $S_1\le0$ for an upper certificate. Try the pair-ratio upper endpoint multiplied by $1+10^{-k}$ in order $k=10,9,\ldots,4$. Keep every check, including unsuccessful ones, withhold unverified conclusions, and seek an upper-to-lower ratio at most $1.0001$. An outward pair $c^+,d^-$ may leave the partition hulls but preserves the required integral inequalities by nonnegativity. If rounding leaves the lower endpoint of a positive integral negative, use zero. For a verified $R$ choose a rational upper root $r_+\ge\sqrt R$ and publish $\max(V_0,T^+(y)/r_+)$ where $T^+$ uses the actual $c^+$. The reported factor is then $r_+$ since $V\le T^+\le RV\le r_+^2 V$. A failed sign check would concern this partition and arithmetic only.
4. **Arithmetic.** Use the [integer bounds](TANGENTS.md#integer-bounds-for-elementary-terms) for $\pi$ and $\exp(-x)$ with $0\le x\le1$, reducing a larger magnitude by powers of two. For a positive exponent take reciprocals of the positive reversed endpoints before squaring back. Permit dyadic rounding outwards after each step with at least 200 significant bits. Use the exact antiderivative of $r e^{-b(r-r_i)}$, namely $-(1+br)e^{-b(r-r_i)}/b^2$ for $b>0$ and $r^2/2$ at zero. Keep signs in each subtraction. Bound square roots by rationals with exactly checked squares. These arithmetic implications assume correct software.
5. **Controls.** Before evaluating the twenty comparisons, verify the one-ring ratio $\rho V(U_1)/V(L_1)+C V(U_1)/V_0$, the single-rate case $\alpha=\beta$ with ratio $\rho+C e^{\alpha r_1}\int w(r)e^{-\alpha r}\,dr/V_0$, the noncontact example at $C>0$, and a case with $\alpha=0$. Test the backward recursion against all cone vertices on a small design, compare the proposed optimum against direct enumeration on a manufactured coarse mesh, and check positive and negative exponents beyond binary64 range. Use independent numerical quadrature on small cases to test the two profiles and weights. Reject altered partitions, failed cone inequalities and contradictory nesting. Record source, data and protocol digests, costs, environment, numerical histories, controls and a solver-free replay.
