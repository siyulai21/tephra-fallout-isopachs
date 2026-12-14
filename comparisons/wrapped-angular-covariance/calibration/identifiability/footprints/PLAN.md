# How should a fixed number of exact isopachs be placed?

[Finite area bounds](../contours/levels/PLAN.md#what-survives-without-either-angular-or-radial-laws) · [Different experiment with complete rings](../mixtures/MINIMAX.md)

## Observation and limits of the claim

Fix an exterior region of known positive area $A$ km² with nonatomic normalized area measure $P$. A measurable nonnegative thickness $T$ in cm satisfies
$$
0\le T\le M,\qquad E_P T\ge\mu,\qquad
c=\frac{V_{\rm known}}{10^{-5}A}\ge0,\qquad 0\le\mu<M,\qquad c+\mu>0.
$$
The integral over the separately known region is $V_{\rm known}$ in bulk km³. Thus $v=c+E_P T$ is total volume divided by $10^{-5}A$. A justified total lower bound $V_0$ permits $\mu=\max(0,V_0/(10^{-5}A)-c)$. The ceiling $M$ applies only on the exterior. All quantities use the same exact scale. If $\mu=M$, the mean is fixed. A larger $\mu$ is incompatible.

At each of at most $m$ queries choose a thickness $t$ and receive **the entire filled set** $\{T\ge t\}$ within the region. This gives its exact area, its geographic shape and its membership at every location, including equality. It gives no further readings, no within-band thicknesses and no generating label. A later query may use the full preceding responses. All decision rules with random choices must be measurable and use randomness independent of the field. This is a mathematical observation model. Mapped curves of uncertain topology or location, approximate areas, inaccessible land, remobilized deposits and interpolated contours from old boreholes can convey different information. Such qualifications matter before treating any geological ceiling, floor or observation rule as valid.

A factor $F\ge1$ means $v/F\le\widehat v\le Fv$. First require this **for every admissible field**, deterministically or with probability one for each fixed field. Then allow 5% failure for each fixed field. Probability concerns the design's own random queries and estimates. There is no statistical prior on volcanoes and no measurement noise in this experiment. The calculation was proposed after seeing the [analytical deposit tests](../contours/PLAN.md) and the results of the complete-threshold study. It is a new problem without the diffuse radial or angular assumptions or an exact observation of every depth above the cutoff.

Without a finite ceiling or without any positive lower information ($c=\mu=0$), no finite number of such queries suffices for a finite uniform factor even at 95% success. Choose arbitrarily many positive constant fields with total volumes spaced by ratios strictly greater than $F^2$. For a fixed seed the responses are all or empty, giving at most $2^m$ transcripts. Each estimate covers at most one of these fields. Average first over the equally weighted fields and then over seeds to contradict uniform success.

## A sharp answer without a failure allowance

Write $n=m+1$. For $m\ge1$ put
$$
 S_m(a)=1+a+\cdots+a^m,\qquad
 b(a)=M/S_m(a),\qquad
 f_m(a)=M S_m'(a)/S_m(a)^2.
$$
Choose the smaller of the following two numbers, omitting an unavailable one.

* The positive solution of $f_m(a)=\mu$ if $\mu>0$.
* $(1+M/c)^{1/n}$ if $c>0$.

Then the best possible factor is $\sqrt{K_m}$ where
$$
 K_m=\frac{c+a\mu+b(a)}{c+\mu},\qquad
 t_0=0,\quad t_{j+1}=a t_j+b(a),\quad t_n=M.
$$
Query exactly $t_1,\ldots,t_m$. Equivalently $t_j=M S_{j-1}(a)/S_m(a)$ for $j\ge1$. If $\mu=0$, the levels are equally spaced in $\log(c+t)$. For $m=0$ the sharp ratio is $(c+M)/(c+\mu)$.

### Why this choice exists

$f_m$ decreases strictly from $M$ to zero on the positive half-line. To see this, $f_m'=-M(1/S_m)''$. For $a\ne1$ the second derivative equals
$$
 \frac{(m+1)a^{m-1}}{(1-a^{m+1})^3}
 [m-(m+2)a+(m+2)a^{m+1}-ma^{m+2}].
$$
The bracket vanishes at 1. Its derivative is $-(m+2)[1-(m+1)a^m+ma^{m+1}]$, nonpositive since the inner bracket takes its minimum zero at 1. Thus the quotient is positive. At $a=1$ the second derivative is $m(m+2)/(6(m+1))>0$. The selected $a$ has $f_m(a)\ge\mu$. Also $b(a)\ge(a-1)c$, with equality when the cap from $c$ binds, since $(a-1)S_m(a)=a^n-1$.

### Upper guarantee

For sorted queries in $[0,M]$ use bands $[t_j,t_{j+1})$ except that the last includes $M$. Write $p_j$ for their exactly known area fractions, $\ell=\sum p_j t_j$ and $u=\sum p_j t_{j+1}$. Each band includes its lower endpoint even at an atom. A query at $M$ can reveal the area equal to $M$ as a singleton last band. Repeated queries give empty bands unless the final interval is a singleton with mass. Ignore out-of-range or unused queries and pad with copies of 0 as needed.

For the prescribed levels $u=a\ell+b(a)$. Every compatible total lies in $[c+\max(\mu,\ell),c+u]$. If $\ell\le\mu$, the ratio is at most $K_m$ by $a>0$. If $\ell\ge\mu$, the ratio is
$$
 a+\frac{b(a)-(a-1)c}{c+\ell}\le K_m.
$$
Use the geometric mean of the endpoints. The upper endpoint may be unattained. This does not weaken the guarantee.

### A single field that defeats adaptive placement

Construct a particular fixed field by using a continuous area quantile. For instance on a circular annulus one can make thickness decrease strictly with equal-area radius. For $a\ne1$ give thickness density $C/(h+x)^2$ on $0\le x\le M$, with
$$
 h=M/(a^n-1),\qquad C=h(h+M)/M.
$$
For $a<1$, $h<-M$ and $C>0$. For $a=1$ use the uniform density. The density is with respect to thickness under area sampling. It defines one field and has no atoms. This construction is available on a general nonatomic domain by successive area bisections.

Consider **any** sorted transcript of levels on this field. For $a\ne1$ put $r_j=(h+t_{j+1})/(h+t_j)>0$. Integrating over each band gives
$$
 \ell+h=C\sum_{j=0}^{m}(1-1/r_j),\qquad
 u+h=C\sum_{j=0}^{m}(r_j-1),\qquad
 \prod_{j=0}^m r_j=a^n .
$$
The two arithmetic-geometric mean inequalities give $\ell\le\ell_*$ and $u\ge u_*$, the values for $r_j=a$. This is exactly the prescribed level sequence. Substitution gives
$$
 \ell_*=nC(1-1/a)-h=f_m(a),\qquad u_*=a\ell_*+b(a).
$$
For $a=1$, $\ell+u=M$ and $u-\ell=\sum_j(t_{j+1}-t_j)^2/M\ge M/n$, giving the same conclusions. The field's own mean exceeds $\ell_*$ strictly, so it meets the floor.

For each such transcript the ratio $(c+u)/(c+\max(\mu,\ell))$ is at least $(c+u_*)/(c+\ell_*)=K_m$. The equality uses either $\ell_*=\mu$ or $b(a)=(a-1)c$. Both ends of this compatible range can be attained or approached without changing a single answer. On each band replace the field by its lower endpoint or values approaching the upper endpoint from below. If $\ell<\mu$, move the lower values up by the common fraction $(\mu-\ell)/(u-\ell)<1$ of their respective widths. A singleton at $M$ remains fixed. The new fields preserve all queried sets and thus every step of a deterministic adaptive procedure. Any factor below $\sqrt{K_m}$ fails on at least one of them. This also proves the answer for exact areas alone, since the upper method uses only areas and the lower construction preserves all geography.

### Randomization with probability-one success

A different bad field for each seed alone would not justify the same lower bound here. Instead, fix the constructed continuous-area field and its **countable** family of compositions with increasing piecewise linear homeomorphisms of $[0,M]$ having rational internal vertices and identity near 0 and $M$. Keep only fields that meet the mean floor, including the original. For a procedure promising probability-one success pointwise, some seed must succeed on all these fields simultaneously by countability.

Fix that seed and query the original. In each positive-width band choose rational subintervals strictly inside, with endpoints tending to the band edges. Make the homeomorphism the identity outside those subintervals. Inside each, one interior rational vertex with abscissa approaching the right end and ordinate approaching the left end will compress almost every interior value toward the lower edge. Reverse the choice for the upper edge. These maps fix every queried level exactly and preserve all threshold replies at the fixed seed. The induced means converge to $\ell,u$ by bounded convergence. If necessary lift a lower mean by taking rational convex combinations of each map with the identity so as to approach $\max(\mu,\ell)$ from above. This remains in the countable family because the original mean is strictly above $\mu$. Since arbitrarily close endpoints are available on that one seed, no smaller factor works. This argument covers strictly decreasing continuous radial profiles on an annulus too, provided no extra boundary matching is imposed there. It does not give an expected-loss or 95% lower bound for random queries.

## If 5% failure is allowed separately at each field

Let $F_{95,m}$ be the infimum of uniform factors over randomized procedures under this weaker requirement. The following upper and lower bounds give the same power of $m$ for fixed $c,\mu,M$. No claim of a sharp constant is made.

### Upper by independent levels inside the measured bands

For $m\ge3$ set $r=\lfloor m/3\rfloor$, $N=m-2r$. Use $r$ deterministic pilot levels from the preceding construction with $a=\max(1,a_r)$, where $a_r$ denotes the optimal parameter for $r$ queries. Let $b=M/S_r(a)$ and $\Delta_j=t_{j+1}-t_j$. Writing $\ell$ for the pilot lower sum gives
$$
 W=\sum_j p_j\Delta_j=(a-1)\ell+b,\qquad
 \frac{W}{c+\max(\mu,\ell)}\le D_r=\frac{(a-1)\mu+b}{c+\mu}.
$$
For $\ell\le\mu$ use $a\ge1$. For $\ell\ge\mu$ use $b\ge(a-1)c$, which remains true when raising $a$ to 1. If the pilot is optimal, $D_r=K_r-1$. Otherwise $a=1$. In both cases $D_r\le M/((r+1)(c+\mu))$ by comparison with uniform level spacing, whose maximum possible band width is $M/(r+1)$.

Allocate $n_j=\lceil Np_j\Delta_j/W\rceil$ independent uniform levels **strictly inside** each nonempty band. The sum of counts is less than $N+r+1$, so at most $N+r$, giving at most $m$ queries in all. Empty bands contain no information about variation of the survival function there. Their constant survival is known from the higher bands. Within each nonempty band average the observed area fractions $H(t)=P(T\ge t)$ at its independent levels. Multiply each band average or known constant by its width and sum to estimate $E_P T=\int_0^M H(t)\,dt$. Atoms at individual levels do not change that integral.

The estimate is unbiased for every fixed field, with randomness only from the subsequent queries. Within band $j$, $H(t)$ varies by at most $p_j$. The sum of squared ranges of all independent summands is at most
$$
 \sum_{j:n_j>0}\frac{p_j^2\Delta_j^2}{n_j}\le W^2/N.
$$
The two-sided Hoeffding inequality yields an absolute error at most $W q$ with probability at least 0.95, using $q=\sqrt{3.69/(2N)}$ since $3.69>\log 40$. Intersect the interval of that radius around the estimated total with the known pilot bounds. Return its geometric center, or the pilot estimate if the intersection is empty. On the good event the intersection contains the true value, has width at most $2W q$ and lower endpoint at least $c+\max(\mu,\ell)$. Choosing the better guaranteed design **in advance**, including the deterministic method as a fallback, gives
$$
 F_{95,m}\le\min\{\sqrt{K_m},\,\sqrt{1+2D_r q}\}.
$$
For $m=1,2$ retain only the deterministic upper. These guarantees assume ideal independent uniform levels, exact observations and exact arithmetic. Rounding the displayed levels or adaptively searching a pre-existing set of geological contours requires another argument.

### Lower by hiding independent thickness choices

Divide the exterior into $2m$ fixed equal-area pieces, ordered from outside inward if using an annulus. Divide $[\mu,M]$ into $2m$ equal bands. On each piece set the field to either endpoint of its own band, using independent fair bits for the purpose of a **lower bound**. Every field is allowed and can be radially nonincreasing. Adjacent pieces can have the same thickness. This finite distribution over fields is a way to bound a uniform guarantee, not a proposed geological law.

For any query, a piece's membership can vary with its bit only if the queried thickness exceeds the piece's lower option and is at most its upper option. Those half-open intervals are disjoint. Even a threshold exactly at a band edge reveals at most one bit. Condition on the procedure's complete random seed. An adaptive transcript fixes at most $m$ bits, and leaves the rest independent and fair, because choices use only the previous answers. Condition further on all but $m$ still-free bits. The total is now a constant plus
$$
 \delta\,{\rm Binomial}(m,1/2),\qquad \delta=(M-\mu)/(4m^2).
$$

Let $k_m$ be the minimum number of consecutive binomial counts carrying probability at least 0.95. One estimate at factor $F$ can cover true totals of diameter at most $(c+M)(1-1/F^2)$. If this is less than $(k_m-1)\delta$, each conditional probability of success is bounded by the largest binomial probability in $k_m-1$ successive counts, strictly less than 0.95. Averaging over seeds and fields contradicts success of at least 0.95 at every field. Thus
$$
 F_{95,m}\ge
 \left(1-\frac{(k_m-1)(M-\mu)}{4m^2(c+M)}\right)^{-1/2}.
$$

The largest binomial atom is $O(m^{-1/2})$ by Stirling's formula, so $k_m$ grows at least as fast as $\sqrt m$ up to a positive constant. With the upper bound this proves $F_{95,m}-1$ has order $m^{-3/2}$. In contrast $\sqrt{K_m}-1$ has order $m^{-1}$. Uniform spacing gives the latter upper rate. For a direct lower rate, a field with uniform area distribution on $[\mu,M]$ has band width sum in mean at least $(M-\mu)/(m+1)$ by Cauchy–Schwarz. Keep band values within $[\mu,M]$ and use the clipped lower endpoints and limiting upper endpoints. The ratio is at least $1+(M-\mu)/((m+1)(c+M))$ for any chosen partition, hence also for the sharp deterministic construction. As with the exact answer, the rates concern this particular oracle. Specifying thickness on a continuous map, supplying physical shape constraints, or permitting uncertainty in the measured sets changes the experiment.

## Small exact checks fixed before computation

Use normalized units $M=1$ and six pairs $(c,\mu)$ given by
$$
 (1/10,0),\quad (1/100,0),\quad (0,1/100),\quad
 (0,1/4),\quad(0,1/2),\quad(1/100,1/20).
$$
Take $m=1,4,16,64,256$ in each. These examples include a pure known volume, a pure independent floor, simultaneous information, both signs of $h$ and the uniform solution. They are illustrative and provide no empirical floor or ceiling. No field data, simulated experiments or model fitting.

* Use exact integers and rationals for parameters and all decisions. Bracket the positive $a$ by testing $M S'_m(a)\ge\mu S_m(a)^2$ and $(a-1)c S_m(a)\le M$ simultaneously. Start at zero, double the initial upper trial of one until infeasible, then bisect to absolute width at most $2^{-80}$. Positive polynomial sums and their monotone endpoints enclose $b,K_m$ and each $t_j=M S_{j-1}/S_m$. Use the same procedure for the pilot, comparing the cutoff at 1 exactly. Enclose square roots by integer comparisons at at least 20 decimal places and round all displayed bounds outward. Verify the logarithm allowance by a rational Taylor lower bound for $\exp(3.69)$. Compute $k_m$ by exact binomial sums.
* Record all levels and bounds on the deterministic factor, randomized guaranteed upper and binomial lower. The levels describe a theoretical optimum. As an implementable control, use the lower endpoints of the dyadic parameter brackets as **fixed rational parameters** with their own $b$. Confirm strict level ordering, the feasible cap inequality and that the resulting deterministic factor exceeds the optimal one by at most $10^{-12}$. Require the two randomized bounds to be ordered and the deterministic upper to be preserved. Compare with factor 1.10 using closed upper limits for success and strict lower limits for impossibility. Retain any unresolved case without selecting another budget or configuration.
* Before the thirty comparisons, test the zero-query limit, a binding cap, the active floor, the uniform case, repeated levels and atoms including $T=M$. Verify all sorted partitions with up to three queried levels on $\{0,1/4,1/2,3/4,1\}$ for adversarial fields using $a\in\{1/2,1,2\}$, $c=0$ and $\mu=f_m(a)$ with $m=1,2,3$. Check both rectangle inequalities and the sharp obstruction by exact arithmetic. Test the binary construction and adaptive bit argument on a small exhaustively enumerated example, and check the band allocation, independent summand ranges, binomial window and strict versus weak cutoff rules. Retain any failure and withhold its dependent claims.
