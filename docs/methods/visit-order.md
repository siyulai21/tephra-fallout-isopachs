# Which changes in a two-site search always improve discrimination?

In the [two-site example](paired-visits.md) each site has a 50% chance of a visit. The two designs exchange places as visits become more coordinated. **For each design separately**, moving from independent visits to always visiting both or neither increases expected discrimination, even after the rival adjusts its thickness scale. This holds at every common marginal probability between zero and one, provided the relative thicknesses differ. The result below gives a sharp boundary for other changes too.

[Exact rule and numerical examples](../../benchmarks/visit_order.py) · [Tests](../../tests/test_visit_order.py) · [Two separate optima](paired-visits.md#a-separate-check-with-two-global-optima)

**When a survey has several pairs**, fitting one scale for the entire deposit changes the question. A [four-station calculation](../../comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/routes/README.md#why-the-single-pair-result-changes-with-a-shared-scale) reverses the preference even though each pair separately follows the rule below.

## What is being compared?

At each of two labelled sites, the potential log thickness above a known log cutoff, in units of a common noise standard deviation, is normal with variance one. The readings are independent with means $m_i$ under the truth and $x_i=n_i+h$ under the rival. Both sites have the same visit probability $v$ with $0<v<1$. The joint probability of visiting both is $t$. This fixes the visit law, independent of the readings and common to the two hypotheses. Report each positive reading exactly when visited. All other entries are blank, including an entire blank pair. Actual visit indicators are hidden. Each design's law is known to the observer.

Let $D(t,h)$ be the expected log likelihood ratio in favor of the truth and $F(t)=\min_h D(t,h)$. Choose one rival shift in advance for the whole survey. A larger $F$ means stronger expected discrimination. This comparison holds the two sites and their mean profiles fixed. Travel cost, preservation, decision errors and adaptive site choice are outside its scope.

## Decision rule

Take two feasible schedules
$$
\max(0,2v-1)\le t_1<t_2\le v.
$$
If the shifts $m_i-n_i$ needed to match the two sites agree, $F=0$ everywhere. Otherwise

1. If $t_1\ge v^2$, **the higher joint probability always wins**. Independence is at $t=v^2$.
2. If $t_1<v^2$, define the odds $z=v/(1-v)$, the deficit $a=1-t_1/v^2$, and $C=\max(0,z(z-1))$. The higher joint probability always wins **exactly when**
   $$
   t_2\ \ge\ v^2\left(1+\frac{a}{1-Ca}\right).
   $$
   The denominator is positive. For $v>1/2$, $a\le1/z^2$.
3. In all remaining cases either strict order or a tie is possible. Which one occurs depends on the means.

For $v\le1/2$ this reduces to $t_1+t_2\ge 2v^2$. In particular when $v=1/2$, visiting both or neither supplies more expected evidence than always visiting just one. For $v>1/2$ symmetric changes about independence need more care. At $v=2/3$ and $t_1=7/18$, the reflected value is $1/2$, but the boundary for a guarantee is $14/27$. With unequal matching shifts at any $v$, visiting both or neither uniquely maximizes $F$. Every minimum is below independence.

### Try the rule

Use fractions to test equality at a boundary. These commands need only standard Python.

~~~sh
python -IS benchmarks/visit_order.py 2/3 7/18 1/2
python -IS benchmarks/visit_order.py 2/3 7/18 14/27
python -IS benchmarks/visit_order.py --examples
~~~

| Common visit chance | True means | Rival means before shift | Lower schedule | Just below guarantee | At guarantee |
|---|---|---|---:|---:|---:|
| $2/3$ | $(0,5)$ | $(1,5)$ | 0.12588864 | 0.12539369 | 0.12698076 |
| $2/3$ | $(0,0)$ | $(-0.5,0.5)$ | 0.10242785 | 0.11226663 | 0.11422267 |
| $3/4$ | $(1.8,8)$ | $(2.4,8)$ | 0.06274616 | 0.06257244 | 0.06307263 |
| $1/4$ | $(-1.5,8)$ | $(-0.9,8)$ | 0.01015094 | 0.01015056 | 0.01015135 |

The last three columns are $F$ in nats. The first two rows use $(7/18,1/2,14/27)$ as the three joint probabilities. The last two use $(0.50625,0.675,0.703125)$ and $(0.03125,0.093125,0.09375)$ respectively. These are constructed examples chosen to expose the boundary. The [program](../../benchmarks/visit_order.py) bounds each minimum using the [Gaussian interval calculation](../../benchmarks/paired_certificate.py) and the [global chord argument](paired-visits.md#where-to-search-for-the-rival-scale). It checks the complete shift axis and prints outward-rounded endpoints. These four examples establish neither the universal result nor behavior on a real survey. The proof follows.

## Proof

### Distribution and existence of a minimum

Use $p_i=\Phi(m_i)$, $q_i=\Phi(x_i)$, $f_i=\phi(m_i)$ and $g_i=\phi(x_i)$ for standard normal probabilities and densities. In the order both reports, first only, second only and neither, the probabilities under the truth are
$$
P=(t p_1p_2,\ p_1(v-tp_2),\ p_2(v-tp_1),\ U),\quad
U=1-v(p_1+p_2)+tp_1p_2.
$$
Use $Q$ and $W$ for the rival vector and its last entry. Write $J_t(p,q)$ for the divergence of these vectors. If $t=0$ omit the first cell, whose KL contribution is linear in $t$ for positive $t$. Conditional on the report set, the positive readings are independent truncated normals. Their normalizer on the log scale is
$$
A(x)=x^2/2+\log\Phi(x),\qquad
T(m,x)=A(x)-A(m)-(x-m)A'(m).
$$
Here $T$ is the conditional KL divergence, and $A'$ and $A''$ are the conditional mean and variance. Hence
$$
D(t,h)=J_t(p,q)+v\sum_i p_i T(m_i,x_i).
$$
The second term is strictly convex. It tends to infinity in each direction by its nonzero outward slopes sufficiently far from either match. Thus all minimizers lie in a compact set uniformly in $t$, also locally uniformly in finite means. The minimized value is continuous. It is strictly positive when the matching shifts differ.

### Which shifts are possible?

Label sites so $L=m_1-n_1<H=m_2-n_2$. Write
$$
B_i=v-tq_i,\quad C_i=v-tp_i,\quad \Delta=t-v^2,\quad d_i=q_i-p_i .
$$
The mixed derivative of the mask divergence has a useful sign. In the rival log probabilities only the all-blank term involves both $q_1$ and $q_2$ after splitting products. Since $tW-B_1B_2=\Delta$,
$$
\frac{\partial^2 J_t}{\partial q_1\partial q_2}=-\Delta\,U/W^2 .
$$

When $t\le v^2$ this is nonnegative. Along the line $q_j=p_j$, $J_t$ is convex in $q_i$ with its minimum at $p_i$, since $Q$ is affine in that coordinate. For $q\ge p$ componentwise, increasing $q_j$ from $p_j$ can only raise the partial derivative in $q_i$, which is already nonnegative. For $q\le p$ use the reverse signs. The conditional terms have strictly signed total shift derivative on and outside the respective endpoints. All minimizers are in $(L,H)$ for these schedules.

For any feasible $t$, integrating the Gaussian log density ratios on the positive half-line and adding the blank factors gives
$$
D(t,h)= U\log(U/W)
 +\sum_{i=1}^2 p_j C_i\log(C_i/B_i)
 +v\sum_{i=1}^2 [p_i(x_i-m_i)^2/2-f_i(x_i-m_i)],\qquad j\ne i .
$$
Indeed each site's positive reading contributes its Gaussian log ratio whenever detected. The joint visit factor for two reports cancels. The partial derivative in $x_i$ is
$$
G_i=v[p_i(x_i-m_i)-f_i]+g_i[t p_j C_i/B_i+U B_j/W].
$$
For example, a lone report at $j$ has probability $p_j C_i$ and its rival density contains a factor $B_i$. Summing the two derivatives gives an upper search bound valid even with positive dependence. At any minimum,
$$
h<\frac{\sum_i[p_i(m_i-n_i)+f_i]}{p_1+p_2}.
$$

To check the lower bound for $\Delta\ge0$, use $U-W=d_i C_j+d_j B_i$ to rewrite
$$
G_i=v[p_i(x_i-m_i)+g_i-f_i]
+g_i\left[d_i\left(\frac{t^2 p_j}{B_i}+\frac{B_j C_j}{W}\right)-\frac{\Delta d_j}{W}\right].
$$
If $h\le L$, the first bracket equals $-\int_{x_i}^{m_i}(p_i-s\phi(s))\,ds$. It is at most $-\sqrt{\pi/2}(p_i-q_i)$, since $\Phi(s)/\phi(s)-s$ has its minimum at zero by differentiation. Also $\Delta\le v(1-2v+t)\le vW$. The sum of the last, potentially positive terms is at most $v\phi(0)\sum_i(p_i-q_i)$. Thus the shift derivative is strictly negative, ruling out every $h\le L$.

**The upper matching shift can fail.** Fix $v^2<t<v$ and set $m=(-M,0),\,n=(M,0)$ for large $M$. At $h=0$ any outcome with a first report has likelihood ratio at most one. A lone second report has ratio at most $v/(v-t)$, and two blanks at most $1/(1-2v+t)$. Hence the loss at zero is bounded independently of $M$. Using just the second report indicator, choose $K>0$ large enough to exclude $h\le-K$ since its rival probability tends to zero and the true one is $v/2$. On $[-K,0]$, $G_1$ tends uniformly to zero by the first formula. In the second formula $d_2\le0$ and $d_1>0$, giving
$$
G_2\le -\Delta\phi(K)[\Phi(M-K)-\Phi(-M)] .
$$
The loss therefore falls up to zero and immediately beyond it. All minimizing shifts exceed $H=0$ for large finite $M$. The [case with $M=9$](paired-visits.md#where-to-search-for-the-rival-scale) uses $v=1/2,t=3/8$.

**The endpoint $t=v$ behaves differently.** For $q\ge p$, $U\ge W$ and $A'(x_i)\ge A'(m_i)$, so at that endpoint
$$
\frac{G_1+G_2}{v}\ \ge\
\sum_{i=1}^2 g_i\left[-\frac{p_i}{q_i}
  +\frac{p_j(1-p_i)}{1-q_i}+1-q_j\right],\qquad j\ne i .
$$
Indeed $p_i(x_i-m_i)-f_i=p_i[x_i-A'(m_i)]\ge-p_i g_i/q_i$. The bound is affine separately in each $p_i$. On the rectangle $0\le p_i\le q_i$ it is zero at $p=q$ and positive at the origin. At $(0,q_2)$ positivity reduces to
$$
g_1/q_1+q_2g_1/(1-q_1)>g_2 .
$$
For $x_2\ge-x_1$ use that $\phi/\Phi$ decreases, giving $g_2/q_2\le g_1/(1-q_1)$. Otherwise, for $x_1\ge0$ we have $g_2<g_1$, and for $x_1<0$ we have $g_1/q_1\ge\sqrt{2/\pi}>g_2$. The last corner follows by symmetry. Interpolation excludes all $h\ge H$ at this endpoint.

### Increasing the joint chance above independence

At fixed $h$ the two probability vectors are affine in $t$. Joint convexity of KL gives convexity in $t$. At independence their log ratio separates over sites, so its expectation against the derivative of $P$ vanishes because both marginals stay fixed. The other part of the derivative gives
$$
\partial_t D(v^2,h)=-
\frac{(p_1-q_1)(p_2-q_2)}{(1-vq_1)(1-vq_2)}.
$$
If an optimizing $h$ for any $t\ge v^2$ lies in $(L,H)$, this is positive. The partial derivative at $t$ is at least as large.

For $h\ge H$ we have $q\ge p$. The conditional depth part has strictly positive shift derivative, so stationarity requires $\partial J_t/\partial q_j<0$ at some site $j$. Condition the report indicators on the other indicator $R_i$. When $R_i=1$, the probabilities for $R_j=1$ are $(t/v)p_j$ and $(t/v)q_j$. The binary KL has nonnegative derivative in $q_j$, and is nondecreasing in $t$ because randomly discarding a success gives any smaller multiplier. The marginal at $i$ is independent of $q_j$ and $t$. The negative partial derivative must then come from $R_i=0$. Conditional on that event the two success probabilities satisfy
$$
X=\frac{p_j C_i}{1-vp_i}>Y=\frac{q_j B_i}{1-vq_i}.
$$
Write $d(X\Vert Y)$ for binary KL. In its $t$ derivative the logarithm of the odds ratio is multiplied by $X'<0$. Applying $\log u\le u-1$ and substituting $X',Y'$ gives
$$
\partial_t d(X\Vert Y)\ge\frac{X-Y}{Y}
\left(\frac{q_1q_2}{W}-\frac{p_1p_2}{U}\right)>0 .
$$
Here $W\le U$ and at least one detection probability differs. Thus $\partial_t D(t,h)>0$ at every minimizing pair above independence.

This argument also works when several shifts minimize. For $s$ sufficiently close on the left, $F(s)\le D(s,h)<D(t,h)=F(t)$. On any closed subinterval the minimum must therefore occur only at its left endpoint. This proves strict increase. All minimizers at independence lie strictly inside $(L,H)$. By compactness and continuity, the positive partial derivative persists for optimizing pairs in a neighborhood on both sides of independence. In particular every global minimum is below it.

### Comparing schedules on opposite sides

Now suppose $t_1=v^2(1-a)$ and $t_2=v^2(1+b)$ with $a,b>0$. The threshold in the rule is equivalent to
$$
b-a\ge Cab .
$$
Assume that inequality. Put $e(x)=vx/(1-vx)$, so $0<e(x)<z$ for finite Gaussian detection probabilities. In particular $b\ge a$.

**First hold one site matched.** Let $q_2=p_2$, $u=vp_2$, $w=e(p_2)$ and $\delta=t/v^2-1$. Given a report at site 2, the chance of visiting site 1 is $c=v(1+\delta)$. Given a blank at 2 it is $c=v(1-w\delta)$. The two cases have probabilities $u,1-u$ under either model. On this line $J_t$ is the weighted average of $d(cp_1\Vert cq_1)$.

Binary KL is the difference between the negative entropy function $x\log x+(1-x)\log(1-x)$ and its tangent at the rival. Composing with $x\mapsto cx$ gives curvature $c/[x(1-cx)]$, zero at $c=0$. Consequently the averaged divergence is obtained by integrating the averaged curvature between $p_1$ and $q_1$ with the nonnegative weight $|p_1-x|$. With $k=e(x)$, elementary reduction of the two fractions gives
$$
\mathbb E\frac{c}{x(1-cx)}
=\frac{v}{x(1-vx)}
+\frac{w v^2}{(1-vx)^3}\frac{\delta^2}{(1-k\delta)(1+w k\delta)} .
$$
Here the expectation uses the two conditional cases above, with $x$ an integration variable. All denominators are positive. Subtracting the value at $-a$ from that at $b$ gives the sign of
$$
 b-a+(1-w)k ab .
$$
This is strictly positive. For $z\le1$ use $w<1$. For $z>1$ use $(w-1)k<z(z-1)$. Thus $J_{t_2}>J_{t_1}$ when one site matches and the other differs.

**Next allow opposite discrepancies.** Let $G(q)=J_{t_2}(p,q)-J_{t_1}(p,q)$. The earlier mixed derivative gives $G_{12}<0$. If $q_1\ge p_1$, $q_2\le p_2$, integrate it over the oriented rectangle from $p$ to $q$. The double integral is nonnegative because one direction is reversed. Thus
$$
G(q)\ge G(q_1,p_2)+G(p_1,q_2)>0
$$
when at least one site differs. The same holds with roles interchanged. The conditional depth part stays fixed at that $h$. This proves strict improvement by evaluating the lower schedule at any minimizing shift of the higher one lying in $[L,H]$.

### A competing shift if both rival means are too high

A fixed shift outside the interval can give the opposite sign. For a higher-schedule optimizer $h>H$ we construct a **different** shift $s$ for the lower schedule. The case $h<L$ was excluded earlier.

Put $r=q_2(h)/p_2>1$, $X=e(p_1)$ and $Y=e(q_1(h))$. There is a unique $s_0\in(L,H)$ with
$$
q_2(s_0)\big[1+a e(q_1(s_0))\big]=p_2(1+aX).
$$
The left side increases strictly and straddles the right side at the endpoints. Choose
$$
s=\max\{s_0,\ \Phi^{-1}(p_2/r)-n_2\}.
$$
Then $L<s<H$ and $1<p_2/q_2(s)\le r$. Concavity of $\log\Phi$ gives $H-s\le h-H$. To see this, an equal displacement to the left of $H$ loses at least as much log probability as is gained to the right.

Use the chain rule. Separate the full marginal at site 1, the conditional depth term at site 2 and the two binary divergences for the report at site 2 given $R_1=1$ or $R_1=0$. The weights of those divergences remain $vp_1$ and $1-vp_1$.

* **First marginal.** Moving from $h$ to $s$ reduces the site 1 marginal divergence strictly. Both the report probability and the conditional positive law move toward the matched value on the same side.
* **Second depth.** The conditional divergence cannot rise. In fact $A''$ increases. For a positive conditional reading $Z$ with untruncated mean parameter $x$, its survival $S(y)=\Phi(x-y)/\Phi(x)$ obeys $S(y+r')<S(y)S(r')$ for $y,r'>0$ by strict log concavity. For that concavity write $\lambda(x)=\phi(x)/\Phi(x)$, giving $(\log\Phi)''=-\lambda(x)(x+\lambda(x))<0$ since $\mu=x+\lambda(x)=\mathbb E Z>0$. Integrating the survival inequality twice gives $\mathbb E[Z^2]/2<\mu^2$. Differentiate $A''=1-\lambda\mu$ to obtain $A'''=\lambda(\mu^2-\operatorname{Var} Z)>0$. Integrate the curvature to compare the shorter negative displacement from $H$ to the longer positive displacement.
* **After a first report.** The higher schedule compares $P=v(1+b)p_2$ with $Pr$. For $u\ge0$ and $P e^u<1$, $d(P\Vert Pe^u)\ge d(P\Vert Pe^{-u})$. Differentiate both sides, obtaining $P(e^u-1)/(1-Pe^u)$ and $P(1-e^{-u})/(1-Pe^{-u})$. Apply the inequality at $u=\log r$, shorten the reciprocal displacement to $q_2(s)/p_2$, then thin the successes to the lower visit multiplier $v(1-a)$. Each step weakly decreases the divergence.
* **After a first blank.** If $s=s_0$, the lower schedule matches exactly. Otherwise put $w=vp_2$ and $Y'=((1+aY)/r-1)/a$. On the lower schedule the rival probability $w[1+a e(q_1(s))]/r$ lies between the truth $w(1+aX)$ and $w(1+aY')$. In particular $X<Y'<Y$. On the higher schedule the rival probability $wr(1-bY)$ is at most $w(1-bY')$, since $(1+au)(1-bu)$ decreases for $u>0$. Thus it suffices by monotonicity in the rival probability to prove
   $$
   d(w(1-bX)\Vert w(1-bY'))\ \ge\
   d(w(1+aX)\Vert w(1+aY')).
   $$
   Use the negative entropy curvature under $u\mapsto w(1-\delta u)$. It equals $w\delta^2/[(1-\delta u)(1-w+w\delta u)]$. At $b$ minus its value at $-a$, the sign is that of $b-a+(1-w/(1-w))u ab$, strictly positive by $w/(1-w)<z$ and $0<u<z$. Integration from $X$ to $Y'$ proves the inequality.

In total $F(t_1)\le D(t_1,s)<D(t_2,h)=F(t_2)$. This completes sufficiency, including equality at the threshold. To see the maximizing claim, at $t_2=v$ use $b=1/z$ and the greatest allowable $a$, which is $\min(1,1/z^2)$.


### Where either ranking is possible

It remains to give finite means reversing each comparison outside the guarantee, and means supporting the other direction. The same site labels can be used throughout.

**A decrease.** Fix finite $m$ and set $n=m+\epsilon(1,0)$ with $\epsilon>0$. At equality the loss as a function of the two rival means has a positive definite Hessian $I$. The positive readings alone contribute the strictly positive diagonal $v p_i A''(m_i)$. The remaining Hessian is the information in the report indicators, positive semidefinite since $J_t$ has its minimum at equality. All optimal shifts tend to zero as $\epsilon\to0$ by compactness and uniqueness at equality. The implicit function theorem for stationarity now gives a smooth optimum nearby. Minimizing the quadratic form on $(\epsilon+h,h)$ gives
$$
F(t)=\frac{\epsilon^2\det I}{2(I_{11}+I_{22}+2I_{12})}+o(\epsilon^2).
$$

Consider this coefficient as $m_2$ grows large. Information on $m_2$ from the report indicators is at most
$$
\frac{v f_2^2}{p_2(1-p_2)}\ \longrightarrow\ 0 .
$$
Revealing the actual visits would give this bound by the Bernoulli formula. Hiding them cannot increase it, by applying the information inequality to each perturbed KL before taking the limit. The Gaussian upper tail is asymptotic to $f_2/m_2$. The first site's information is bounded for fixed $m_1$ by the analogous argument. Thus the mixed entry tends to zero and $I_{22}\to v$ since the conditional variance tends to one. The coefficient tends to $vI_{11}^*/[2(v+I_{11}^*)]$ with $I_{11}^*$ the limit of $I_{11}$. This is strictly increasing in $I_{11}^*$.

The part of $I_{11}^*$ depending on schedule is $f_1^2$ times the excess curvature derived above with $x=p_1$ and $w=z$. This follows by varying only $x_1$ at equality, where the gradient is zero. It gives both cases.

* If $t_1<v^2<t_2$ but $b-a<Cab$, the sign $b-a+(1-z)e(p_1)ab$ is negative for some $p_1$. Take $p_1$ close to zero for $z\le1$ or close to one otherwise.
* For $t_1<t_2\le v^2$, the excess decreases strictly towards zero. For negative $\delta=-u$, the varying factor is $1/[(1/u+k)(1/u-zk)]$ with both denominator factors positive and increasing as $u$ decreases.

Choose a finite $m_1$ giving a strict decrease, then a sufficiently large **finite** $m_2$ to retain the sign in the coefficient, then sufficiently small positive $\epsilon$. This order avoids requiring a uniform expansion in the tails.

**An increase.** Use $m=(0,0)$ and $n=(\epsilon,-\epsilon)$. The shift minimizing the loss has zero first derivative in $\epsilon$ at zero by exchange symmetry and local uniqueness. To first order the lone-report probabilities change by $\pm v\phi(0)\epsilon$, while the two others have zero change. Each lone report starts at probability $v/2-t/4$. Expanding the KL to second order gives
$$
F(t)=\left[\frac{v A''(0)}{2}
+\frac{v^2\phi(0)^2}{v/2-t/4}\right]\epsilon^2+o(\epsilon^2).
$$
For each fixed pair of schedules the coefficient increases strictly. In both expansions the absent cell at $t=0$ is omitted.

**An exact tie.** Interpolate the four means linearly between these two finite constructions. The two matching shifts remain strictly ordered. Continuity forces at least one tie along the path.

## Checks and limits

We first tested a reflection rule at $v=1/2$. Counterexamples above $1/2$ motivated the odds term. The examples here are development checks. Separate derivations checked the classification, including an argument taking one site's mean large while keeping a finite discrepancy at the other site. A critical reader also checked the signs when both rival means are high. The [rational tests](../../tests/test_visit_order.py) compare the conditional curvature calculation with its reduced form, exercise exact equality and check both sides of the boundary. The finite minima use outward bounds on the expected divergence, separate from the proof.

A route affects the information carried by **another site's blank**. The calculation does not imply that an actual field crew should always travel to both sites. Equal marginal visit probabilities, fixed site selection, known search law, independent errors and a single scale adjustment matter. Even assuming the same marginal probabilities at three or more sites leaves their joint search law undetermined. Check the field record before applying a survey comparison.
