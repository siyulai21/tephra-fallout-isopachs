# Does convexity of the volume integral further constrain Enco’s tail?

[Conditional moment study](../enco-moment-transfer/README.md) · [Coordinate transfer](../enco-overlap/README.md)

## Scope and decision

This exploratory follow-up was formulated after the earlier conditional lognormal calculation put the original Enco probability above 10,000 km³ between about 1.99% and 3.60%. Its unresolved 2.5% comparison is primary. The calculation also checks 100 km³, one million km³ and the volume of Earth. Retain Huilo as the two-bounded-reading control at both 64 and 256 event cells, with 256 primary. Use exactly the same data, historical geometry, likelihood, original $P$, planar-normalized $Q$, all 225,792 positive labels, and 2,112-vertex normalized moment upper numerators. The same continuous coherent regional volume $V$ in km³ is the variable of interest. These are model probabilities. They cannot establish physical plausibility.

Before the new calculation, preserve the previous bounds and classify strict determinations using both ordinary and adverse inputs. A ceiling below 0.025 suffices for a 97.5th percentile no larger than the threshold. A ceiling exceeding 0.025 leaves that question open unless a separate lower bound exceeds it. Preserve unresolved comparisons, checks for either model and any evidence against the argument. No survey, probability budget or model is to be selected from the new outcomes.

## Gaussian sections of an integral

Work separately at each native label, under $Q$ after conditioning on exact reports. Use standard Gaussian coordinates $Z$ for the regional coefficients and the remaining reading innovations. The bounded reports impose a fixed convex event $A$ in these coordinates. At Enco take the whole space. The same common-coordinate law under $P$ is a translation $Z+\delta$ before applying $A$. This follows from the exponential tilt by $\exp(u\beta_0)$ of the whitened intercept under the point-conditioned Gaussian. Its norm is $d=u\sqrt{C_{00}}$ with $C$ the coefficient covariance before the reading event and $u\ge0$ as in the earlier comparison. Set $\delta=0$ when targeting $Q$ itself.

The spatial thickness is the exponential of an affine function of $Z$ at every location. The bounded measurable basis and finite positive integrated transport weights give a positive finite volume everywhere, with finite first moment. Hölder gives convexity of $f=\log V$ along every segment. After conditioning on all completed readings and all nonintercept coefficients, one independent standard normal coordinate remains with constant loading $\sigma>0$ on $f$. Choose its sign so the loading is positive. This is the conditional log-amplitude SD in the preceding study. $A$ is independent of this coordinate. In this coordinate system the translating vector has component $\delta_0=u\sigma/4$ and remaining norm $b=\sqrt{d^2-\delta_0^2}$ when targeting $P$. The factor four is the intercept column. Any smaller positive loading can be isolated by splitting off an independent Gaussian part and absorbing the remainder into the other coordinates.

For arbitrary translation $v$ let

$$
F(t,v)=\Pr(f(Z+v)\le t,\ A(Z+v)),\quad
a(v)=\Phi^{-1}\Pr(A(Z+v)),\qquad
q(z,v)=F(\cdot,v)^{-1}(\Phi(z))\quad(z<a(v)).
$$

At an unrestricted event $a(v)=+\infty$. Do not normalize this subprobability CDF before taking its probit. The active event has positive mass at every finite shift. The independent intercept makes $F$ strictly increasing in $t$, with derivative continuous and positive by Gaussian convolution. Translation derivatives follow by differentiating the Gaussian density, dominated on compact shift sets, including for unbounded $A$. The same convolution over the other coordinates gives joint continuity of the thickness derivative. Thus $q$ is differentiable in the interior.

Use A. Ehrhard’s inequality for convex sets in finite-dimensional standard Gaussian space, as in *Symétrisation dans l’espace de Gauss* (1983). For $0<\lambda<1$ the Gaussian probit of the Minkowski combination of two convex sets is at least the same affine combination of their Gaussian probits. The combination of the sections for $(t_1,v_1)$ and $(t_2,v_2)$ lies in the section at their affine combination, by convexity of $f$ and $A$. Hence $\Phi^{-1} F$ is jointly concave in $(t,v)$. Its hypograph is the epigraph of $q(z,v)$ after exchanging the two scalar coordinates. In particular $q$ is jointly convex on its domain.

At the level $q(z,\delta)=\log T$ write $\ell=q_z>0$ and $g=\nabla_v q$. For a fixed section the directional probability derivative along any unit vector $w$ is $E[(w^\mathsf T Z)1_{\rm section}]$. At fixed probability this lies between the two halfspace scores $\pm\phi(\Phi^{-1}F)$, by exchanging mass across a threshold on $w^\mathsf T Z$. Thus $\|\nabla_v\Phi^{-1}F\|\le1$. Implicit differentiation gives $\|g\|\le\ell$. Since $g_0=\sigma$ exactly, $\ell\ge\sigma$ and

$$
g^\mathsf T\delta\le \sigma\delta_0+b\sqrt{\ell^2-\sigma^2}.
$$

These derivatives concern shifts of the probability law, including the induced change in the event probability. They do not assume the event and log volume are independent.

## A lower bound on the target sublevel mass

Put $a=a(0)$ and $x$ an upper bound on $E_Q[V1_A\mid\mathrm{label,points}]/T$. Use the integrated moment numerator divided by the normalized model's unnormalized **point** weight and $T$. The numerator bounds the event-restricted expectation by dropping only its nonnegative numerator restriction. The joint support plane at $(z,\delta)$ gives

$$
\log x \ \ge\ \log\int_{-\infty}^a \exp(q(y,0)-\log T)\,\phi(y)\,dy
\ \ge\ S(\ell)-\ell z,
$$

$$
S(t)=t^2/2+\log\Phi(a-t)-\sigma\delta_0-b\sqrt{t^2-\sigma^2},\quad t\ge\sigma .
$$

The left integral uses the actual subprobability quantile change of variables, including the probability of $A$. A lower bound on $a$ suffices throughout. Thus $z\ge\inf_{t\ge\sigma}(S(t)-\log x)/t$. With a computed lower bound $z_-$ and upper target event probability $\alpha_+$, the target conditional survival probability is at most

$$
h=1-\Phi(z_-)/\alpha_+.
$$

Use the target's own event probability here. The source and target can have different probabilities of satisfying the same reading event. Apply each cap before aggregating over native labels.

For a check on normalization, let $X,W$ be independent standard normals, $f=(X+W)/\sqrt2$ and $A=\{X\le0\}$. With $Y=f$ and $U=(W-X)/\sqrt2$, $Y,U$ are independent and $A=\{Y\le U\}$. The normalized conditional CDF is $1-(1-\Phi(t))^2$. Its probit at zero falls strictly below the average of the probits at $-1$ and $1$, contrary to concavity. This counterexample retains a positive independent Gaussian intercept.

In the unshifted no-event case the minimizing $t$ is $\max(\sigma,\sqrt{\max(0,-2\log x)})$. The resulting ceiling $\Phi(\log x/t-t/2)$ is attainable in the unrestricted Gaussian affine family with an independent intercept and another Gaussian coordinate of loading $\sqrt{t^2-\sigma^2}$. Such an affine field need not lie in the historical dispersal family.

## Numerical lower optimization without assuming root accuracy

The first two terms of $S(t)$ give the log moment generating integral of one standard normal restricted above by $a$. Its second derivative is a positive truncated variance. The remaining nonconstant term is convex, so $S$ is strictly convex for $t>\sigma$. At $w>\sigma$, put $N(w)=wS'(w)-S(w)+\log x$. Its derivative is $wS''(w)>0$. The affine tangent is a global minorant, giving

$$
\frac{S(t)-\log x}{t}\ \ge\
S'(w)-\frac{N(w)}t\ \ge\
S'(w)-\frac{\max(N(w),0)}{\sigma}.
$$

Maximize these lower limits over proposed tangents. An unsuccessful price search cannot strengthen the argument spuriously. If $b=0$ allow the right derivative at $w=\sigma$. When $b>0$ use $w>\sigma$ only. For $a=\infty$ omit the normal-tail term and its derivative. For finite $a$ the derivative is $-\phi(a-w)/\Phi(a-w)$, using a scaled complementary error function in the negative tail.

* For each group, each target and each threshold use the first endpoint above $\sigma$ at $\sigma+10^{-6}$, the endpoint 64 and the final bracket endpoints from 40 bisections on the sign of $N$ between them. Include $\sigma$ for $b=0$. Use stable $\sqrt{(w-\sigma)(w+\sigma)}$. Retain unbracketed counts and check all proposed minorants independently by convexity or direct evaluations on controls. Use a finite lower event probit truncated **downward** to at most 8 at Huilo. If its value is below $-40$, skip this improvement at the label and take cap one. Enco uses $+\infty$. Use inverse log probabilities, log normal tails and stable complement differences. A vanishing target upper event or nonpositive intercept variance fails the calculation. Count any other numerical fallback or lost resolution. Apply a $10^{-7}$ downward allowance to each proposed lower bound on $z$ before computing the conditional ceiling. Retain all earlier bounds independently.
* Verify the no-event, unshifted control against the closed formula, and at both targets test affine examples, positive sums of two lognormal contributions, one- and two-sided convex reading events and an independent shift calculation. Include a demonstration that the normalized conditional probit need not be concave. Check the affine response to translation, the all-reading intercept variance, the point displacement and unnormalized point and event log masses. Use $10^{-8}$ on direct Gaussian probabilities and conditional variances and $10^{-7}$ on log masses. Require the calculated ceilings to cover independently evaluated examples within $10^{-8}$. Preserve any failure and withhold affected comparisons pending resolution.
* To reduce work, skip the tangent improvement for any label with target upper log posterior mass below $-40$, setting its new cap to one. Include every such label at its full upper mass in the direct sum. Report the summed upper mass skipped. Retain every label for normalizing and for the previous conditional Markov and lognormal bounds.
* For the direct limits use the smallest of the earlier and new per-label caps. Also apply the preceding aggregate price search. For an allowed normalized survival size $y_i$ the original-model survival is at most $\min(G_{d_i}(y_i),h_i^P)$, where $h_i^P$ is this new original cap. It suffices for the dual to clip the normalized size at $\min(h_i^Q,G_{d_i}^{-1}(h_i^P))$, since this preserves the attainable upper reward while reducing the nonnegative cost. This clipped size is a surrogate for pricing. Keep the **unclipped** $h_i^Q$ for all reported normalized-model probability ceilings and the best external $Q$ budget. Report direct and priced upper limits, all multipliers and earlier comparisons.
* Repeat the adverse-input analysis of the preceding study. Increase the unnormalized log numerator by $10^{-7}$ and expand all joint and point log mass intervals by $10^{-7}$ per endpoint. Keep the known event probability one at Enco. At Huilo use the lower source and upper target log event probability after subtracting opposite point endpoints, capping above by zero. Lower the intercept SD by $10^{-8}$, use the correspondingly smaller independent intercept projection and increase the full displacement by $10^{-8}$ when comparing against $P$. These substitutions permit a larger remaining directional shift. When comparing to $Q$ itself the displacement remains zero. Expand any external probability ceiling by $10^{-8}$ and any final calculated ceiling by another $10^{-8}$ up to one. Keep a separate $10^{-8}$ adverse change to a competing floor. No formal directed floating-point certification is claimed.
* Record exact source, array and study identities, coverage and numerical diagnostics, computation cost and all probability decisions. Use the stated fixed thresholds with strict agreement of nominal and adverse decisions. Do not set new comparisons from a favorable subset. The comparison concerns only these two specified historical Gaussian hierarchies and the named thresholds.
* Compute the unrestricted-event complement with a log Gaussian survival function. At finite events require $\log\Phi(z_-)\le\log\alpha_+$ and evaluate the positive difference with a stable logarithm. Treat equality as unresolved and use the unit cap in that label. Do not convert an inconsistency to a numerical zero. Record any such fallback. Keep an upper allowance for tiny contributions as in the preceding conditional study.
