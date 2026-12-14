# Bounding posterior tails without sampling a rare field

This is an analytical follow-up to the [development design](DESIGN.md). The prior probabilities and [precision issue](PRECISION.md) are known. The original-shape Enco proposal has been inspected. It includes 28 flat conditional centres above log Earth volume and no samples from the particular prior failure group with 192 km core, 30 km reach and eccentricity 0.98. These facts concern proposal draws under a flat amplitude measure. No conclusion for posterior exceedance probabilities follows directly. Register this supplement before computing a bound on field data. Keep all survey, model, label, prior and sampling rules unchanged. Evaluate both distinct shapes in all three cases, for all three independent volume-prior shifts.

## One dimension suffices for an upper numerator

Let $p$ be the normalized density of independent log volume $t$ in km³, and $P_0$ the exact probability over label $i$ and coefficients $z$ under the contrast proposal, with label probabilities $\pi_i$. Conditional on $(i,z)$ the flat amplitude likelihood in $t$ is a **normalized** Gaussian density $\phi_{d_i^2}(t-t_*)$, where the subscript is variance. For any $k\ge0$ and log threshold $T$,

$$H_k(T)=E_0\int_T^\infty e^{kt}p(t)\phi_{d_i^2}(t-t_*)\,dt.$$

The target is $H_k(T)/H_0(-\infty)$. For each label an upper bound on its conditional numerator is the smaller of

* $\int_T^\infty e^{kt}p(t)\,dt/(\sqrt{2\pi}d_i)$,
* the sum of the componentwise suprema of the prior-weighted functions $e^{kt}\phi_{\tau^2}(t-\mu_j)$ on $t\ge T$, divided by 24.

Indeed, one can bound either density and integrate the other. Each tilted prior component has its maximum at $\max(T,\mu_j+k\tau^2)$. Weight by $\pi_i$ and sum. With $k=0$, $T=-\infty$ this also bounds the total contribution from **any** subset of labels using only its proposal mass and the prior width. With $k=1$ it ensures a finite posterior mean for the independent prior. It need not give a useful numerical estimate of that mean.

## A deterministic lower denominator

Fix a complete label. Write $z\sim N(u,V)$ under its contrast proposal and $a_*(z)=\bar a-g(z-u)$, where $g$ is the observation-noise precision weighted average of the basis rows. Hence $\bar a=c^T(y-m)/h$ and $gVg^T=1/h-d_i^2$ by conditioning the flat amplitude in two stages. With $R$ an upper bound on the Euclidean norm of any nonconstant feature row $B(x)$, the log integral $K(z)$ has gradient given by a nonnegative normalized weighted average of those rows. Since $0\preceq V\preceq I$, Gaussian Poincaré gives

$$
\operatorname{Var}(t_*)\le E_0\|(\nabla K-g)V^{1/2}\|^2\le (R+\sqrt{1/h})^2=S .
$$

This deliberately uses $1/h$ to avoid subtracting nearly equal variances. One can also dominate $\operatorname{Var}(a_*)$ by this variance via iterated conditioning.

Let $L\le\log(10^{-5}\int\exp(m+B u))$ and $U\ge\log(10^{-5}\int\exp(m+B u+\tfrac12 B V B^T))$. Convexity of the log integral in $z$ and concavity of log on positive scalars give $\bar a+L\le E_0[t_*|i]\le\bar a+U$. Each independent component therefore satisfies

$$
E_0[w_j\mid i]\ge
\frac{\exp\!\left[-\{S+\max((\bar a+L-\mu_j)^2,(\bar a+U-\mu_j)^2)\}/(2(\tau^2+d_i^2))\right]}
{\sqrt{2\pi(\tau^2+d_i^2)}} .
$$

This uses Jensen on $x\mapsto\exp[-x/(2(\tau^2+d_i^2))]$, which is convex in the squared distance $x$. Average first over the independent volume labels and then with $\pi_i$ in log arithmetic. Use all positive probabilities. The same calculation supplies a lower mass for any label subset. Bound a subgroup probability using the upper numerator on that group divided by that upper plus the lower on its complement.

## Geometric envelopes

Use the exact WGS84 authalic radius for $D$ in all area terms. The released code uses $2\times6371.007180918$ km inside its clamped directional rim. Both rim conventions satisfy the bounds $0\le{\rm rim}\le1$ used here.

Use the realized, nonconstant production basis. For an amplitude $A$ and power $p_b$, one global choice is

$$R^2=\frac{7 A^2}{3}\left(1+\sum_{j=1}^3 j^{-2p_b}\right)
+\text{support}^2\sum_{j=1}^3 j^{-2}.$$

The radial factor is in $[0,A/\sqrt 3]$ even inside the first surveyed radius. In the continuation it is a step plus the unfilled fraction times a number in $[0,1]$. The sine and cosine squares pair exactly. Variance matching gives the displayed three-order upper irrespective of the eight-order spectrum. Each local term is bounded by support divided by order. Thus $|Bu|\le R\|u\|$ and $BVB^T\le R^2$.

Set $\eta=e/(1-e)$, $\alpha=1/[L_{\rm reach}(1-e)]$, $C=2\pi 10^{-3}s^2/(1+\alpha s)$, $q_D=\sqrt{s^2+D^2}$. The still-air disk integral at this $\alpha$ is $C[1-(s/q_D)\exp(-\alpha(q_D-s))]$. For each radius the angular mean of exponential drift is $I_0$ of a nonnegative argument. It is at least one, and at most $I_0(\alpha e r)$ even for tapered drift. Dropping dilution above and extending to the infinite tangent plane therefore bounds the drift integral by $C\exp[\alpha s(1-\sqrt{1-e^2})]$. The opposing-ray penalty in log thickness is at most $3\log(1+\eta u_{\rm opp}/4)$ in magnitude. Add $0$, $3\log(1+\eta/2)$ or $3\log(1+2\eta)$ for the ordinary, finite or extended dilution branch. These follow from core times one minus core at most one quarter and deflection in $[0,2]$. Subtract the total penalty and $R\|u\|$ in the lower log integral. Add $R\|u\|+R^2/2$ in the upper.

No selection of favourable azimuths, importance draws, integration grids, controls or labels is allowed. The bounds concern the full continuous spatial integral for the specified conditional Gaussian model in exact arithmetic. Floating-point evaluations are numerical checks with reported residuals, without certified directed rounding. Do not transfer the argument to the historical amplitude models, to conditioned intervals or to an inferred true deposit.

## Checks and reporting

1. Verify the Gaussian algebra and denominator against analytically integrated constant-feature fields, a finite two-cell field with one latent normal and positive quadrature, repeated coordinates, and correlated noise. Verify tilted bounds for $k=0,1$ by direct integration and deliberately displaced component centres.
2. Check basis envelopes and separated mean bounds against the full API near the vent, first sampled radius, and outer rim over all dilution branches and scales. Verify the planar identity by independent angular Bessel integration. Test both transport modes and still air. Preserve discrepancies above $10^{-8}$ log units separately.
3. Report log denominator bounds, thresholds at 100, 10,000, 1,000,000 km³ and Earth volume, an upper on the full mean, and the 192/30/0.98 group bound for every case. Compute an upper on any proposal mass lost at inversion plateaus and the total probability of the unvisited set. The latter is a post hoc diagnostic. Keep vacuous results. Compare to analytical controls and importance estimates without treating Monte Carlo fluctuations as deterministic contradictions.
4. Compare the independent-prior Earth exceedance upper with published lower bounds under the original amplitude priors only where case, sampling domain and conditioning match. Specify whether a bound conditions on the full label list or on a retained subset. No default change or geological calibration follows. Report and investigate failures before interpreting a bound.
