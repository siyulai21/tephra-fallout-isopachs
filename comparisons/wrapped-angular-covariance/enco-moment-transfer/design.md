# Can a volume constraint within each label settle the Enco percentile?

[Common-coordinate calculation](../enco-overlap/README.md) · [Attainable probabilities](../enco-residual/design.md) · [Intercept precision](../enco-precision/README.md)

## Purpose

The original Enco posterior puts the survival probability above 10,000 km³ between about 0.0199 and 0.0436. The earlier upper transfers a probability from the planar-normalized model using an inequality valid for **every** event. The residual comparison shows that the source ceiling alone permits a target event above 0.025. This follow-up instead uses that the event is a threshold on the integral of a positive field. It is exploratory, formulated after those two studies and before computing the new volume-specific limits.

Use the same unscreened original law $P$, planar-normalized law $Q$, historical inputs, archived geometry, all 225,792 labels per survey, reports and Earth volume convention as the common-coordinate calculation. Use Enco as primary and Huilo as a bounded-reading control because those two cases already have the matching 2,112-vertex whole-disk moment numerators. Satsuma has no such calculation here. The volume $V$ is the integral of coherent regional thickness on the complete disk, converted to km³. It excludes local bed noise. This study does not estimate a physical eruptive volume from an unrealistic model tail.

**Primary decision.** Does a new upper on $P(V>10^4)$ at Enco fall strictly below 0.025, forcing the original 97.5th percentile to be at most 10,000 km³? Keep all four previous thresholds of 100, 10,000, one million and Earth volume for both surveys and both models. Preserve the earlier lower limits, resolved comparisons and unresolved cases. The aim is to sharpen upper limits. Failure to place an upper below the cutoff cannot place the true percentile above it.

## First condition on the label

Use $p_i^\pm,q_i^\pm$ for normalized posterior mass bounds at a label $i$. Under $Q$ write $w_i$ for its prior times point likelihood, $A$ for any remaining reading event, and $Z_i^-\le w_i Q(A\mid i,\text{points})$. The preceding calculation gives an upper $M_i^+$ on $w_i E_Q[V\mid i,\text{points}]$ from positive integrated kernel weights and enlarged basis values. Therefore

$$
E_Q[V\mid i,\text{points},A]\le U_i=M_i^+/Z_i^-,
\qquad
x_i=Q(V>T\mid i,\text{points},A)\le h_i^{(1)}=\min(1,U_i/T).
$$

The first step drops the event only from the nonnegative numerator. The inequality on $x_i$ is conditional Markov. The full-posterior Markov control uses $U=\sum_iM_i^+/\sum_iZ_i^-$ and $\min(1,U/T)$. Report these simple controls before using additional probability ceilings.

## A conditional Gaussian control

Condition further on all completed readings and every regional coefficient except the whitened intercept. The latter enters every log thickness with coefficient 4. Its remaining variance gives a constant log-volume variance within each covariance group,

$$
\sigma^2=\frac{16}{[C_*^{-1}]_{00}}
 =\bigl(1/16+\mathbf 1^\mathsf{T}\Sigma^{-1}\mathbf 1\bigr)^{-1},
$$

where $C_*$ is the coefficient covariance after all readings and $\Sigma$ is the full conditional noise covariance including preservation, measurement and training regularization. This conditions on more coefficients than the earlier residual calculation. The residual standard normal is independent of the conditioning variables. Restricting the completed readings to $A$ preserves that independence. Hence for one label

$$
V=W\exp(\sigma Z-\sigma^2/2),\qquad Z\sim N(0,1),\qquad
Z\ \text{independent of}\ W,\qquad E[W]\le U_i .
$$

Here $W$ is the conditional mean volume given those variables. The field need not be radially monotone. For $\sigma>0$ and $x>0$ put

$$
g_\sigma(x)=\Phi(y),\qquad y=(\log x-\sigma^2/2)/\sigma,\qquad g_\sigma(0)=0 .
$$

Then $x_i=E[g_\sigma(W/T)]$. The derivative is $\phi(y)/(\sigma x)=\phi(y+\sigma)/\sigma$ and the curvature has sign $-(y+\sigma)$. The tangency equation for a line from zero is $\phi(y_*)/\Phi(y_*)=\sigma$. The ratio decreases continuously from infinity to zero, since its derivative is the negative of itself times $y+\phi(y)/\Phi(y)>0$. The latter inequality follows from the mean of a normal truncated above at $y$. In particular $y_*>-\sigma$.

The ratio $g_\sigma(x)/x$ increases to this tangency and decreases afterwards. Put $x_*=\exp(\sigma y_*+\sigma^2/2)$ and $a_*=\phi(y_*+\sigma)/\sigma$. The least concave majorant is $a_*x$ for $x\le x_*$ and $g_\sigma(x)$ thereafter. It is increasing, the slopes agree at the join, and any concave majorant must cover the chord from zero to the tangency. Jensen gives $h_i^{(2)}$ by evaluating this function at $U_i/T$.

For every positive finite argument the majorant is strictly below $\min(1,x)$ in exact arithmetic. For the curved part, a positive lognormal of mean one has strictly positive mass on both sides of any positive finite threshold. Thus $g_\sigma(x)<\min(1,x)$. At tangency the same inequality gives $a_*<1$ and $a_*x_*<1$. The improvement need not be numerically resolved. At $x=0$ the bounds agree. As $\sigma$ decreases to zero, $y_*$ tends to infinity but $\sigma y_*=y_*\phi(y_*)/\Phi(y_*)$ tends to zero. Consequently $x_*,a_*$ tend to one and the majorant tends to Markov's bound, including at $x=1$. For $\sigma=0$ use Markov directly. A degenerate lognormal gives the strict step $\mathbf1\{x>1\}$, whose least concave majorant agrees with Markov even at the tie.

## Transfer to original transport

For each label write $d_i$ for the displacement in the previous common-coordinate calculation using the covariance **after point readings and before bounded readings**. The conditional comparison curve for the original probability at fixed normalized probability $x$ is $G_d(x)=\Phi(\Phi^{-1}(x)+d)$. It is exact as an upper envelope over arbitrary events in the point-only case and remains an upper under the convex reading event at Huilo. Thus each choice of caps $h_i$ gives

$$
Q(V>T)\le\min(1,\sum_i q_i^+h_i),\qquad
P(V>T)\le\min(1,\sum_i p_i^+G_{d_i}(h_i)).
$$

These two direct limits precede the additional constraint. Let $r$ be the least of the direct $Q$ ceiling, the full Markov control and the preceding $Q$ upper limit. The preceding $Q$ limit at Enco is an input to the common-coordinate calculation. At Huilo it is a transfer from an already established $P$ upper bound, which remains fixed throughout. No recursive updates are made.

For every $\lambda\ge0$, using $\sum_iq_i^-x_i\le r$ gives

$$
P(V>T)\le
\lambda r+\sum_i\max_{0\le x\le h_i}\{p_i^+G_{d_i}(x)-\lambda q_i^-x\}.
$$

At zero price take $x=h_i$. With a vanishing lower label denominator $Z_i^-$ take the cap as one. If $q_i^-=0$ a positive price still permits $x=h_i$. The numerical study requires positive masses in log space so these cases are analytical limits only. For $d_i>0$ and $\lambda>0$ the maximizing size is the smaller of $h_i$ and

$$
\Phi\left(\frac{\log p_i^+-\log q_i^--\log\lambda}{d_i}-\frac{d_i}{2}\right).
$$

At $d_i=0$ take the cap if $p_i^+>\lambda q_i^-$ and zero otherwise. Both are optimal at equality. Apply the same calculation to Markov and Gaussian caps, also using $h_i=1$ as an aggregate-only comparison. Keep all earlier ceilings as candidates, and report both separate results and best ceilings. No lower limit on the new event follows from failure of the dual to separate.

## Numerical choices fixed before scoring

* Reopen the verified overlap checkpoints. Verify survey and array identities, all group and shape counts, the normalized full log moment ceiling from group sums and the full evidence. Verify the intercept covariance in coefficient and noise coordinates for every group. Retain both 64- and 256-cell Huilo denominators with 256 primary. Compare point-only controls at Enco. Require all finite positive masses and numerators in log space, and preserve any unresolved rounding or underflow.
* Solve the tangency in log space. Start at $-\sigma$, increase a positive right endpoint until the sign changes, and bisect 64 times. Expand the final bracket by $10^{-10}$ on each side and keep its left end at least $-\sigma$. Require the two signs and a width below $10^{-8}$. For arguments at or above the upper tangency abscissa use $g_\sigma$. Below it use the line with slope $\phi(y_{\rm left}+\sigma)/\sigma$, capped by Markov. This slope is at least $a_*$ since $\phi$ decreases on the nonnegative half-line. Use logs for $U_i/T$, the cap, normal quantile and normal tail. A cap of exactly one gives $G_d(1)=1$. Count losses of resolution.
* Retain prices zero, one and both final endpoints after 28 bisections in $\log\lambda\in[-32,32]$, using the same budget search as the preceding transfer. A missed optimum or tie cannot invalidate a price. Recompute every objective at its chosen price. Use logarithmic positive differences or the larger positive term on unresolved cancellation. Independently compare the direct and penalized terms with ordinary-scale or alternate log evaluations. Carry an explicit reserve for tiny individual contributions, distinguish this from ordinary rounding, and retain the larger safe alternative on numerical ambiguity.
* At every survey, threshold and method also recompute the selected ceilings with adverse input changes. Enlarge the earlier aggregate $Q$ ceiling by $10^{-8}$, unnormalized log moment numerators by $10^{-7}$ and each unnormalized log evidence interval by $10^{-7}$ at both ends. Rebuild normalized mass bounds. For the Gaussian calculation use $\max(0,\sigma-10^{-8})$, since the excess log variance can be absorbed into the independent multiplier $W$ with unchanged mean. Enlarge $d_i$ by $10^{-8}$ and all final probability ceilings by $10^{-8}$, capped at one. Also allow $10^{-8}$ on any earlier competing probability. Report a new cutoff or ordering only if both calculations support the same strict conclusion. This is sensitivity analysis, without a directed-rounding guarantee.
* Before field scoring test constant and mixed multipliers, the tangency and lognormal limit down to near-zero $\sigma$, $x=0$, small positive ratios, the failure of Jensen on the unmodified curve below its inflection, ties at zero displacement and extreme probabilities. Include a control where the cap is active and another where the aggregate budget binds. Compare direct conditioning and numerical integration of a manufactured Gaussian log field with the stated upper limits. Require probability agreement within $10^{-8}$ for exact controls, conditional variances within $10^{-8}$ and log masses or positive integrals within $10^{-7}$. Preserve failures and withhold affected conclusions pending investigation.
* Archive all input references, controls, moment and evidence summaries, applied orders, prices, activation counts, direct and constrained ceilings, numerical residuals and CPU use. A price result is an upper bound. No inference about attaining it or about a different calibration target is intended.
