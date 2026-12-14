# Distinguishing numerical error from implausible fallout

[Study and results](README.md) · [Reproduction](reproduce.md) · [Transport comparison design](../transport-normalization/design.md)

All calculations here refer to the [29-case archive](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4/eruptions) and specified experimental refits on those same observations. The archived Enco survey spans 5.96–23.35 km in the authalic equal-area chart. Its 41 measurements and one minimum fitted as a point allow exact Gaussian conditioning within each discrete component. Other surveys can include bounded observations. In those cases the calculations below condition on the stored weighted approximation to the posterior.

## An independent check without simulating fields

Write $m_i(x)$ for the transport log mean in component $i$, $B_i(x)$ for the basis row and $\beta_i\sim N(b_i,C_i)$ for its coefficient vector after conditioning. The component weight is $w_i$. With $x$ in the authalic disk, $dA$ in km² and thickness in cm,

$$
V_i(\beta) = 10^{-5}\int \exp[m_i(x)+B_i(x)\beta]\,dA .
$$

The **conditional expectation** of volume follows directly from the normal moment generating function,

$$
M_i=10^{-5}\int\exp[m_i+B_i b_i+\tfrac12 B_i C_i B_i^\top]\,dA .
$$

The reported principal estimate integrates a pointwise mixture median. The quantity $\sum_i w_i M_i$ here is a diagnostic for extreme values. A small fraction of implausibly large fields can dominate it.

Let $v_i=V_i(b_i)$ and let $a_i$ be the spatial average of the basis weighted by $\exp(m_i+B_i b_i)$. For any perturbation $\delta$, Jensen's inequality gives

$$
\log V_i(b_i+\delta) \ge \log v_i + a_i\delta .
$$

The right side is Gaussian with variance $\sigma_i^2=a_i C_i a_i^\top$. For a threshold $u>0$, the tangent and Markov's inequality give

$$
\sum_i w_i\,\Phi\!\left(\frac{\log v_i-\log u}{\sigma_i}\right)
\ \le\ \Pr(V>u)\ \le
\sum_i w_i\min(1,M_i/u).
$$

Each calculation includes the random intercept. The inequalities hold exactly on **each positive quadrature grid** before floating point rounding. Agreement between the two rules is evidence about discretization. It does not prove exact integration of the continuum. The upper bound can be loose. A reported zero can reflect floating point underflow of a Gaussian tail. Small lower bounds alone cannot establish that extreme draws are rare.

In the [catalogue table](posterior-tails.csv), the thresholds are $10^4$ and $10^6$ km³ and the volume of a sphere with Earth's surface area, $4\pi R^3/3$ for authalic radius $R$. The first two are stress diagnostics with fixed orders of magnitude. The sphere is an intentionally extreme physical sanity check. None is a censoring threshold or a prior. A count of zero in a finite draw archive has limited meaning for rare events. The [Enco family table](enco-families.csv) reports whole-mixture contributions, so its columns for probabilities and moments sum to the corresponding totals. [Implementation](../../../benchmarks/wrapped_angular/enco_tail.py)

The [survival table](survival.csv) evaluates the bounds and counts at log-spaced thresholds with 20 points per decade plus the reference sphere and the 64 largest draws for each survey. The graph displays the empirical fraction as a step function at these thresholds and marks its left limit at the unique largest draw. The true empirical curve can have additional jumps between thresholds. The bounds describe the distribution, so finite sample frequencies can fall outside them.

## Full Enco mixture and screening

The [screening audit](../../../benchmarks/wrapped_angular/enco_screen.py) rebuilds the pre-screen mixture from the point likelihood. It uses the prior shape, dilution, scatter and covariance weights from the original kernel. For each covariance group let $K$ be the observation covariance, including bed scatter, recorded log errors and the original diagonal regularization. Factor $K=LL^\top$. With observation basis $B$, observed log thickness $y$ and transport means $m_i$ at training sites, define $P=L^{-1}B$ and $z_i=L^{-1}(y-m_i)$. The posterior coefficient mean is $P^\top z_i$ and the covariance is $I-P^\top P$. Prior component probabilities receive likelihood weights proportional to $\exp(-z_i^\top z_i/2)/\prod_j L_{jj}$.

For this survey the first screen uses exact point likelihoods. A second step removes components with normalized weights at most $10^{-8}$. Reapplying both screens reproduces all 31,715 sorted weights of the archived fit. If the discarded posterior mass is $\epsilon$, the full CDF is $(1-\epsilon)F_\mathrm{kept}+\epsilon F_\mathrm{omitted}$. The absolute CDF error is at most $\epsilon$ anywhere. There is no comparable relative bound on the conditional mean or on a quantile in a region of low density. The full calculation retains log weights for an independent check of the first moment by log-sum-exp when individual probabilities underflow. [Full and retained diagnostics](enco-screen.csv)

### A lower bound independent of the Earth mesh

The original pre-screen expectation is difficult to integrate because a few components have very narrow distal peaks. The following check establishes the scale of the problem without resolving those peaks. It concerns the original polar mean, including any supported local direction terms. The [released Enco input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/data/inputs/mocho-enco-field-sections-fitting.csv) has zero local support. The [same calculation](point-wedges.csv) covers all seven archive surveys with point likelihoods, including El Chichón with active local support.

Take a wedge within $\delta=0.5^\circ$ of **each component's own bearing**, at disk radii $r_0=800$ to $r_1=900$ km. Its area is $(r_1^2-r_0^2)\delta$ with $\delta$ in radians. Wedges can differ because each term bounds an integral under a different mixture component. These locations were chosen after diagnosing the extreme shapes. The bound uses only nonnegative contributions.

Write $q(r)=\sqrt{r^2+s^2}$, $q_j=q(r_j)$ and $c=\cos\delta\sqrt{1-(r_1/(2R))^2}$. The along-wind projection $d$ satisfies $d\ge cr$. Thus $q-s-ed$ is bounded above by the greater endpoint value of the convex function $q-s-ecr$. In the original transport mean use this upper bound inside the negative exponential, $q_0$ for the numerator of the prefactor and $q_1$ for the inverse-cube term. For the dilution corrections take opposing variance one, $1-d/q\le1-cr_0/q_0$, $s/q\le s/q_0$, $1-s/q\le1-s/q_1$, and the strongest of the three available dilution penalties. This gives a uniform lower bound $m_*$ on each wedge.

Outside the inner continuation the seven radial steps and angular taper each have magnitude at most one. Normalizing the wrapped spectrum preserves the reference variance. For each local directional pair of order $j$, the norm is at most $H/j$ where $H$ is the fitted support. With amplitude $A$, power $p$ and the constant intercept basis value 4, Cauchy–Schwarz gives

$$
B b \ge 4b_0-\sqrt{\frac{7A^2}{3}\left(1+\sum_{j=1}^3 j^{-2p}\right)+H^2\sum_{j=1}^3 j^{-2}}
\,\lVert b_\mathrm{rest}\rVert_2 .
$$

Here $b_\mathrm{rest}$ excludes the intercept. Using that bound in $\exp(m_*+Bb)$ and dropping the nonnegative variance term gives a lower bound on the expected thickness everywhere in each wedge. The [result](wedge.json) multiplies by wedge area and component weight before summing in log space. Arithmetic here uses floating point. The order of magnitude is the relevant diagnostic. The bound concerns the mathematical model in the unscreened mixture. It has no interpretation as an estimate of actual deposit volume.

## What planar normalization changes after fitting

Write $\alpha=1/[L(1-e)]$ for reach $L$, eccentricity $e$ and $s$ for the core scale. Even before dilution, the original kernel

$$
K=100\,\frac{1+\alpha q}{1+\alpha s}\left(\frac{s}{q}\right)^3
\exp[-\alpha(q-s-ed)]
$$

can have an off-centre maximum. Since $d\le r$ and $\min_{r\ge0}(q-er)=s\sqrt{1-e^2}$, the log gain from the exponential alone cannot exceed $D=\alpha s(1-\sqrt{1-e^2})$. The prefactor is at most $100(s/q)^2$. Planar normalization subtracts $D$ from $\log K$ everywhere, giving an upper envelope of $100(s/q)^2$ cm. Tapering instead gives exponent $-\alpha(q-s)(1-ed/q)$, hence an envelope of $100(s/q)^2\exp[-(q-s)/L]$ cm. The additional dilution factors never raise the kernel. These bounds are for the transport means before the Gaussian residual is applied.

The intercept is crucial when interpreting the refitted models. Let $e_0$ select the intercept coefficient, so $B e_0=4\mathbf{1}$, and put $t=D/4$. Within any Enco component, subtracting $D$ from the log mean adds $tB e_0$ to the observation residual. The normalized component's posterior parameters become

$$
b'=b+t(I-C)e_0,\qquad C'=C.
$$

At a new position $x$, the change to the conditional log thickness mean is therefore $-tB(x)Ce_0$. A well-determined intercept can compensate much of the imposed shift. Expanding the point-data Gaussian likelihood gives the log evidence change for that component,

$$
\Delta\ell=-tb_0-\tfrac12t^2(1-C_{00}).
$$

Applying this expression to the archived component log weights and renormalizing matches [direct refitting](normalization.json) to within $1.61\times10^{-10}$ in log weight across the unscreened Enco mixture. These identities require the same observations, design, covariance settings, dilution weights and Gaussian point likelihood. They need not apply directly to a reweighted sample of latent censored measurements.

The [crossed calculation](enco-exchange.csv) evaluates each set of refitted conditional component laws under all three choices of component weights. In every run the component index means the same scale, shape, dilution rule, covariance and observation scatter. All components are included, before screening. The diagonal gives the actual fitted models. The off-diagonal entries are counterfactual combinations for diagnosing the mechanism. They have no role as alternative eruption reconstructions. In particular, assigning a large mass from one model to an extreme conditional law supported only weakly by another can generate huge expectations.

### A mesh-independent comparison of likelihood reweighting

A bound in the opposite direction is useful for the two corrected transport laws. Write $B=(4,u^\top)$ and $N$ for the residual norm bound used for the wedge. That bound holds inside the inner continuation too. Each modified radial step has unscaled form $a+(1-a)z^3$ with $a,z\in[0,1]$, so the step remains between zero and one. The wrapped variance normalization and local directional norm bounds are unchanged.

Direct Gaussian conditioning gives $C=I-P^\top P\preceq I$. For $c=C_{\mathrm{rest},0}$, the residual contribution to the log of expected thickness is at most

$$
B b + \tfrac12 B C B^\top
\le 4 b_0 + 8 C_{00} + N\lVert b_\mathrm{rest}+4c\rVert_2 + \tfrac12 N^2.
$$

Call the right side $A_i$ for component $i$. Integrating the common $100(s/q)^2$ transport envelope analytically through the outer disk radius $\rho_\mathrm{max}$ gives

$$
E[V]\le \sum_i w_i\; 10^{-3}\pi s_i^2
\log\!\left(1+\frac{\rho_\mathrm{max}^2}{s_i^2}\right)\exp(A_i).
$$

For the unscreened Enco posterior this gives [upper bounds](normalization.json) of $8.89\times10^{11}$ km³ for planar normalization and $1.08\times10^{11}$ km³ for tapered advection. They deliberately give up angular and radial detail. They are useful only for a gross comparison to extreme lower bounds.

For a counterfactual calculation, hold the **normalized conditional laws** fixed. Replace their component probabilities with those of the original archive before screening. Apply the same 800–900 km wedge argument while subtracting $D$ from its transport lower bound. The resulting expectation is at least $8.91\times10^{30}$ km³. Thus changing only the weights from those of the archive to those of the normalized fit reduces expectation by more than $10^{19}$ in this comparison. It demonstrates why the likelihood response to the changed amplitude prior matters. It does not partition the change uniquely between two interacting effects.

## Two separate numerical experiments

**Legacy replay.** Use the archived posterior and the original two-population sampler with seed 72821. Recompute all 131,072 integrated volumes and check them against the archive. Identify fields where the two archived rules differed by at least 0.5%. In those fields swap the radial and angular rules and compare against 28 radial nodes per annulus and 192 bearings with phase 0.625. The original 12 and 20 node rules use 72 and 144 bearings with phases 0.5 and 0.25 respectively. All rules cover the complete disk. The cross isolates radial resolution from angular resolution and angular phase together. [Crossed-rule replay](legacy-replay.json)

**Independent sampling.** The [stratified solver](../../../benchmarks/wrapped_angular/enco_draws.py) allocates equal draw counts to core scales 3, 12, 48 and 192 km. It restores the actual probability of each stratum in the CDF. Within each scale it sorts components by transport shape, divides their cumulative probability into equal bins, and takes one independent uniform variate per bin. Each selected component receives a fresh Gaussian vector transformed by its Cholesky factor. Each draw retains its shape and coefficients over the whole globe. An independent PCG64 stream for each stratum uses the seed sequence [361723, count per scale, replicate, stratum index]. Coefficient generation differs from the eigendecomposition in the release.

Use eight independent replicates at each of 4,096 and 16,384 draws per scale. Invert the weighted empirical CDF without interpolation. Compare the 20 × 144 and 28 × 192 grids on every draw. For the latter grid report the weighted share of the upper tail in each stratum, and the median fraction of each upper-tail draw's volume beyond 300 km. The upper tail starts at the weighted 97.5th percentile. These distances are radii on the authalic disk. [Replicates](replicates.csv) · [Combined results](stratified.json)

### Monte Carlo ranges for the three quantiles

The fitted posterior is held fixed. For each stratum $h$ and threshold $x$, form independent indicators of $V\le x$. The selection bins make them non-identically distributed. Their average success probability is the stratum CDF $F_h(x)$ because each bin has equal probability. Write $\hat p_h$ for the fraction observed in $n_h$ draws. At any fixed threshold, the count's moment generating function is bounded by the corresponding binomial generating function with common probability $F_h(x)$, by concavity of $\log(1-p+p e^t)$ in $p$. Applying the Chernoff bound and inverting both tails gives the interval of $p$ satisfying

$$
n_h\left[
\hat p_h\log(\hat p_h/p)+(1-\hat p_h)\log((1-\hat p_h)/(1-p))
\right]\le \log(2\cdot4\cdot3\cdot2/0.05).
$$

The factors account for two tails, four strata, three quantiles and two budgets for one posterior. Evaluate the probability argument at the three *true* quantiles of the discretized posterior. They are fixed before drawing the Monte Carlo samples. By a union bound all stratum intervals there cover with probability at least 95%, assuming independent random variates. Combine endpoints using exact stratum weights. Both combined CDF envelopes are monotone. For a target probability $p$, the first volume where the upper envelope reaches $p$ is the lower quantile limit. The first where the lower envelope exceeds $p$ is the upper limit. An unbounded upper limit is recorded as null. The Gaussian intercept ensures a continuous conditional volume distribution. This reasoning requires pointwise coverage at the fixed true quantiles, without simultaneous coverage of a continuum of thresholds.

The original packets used two independent populations, each with one draw per equal-probability bin over the whole mixture. Treat those populations together as one stratum with repeated bins. The archived stopping rule may inspect 256, 1,024, 4,096, 16,384 or 65,536 draws per population before terminating. For its separate ranges replace the four strata and two budgets above by one stratum and five budgets. A union bound protects the reported budget even though earlier budgets influenced stopping. Independence between budgets is unnecessary. The archived empirical percentiles use linear interpolation. All the Monte Carlo ranges target the underlying continuous volume quantiles.

A separate, approximate precision diagnostic deletes each replicate in turn, computes the jackknife standard error of the log quantile and applies a two-sided Student multiplier with seven degrees of freedom. This approximation can be sensitive to bins in sparse tails. The conservative ranges above are the primary measure of sampling precision. These ranges quantify Monte Carlo variation only. Spatial discretization, posterior screening, field interpretation and model misspecification are separate uncertainties.
