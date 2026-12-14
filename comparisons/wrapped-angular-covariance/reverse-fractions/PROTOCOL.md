# Does a measured total tell us more than an upper limit on one layer?

**Pre-fit comparison.** A measured composite bed can give a physical inequality on a constituent. The observed total depends on that constituent. Its value can therefore carry information that a hard detection threshold would discard. Test this distinction on archived, positive **reported** layers. The measurements, prior Pollena masking work and Hōei source audit are known. Model scores for this design remain unseen. This is a development study. No fit here can establish a source assignment or certify a detection limit.

[Paired sources and omissions](SOURCES.md) · [Exact targets and training exclusions](design/targets.csv) · [Exposure links](design/links.csv) · [Source checksums](design/receipt.json) · [Opposite direction at Pollena](../enco-pollena-fractions/design.md) · [Hōei ceiling controls](../../../data/audits/fuji-hoei-revision/opening-study/PROTOCOL.md)

## Target and question

Write $A,D>0$ for the first and second recorded parts in cm and $C=A+D$. The letters represent mathematical parts. At Hōei the **opening** panel uses A and B. In the **whole** panel $D$ is the difference between the preserved thickness and the basal bed, with no attribution to a single phase. At Pollena the first part is the main sequence and the second is late ash. Train separately in each panel. Never use the other surveys as additional training.

Hold out one complete exposure group at a time. Hide every depth, share and uncertainty flag in that group. Provide the model the held location and the **sum alone**. Predict the first and second shares of that sum in separate evaluations. Preserve the dependence of the two arms in training, evaluation and reporting. A forecast of the first share $F=A/C$ determines the second as $1-F$ for any coherent law. Conversely, a good marginal total forecast need not recover the partition. [The previous masking study](../enco-pollena-components/design.md) asked what a single part tells us about a missing total.

Two questions precede all others.

1. Does a paired model of log components, conditioned on their measured sum, improve mean share CRPS over imposing a hard upper endpoint on each component separately?
2. How much of that difference remains after making the two endpoint forecasts complementary? The incoherence component can be calculated without observing either held thickness.

Use the 37 Pollena and 34 Hōei opening pairs for the two primary comparisons. Report separately for each. The 30 paired profile and whole-map readings constitute a secondary check with a **derived remainder**. All three panels have deliberate positive-record selection. No pooled sample size, p-value or transport to unmeasured, absent or undifferentiated beds follows.

## Information and working distributions

Use the [fixed inventory](design/pairs.csv) and [screen](SOURCES.md). For every row in the [target list](design/targets.csv) pass only its declared training members into the fit. Give each training group unit weight, split equally among its members. Shared measurements, alternative identities and nearby training exclusions use the predeclared graph. The location predictor for Miyaji (1984) comes exclusively from graticule registration independent of the depth values. Corrections informed by thickness are available for conservative **exclusions** alone. Do not use training fractions from incomplete sections. All competitors in the primary comparison get the same paired data and the same reveal.

Let $X=\log A$, $H=\log D$, $Y=\log C$, $Z=X-H=\operatorname{logit} F$. Use natural logs. Fit weighted least squares to the two response pairs $(X,H)$ and $(Y,Z)$, with the same two-column design $M=(1,\log r)$, where $r$ is the location’s WGS84 geodesic distance from the panel origin in km. Use the distances rounded to six decimal places in [locations](design/locations.csv). Use no map shape, direction or posterior volume from the rest of the archive. These simple models test the likelihood argument with a shared spatial baseline. The empirical fallout model is unchanged.

For $m$ training groups, weights $W$, residual matrix $E$ and new row $u=(1,\log r_*)$, use a bivariate normal with fitted mean and covariance

$$
(1+u(M^\mathsf{T}WM)^{-1}u^\mathsf{T})\ E^\mathsf{T}WE/(m-2).
$$

This is a working plug-in prediction including leverage. The grouping does not make the residuals iid. Report singular design, nonpositive variance, non-positive-definite covariance or fewer than four training groups as a failed fit. No changes to regularization or smoothing in response to performance. Include an intercept-only control on the registered primary sites, replacing two parameters with one in the formula and fit.

### Endpoint forecasts

Use the component-model marginal for each arm. If $X\sim N(\mu_X,v_X)$ on the first arm and the reveal is $Y=y$, treating the observed sum as a hard upper endpoint gives

$$
G_A(f)=\Pr(X\le y+\log f\mid X\le y)
=\Phi((y+\log f-\mu_X)/\sqrt{v_X})/\Phi((y-\mu_X)/\sqrt{v_X}),\quad 0<f<1.
$$

Repeat for $G_D$. Extend by zero below the support and one above it. The **separate caps** forecast uses both marginal CDFs. The **symmetric cap** uses $(G_A+G_D^*)/2$ as the CDF for $F$ and its reflection as the second-share forecast, with $G_D^*(f)=1-G_D((1-f)^-)$. This is a coherent comparator built from the same hard endpoints without refitting.

### Joint forecasts

* **Paired logs** uses the fitted joint law $g(X,H)$. With $f(z)=1/(1+e^{-z})$, the map from $(Y,Z)$ to $(X,H)$ is $(y+\log f(z),y+\log(1-f(z)))$. Its absolute determinant is one. Hence the conditional density in $z$ is proportional to $g(y+\log f(z),y+\log(1-f(z)))$. For a density in $f$, divide by $f(1-f)$. Using a density in component thickness also requires converting from logs. Compare **independent logs**, setting the off-diagonal covariance to zero while preserving both marginals. After conditioning on a finite sum, the two parts remain dependent even in the latter experiment.
* **Joint share** uses the fitted joint normal in $(Y,Z)$ directly. Condition $Z$ on $Y=y$ by the Gaussian formula and transform through $f$. Compare **separate share** by setting only the covariance to zero. This tests whether the pair’s total helps explain the share after the radial trend.
* **Beta share** assumes independence of $F$ from total and location. Select the maximum exposure-weighted likelihood at the observed training shares over all ordered pairs of shapes in $\{1,2,3,4,5,6,8,12,16,24,32,48,64\}$. The range extends the [opposite-direction grid](../enco-pollena-fractions/design.md) for the small opening shares of the whole eruption. Compare log likelihoods first. Resolve candidates within $10^{-8}$ of the largest log likelihood by exact rational products after multiplying all weights by their least common denominator. Mix exactly tied densities equally before forecasting. Record maximizers and grid boundaries. Reverse both shape parameters for the second arm.
* **Empirical share** uses the training shares as atoms with their exposure weights, preserving repeated fractions. Include the **training mean share** as a point mass at the exposure-weighted mean, retaining exact fractions. Do not reweight by the density of a total already revealed. Include a **uniform share** on $[0,1]$ as a reference. Use the same fitted log-total marginal from $(Y,Z)$ for the beta, empirical, training mean and uniform forecasts if the total is noisy.

**Hand check of the transformation.** With $A=3,D=2$ cm the derivative of $(Y,Z)$ with respect to $(X,H)$ has rows $(3/5,2/5)$ and $(1,-1)$, giving determinant $-1$. Independently condition on $C=5$ in the original units. The joint density for $(A,C)$ at $0<a<5$ is $g(\log a,\log(5-a))/(a(5-a))$. Writing $a=5f(z)$, the differential is $da=5f(1-f)\,dz$. Multiplication leaves $g/5$ as the joint density in $(C,Z)$. Conversion to log total multiplies by five. Even without that conversion the factor $1/5$ cancels on normalizing at the observed sum. The argument applies at every positive sum.

### Exact-score calculation

Use continuous ranked probability score $\operatorname{CRPS}(G,q)=\int_0^1(G(t)-\mathbf1_{q\le t})^2\,dt$ on a reported share. Lower is better. For each record average the two arm scores. With $q=A/C$,

$$
\frac{\operatorname{CRPS}(G_A,q)+\operatorname{CRPS}(G_D,1-q)}{2}
=\operatorname{CRPS}((G_A+G_D^*)/2,q)+\frac14\int_0^1(G_A-G_D^*)^2\,dt.
$$

The last term measures disagreement independently of the held share. It is zero for all complementary models, whose two arm scores coincide. One may also compute $\operatorname{CRPS}$ as $\mathbb E|F-q|-\mathbb E|F-F'|/2$ with independent draws. Use that formula directly for atoms, preserving exact fractions for ties. The uniform reference has score $q^2-q+1/3$.

Compute paired losses **paired logs minus separate caps**, **paired logs minus symmetric cap**, **paired logs minus independent logs** and **joint share minus separate share**. Give all competitors' absolute and relative scores, the endpoint incoherence term, each arm separately, the number of groups improving, tying within $10^{-6}$ and worsening, and the range of the mean differences after dropping each evaluation group once without refitting. Use the same $10^{-6}$ descriptive tolerance for a change in sign. Flag classifications that change across numerical orders as unresolved. Aggregate paired differences within held exposure groups first, then equally over groups. Report site weighting separately. Also report the first arm on its own for the whole panel. Treat an advantage as descriptive only, and highlight reversals across the two direct panels, on leaving out one group or under the following controls.

## Source and measurement challenges

1. Recompute all exact-sum scores under the registered wider location guard, the stricter source subset and the specific alternative readings in [the ledger](design/alternate.csv). Do not include altered reading pairs twice in the same trial. Score the archived transfer challenges separately by panel and role, retaining primary-survey training memberships and exposure blocks. Eroded Pollena measurements refer to the preserved amount. No target is the thickness before erosion.
2. On the primary site lists repeat training and scoring after moving **each directly read quantity** by half a centimetre in opposite directions. The two runs lower and raise the first component respectively. Move the second component oppositely for reported pairs and the **whole** oppositely when that was the second reading. Recompute the sum or residual. The Speedway A depth of 3.5 cm moves by 0.25 cm. All other first and second readings on those lists are whole cm. These are edge perturbations on a plausible reporting scale. They do not give field error bars. Check that every perturbed depth is positive. Tabulate separately the registered targets whose first or second part is at most 1 cm as an indication of possible thin-layer selection.
3. On the registered primary pairs allow additional error only at the new site. Set $W=Y+\epsilon$, $\epsilon\sim N(0,0.20^2)$ in log units. Use the same five-point Gauss–Hermite rule for every held record and every method, integrating over *synthetic extra readings* centred on the known log sum. This illustrative dispersion is uncalibrated. The five-node weighted mean defines a discrete stress test only. It is not an exact integral of losses with discontinuities. List node-specific scores so that the experiment is distinguishable from natural variation.
   * Under **common scale error** multiply the reported first arm, second arm and sum at that site by $e^\epsilon$. Score shares as before. Conditional predictions given $W$ use $Y+\epsilon$ and $Z$ with $Z$ unchanged. In the paired-log and independent-log models this adds $0.20^2$ to **every entry** of the latent two-arm covariance. Under the $(Y,Z)$ models it adds that amount to total variance only. The cap marginals each include the same additional variance. This tests dependence between the sum and the components.
   * Under **independent total error** only the sum supplied to the predictors is perturbed. The scoring observations $A,D$ remain unchanged. Neither $A/e^W$ nor $D/e^W$ is constrained to the unit interval. Use the **absolute** score below for every competitor. Record how often the perturbed sum falls below either component. For coherent models average over the conditional law of $(Y,Z)$ given $W$, then evaluate $\log A=Y+\log f(Z)$ and $\log D=Y+\log(1-f(Z))$. For the endpoint model use the softened likelihood $\Phi((W-X)/0.20)$ against the same fitted first-arm marginal, and similarly for the second. Compare the naive hard cap at $W$ as a diagnostic. A symmetrized cap about the noisy sum has no exact complementary interpretation and is omitted here.

**Absolute score.** For exact reveals on the registered primary pairs and for the independent-error trial, evaluate both $U<t$ and $U\le t$ for each component $U$ on the same fixed grid $t=2^j$ cm, $j=-1,\ldots,9$. Average their Brier scores equally over thresholds, arms, noise nodes with their quadrature weights, held sites within groups and groups. Give each arm separately. Include the fitted component marginal **before seeing any sum** as an information baseline only. Comparing it with a conditioned predictor cannot establish which conditioning likelihood is correct. Do not combine the Brier score with CRPS. Use left and right limits at atoms.

## Numerical controls and stopping rule

An equivalent formula works for all continuous Gaussian-law calculations. For paired logs the prior of $Z=X-H$ is normal and $Y\mid Z$ is the normal for $X\mid Z$ translated by $-\log f(Z)$. For joint share the latter conditional is Gaussian directly. If the reveal has independent variance $s^2$, weight the marginal density in $z$ by the conditional density of $W$ at $Y\mid Z$’s mean and variance plus $s^2$. Then integrate using the conditional Gaussian law of $Y\mid Z,W$ for absolute probabilities. With $s=0$ this reduces to an exact reveal. The common-scale control instead augments the covariance before exact conditioning.

Check for mass beyond the numerical domain even when a reveal is surprising relative to the prior. In the paired-log and joint-share models $v=\operatorname{Var}(Y\mid Z)$ is constant. If $J$ is the retained positive integral of the joint density of $W,Z$ over $z\in[l,h]$, an upper estimate on posterior mass omitted by these limits is
$$
\frac{\Pr(Z<l)+\Pr(Z>h)}{\sqrt{2\pi(v+s^2)}\,J}.
$$
Compare in log units. The bound is conditional on the accuracy of $J$. Extend the domain until this ratio is below $10^{-12}$ or record failure. Use exact marginal tail masses for beta and uniform shares. Evaluate both $\log f(z)$ and $\log(1-f(z))$ by stable log-sigmoid functions. Subtracting a rounded probability from one can spuriously lose a positive component. A maximum CDF error $\epsilon$ on the unit interval implies CRPS error at most $2\epsilon$.

Use deterministic quadrature in $z$, split at held shares and absolute-probability boundaries where needed. Use stable log CDFs and normalization, limits at least $[-40,40]$ and at least 14 marginal standard deviations around any Gaussian $Z$ mean. Repeat with extended limits and at least doubled order or halved spacing. Require absolute changes below $10^{-8}$ in probabilities, CRPS and disagreement, including the endpoint identity. Check normalization and monotonicity. Verify continuous integrated probabilities by a second adaptive method on manufactured examples and on the first, middle and last registered primary station in each panel in lexicographic station order. Check at least the held share, 0.1, 0.5 and 0.9 on exact reveals, and both arms at 1, 8 and 32 cm on the central and most negative independent-noise nodes. Require agreement within $10^{-8}$. Test the uniform and atom identities, reflection, unit changes, hidden-response invariance, alias blocking and exposure weights. Report failures without silently dropping targets or changing assumptions. Record any numerical remedy separately.

Save each held-exposure result with input identities in a resumable local directory. [Source replay](SOURCES.md) requires no model fits. Publish summaries and row-level scores only after checking complete membership and receipt hashes. A failed comparison cannot establish a ranking. Neither a favourable result nor a physical inequality alone justifies using these likelihoods in a production field.
