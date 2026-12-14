# Does the unscreened posterior retain the Kostenki tail comparison?

[Archived comparison](../README.md) · [Conditional averaging proof](../AVERAGES.md) · [Evidence limitations](../SOURCES.md) · [One-location Monte Carlo bound](../../screen/MARGINALS.md)

## Selection and target

This one-site diagnostic follows the archived [Campanian forecast replay](../../borshchevo/README.md), the arithmetic-average study and its [location extension](../spacing/PLAN.md). The K14 one-bed exceedance was 1.1712% at the reported 1.4 cm. Over a class of co-located arithmetic averages the archived upper limit was 2.3010%, reaching 2.4069% at 1.35 cm under a hypothetical rounding convention. The latter leaves just 0.0931 **percentage points** before the 2.5% high-miss cutoff. The three frozen forecasts, the earlier distribution of errors by distance and the [whole-survey numerical studies](../../screen/) helped motivate the choice. The four targets, budget, one-bed propagation and sampling design were drafted before opening the spacing summary. At registration we also know that [the 1 km location bound](../spacing/survival.csv) still places the 1.4 cm report above the 97.5th percentile but leaves the 1.35 cm comparison unresolved. The additional cumulative-table sensitivity and ordering checks were proposed before calculating any unscreened quantities. No result of this unscreened fold calculation or a prospective trial was available when fixing the design.

Compare two calculations within one fitted mathematical model. Use $Q$ for the existing 8,192 weighted entries over the 2,899 retained labels and $P$ for the law before the independent-event screen, selection and finite approximation of the joint posterior. Use the same training sites, label priors, continuation, reading likelihood and nominal test location under both. No new production fit is needed. Keep all historical quantities fixed. This isolates the aggregate numerical effect of the approximation on a conditional probability, without attributing the difference to an individual approximation step.

This is a retrospective selection of a known miss. Its interpretation as a mean of co-located sections depends on the inherited source reading. The definition of the average, lateral extent, rounding, representativeness and physical preservation remain uncertain. Later descriptions raise a concern about reworking. Nothing here imputes the missing section locations, count or thicknesses. Retain any subsequent field evidence separately and do not change the unseen-location assessment or the earlier score population to suit this diagnostic.

## Frozen calculation

* Use [the two earlier source preflights](../../borshchevo/SOURCE.md) and the 55-test, 130-training, 35-buffer geographic split in the production source tree `4fcad0315a1d591d52abdaba7d6ad77aa357c3fe`, with inputs from `61df518fd05b28c0ea04cea0beaa04af0586c3d4`. Verify [the nominal receipt](../receipt.json) SHA-256 `f3fe7eec512e5ccbd9015fc2ab019800d833ec1adff355b587522af0f02ad95b` and its files, fold hashes, row order, reported-minimum policy, row 121 at 39.0358° E 51.3953° N and zero extra test log error. Require 118 point likelihoods including 31 reported minima, six intervals and six upper reports. No forecast or measured thickness at the test site enters conditioning.
* Require the original WGS84 scale, inner radius, 16 upwind variances, effective crosswind-polar continuation, zero local directional support and 120 columns. Derive the continuation from the original ordered training coordinates **before** canonicalizing likelihood rows, retaining that same continuation for the shape prior, means and bases. Evaluate all $4\times4\times4\times4$ covariance groups and $882$ shapes per group in native order, for 225,792 labels with the original prior factors. Keep the transport and reported-minimum model fixed. Include $10^{-9}$ in the training diagonal. Omit the separate $10^{-11}$ proposal perturbation from the bounded-reading target.
* Use the common **regional plus local** log field $C$ before independent section noise. In the [earlier notation](../AVERAGES.md) put $\nu^2=(1-f)\sigma^2$, $h=Bb+f\sigma^2r$, $k_*=b^\mathsf{T}b+f\sigma^2$. These terms include spatial preservation at the test site and its dependence on the training vector. For each full label and completed readings $y$ the conditional mean and variance are $m=\mu_*+h^\mathsf{T}K^{-1}(y-\mu)$ and $s^2=k_*-h^\mathsf{T}K^{-1}h$. There is no new training regularizer at the test site.
* Condition on the 118 points first. In each group let the remaining reports be $a+Hz$ with lower triangular Cholesky factor $H$ in the event order below. The conditional common field can be written $m_0+d^\mathsf{T}z+sN$, with $d=H^{-1}\operatorname{Cov}(Y_\mathrm{event},C\mid Y_\mathrm{point})$, $s^2=\operatorname{Var}(C\mid Y_\mathrm{point})-\|d\|^2$, and standard Gaussian $N$ independent of $z$. Restrict $z$ to the full joint reading event. The label weight includes the point density, prior and joint event probability.

## Four comparisons, one fixed calculation

For each completion include these four functions, integrated under $P$ and compared to the existing $Q$ brackets.

| Quantity | Threshold in cm | Role |
|---|---:|---|
| $J_+$ | 1.35 | Most sensitive upper limit in the rounding range |
| $J_+$ | 1.4 | Upper limit at the reported thickness |
| $J_-$ | 1.4 | Lower limit at the reported thickness |
| $P_1$ | 1.4 | Original one-bed exceedance |

Use [the same definitions and proof](../AVERAGES.md), with expectation over the continuous completion law and native labels. $P_1$ uses $\Phi((m-\log t)/\sqrt{s^2+\nu^2})$. The $J$ functions additionally average $\Phi((m+h_\pm(U;\nu)-\log t)/s)$ over an auxiliary standard Gaussian $U$. The upper and lower sharpness argument extends to this mixture by conditioning on each completed vector and label and then using bounded convergence with the same count sequence throughout.

### Sampling

When applying a scalar Gaussian probe helper, the vectors $[B,\sqrt{f}\sigma r]$ and $[b^\mathsf{T},\sqrt{f}\sigma]$ represent exactly the cross-covariance and probe variance above. The **training** signal must still use the full local covariance $f\sigma^2R$. Replacing $R$ by $rr^\mathsf{T}$ would change the conditioning law.

Use the [sequentially tilted Gaussian proposals](../../screen/TILT.md) with their original `1e-7` log-envelope slack. Order the event coordinates within each covariance group by increasing prior- and point-weighted marginal event mass, then original row ID. For each shape choose its own best envelope and matching proposal using the previous order and ties. Let $w_i$ include the point density and prior, $u_i$ the conditional proposal envelope, and $\rho$ the joint-event importance weight divided by $u_i$. Thus $0\le\rho\le1$. No independent-event likelihood replaces the target.

Fix $M=2^{20}$ equal-mass bins on the cumulative axis of $w_i u_i$ in native order. For replicate $k=0,1$, draw one label in each bin by inverse transform at $(i+V_i)/M$, $i=0,\ldots,M-1$. Use independent NumPy PCG64 streams initialized by SeedSequence entropy `[14072243,k,j]` with $j=0$ for these uniforms, $1$ for event completions and $2$ for the auxiliary Gaussian. Use event uniforms in increasing bin order, one row of 12 uniforms per bin. Use a similar independent row of 32 auxiliary uniforms per bin. Batch computations may group consecutive bins with the same covariance, retaining the same order and draws. The same label and completion serve all four tests. Require every uniform strictly inside its unit interval and each transformed label or auxiliary coordinate strictly inside its assigned cell, checking both boundaries after floating-point addition. No variable stopping rule or increase of effort based on the answers.

For each completion reduce variance by drawing the independent auxiliary Gaussian once within each of 32 equiprobable cells. Use $U_j=\Phi^{-1}((j+V_j)/32)$ in cell $j=0,\ldots,31$, sharing the same 32 values across the three $J$ quantities. Average the corresponding integrands to obtain $F$ for each. This conditional average is unbiased and remains in $[0,1]$. Each integrand is monotone, so the sum of its within-cell ranges is at most one. Independence between cells then bounds the additional conditional variance by $1/(4\times32^2)$ from the sum of squared ranges. $P_1$ needs no auxiliary variable. Use ideal independent uniforms for the probability argument.

### Simultaneous uncertainty on the four $P$ quantities

The desired value is $\theta=E[\rho F]/E[\rho]$ where expectations average over the bins equally. Retain $A=\sum_{ik}\rho_{ik}F_{ik}$, $B=\sum_{ik}\rho_{ik}$ and the quadratic

$$
D(t)=\sum_i\{\rho_{i0}(F_{i0}-t)-\rho_{i1}(F_{i1}-t)\}^2.
$$

Use the [direct paired bound](../../screen/MARGINALS.md) with ten fixed $\lambda$ values $0.01,0.02,0.04,0.06,0.08,0.12,0.16,0.20,0.26,0.32$. For $0\le t\le1$ each $\rho(F-t)$ lies in $[-t,1-t]$. Within each bin the two independent draws have the same conditional law, including the auxiliary strata. The centered sum has absolute value at most two and second moment equal to the expected squared difference. Hence with

$$
d_\lambda=-\log[1-e^{2\lambda}(e^{2\lambda}-1-2\lambda)/4],\qquad
L=\log(2\times4\times10/0.05),
$$

all four true values simultaneously satisfy $|\lambda(A-tB)|\le L+d_\lambda D(t)$ for every listed slope with probability at least 95%. This is one simultaneous family for the current experiment only. It conditions on the fitting and sampling laws and fixed choices, with ideal randomness and exact arithmetic. It is independent of claims about observation, preservation or model uncertainty.

Check $2d_\lambda<\lambda$ and use the monotonicity of the signed expressions from $|D'(t)|\le2B$. Invert both sides by 64 bisections outward, intersect with $[0,1]$ and take the intersection across slopes. Compare to a second scalar inversion within $10^{-10}$. Require nonempty interval intersections containing the estimates. Return vacuous limits and mark comparisons unresolved on a failed guard, empty intersection or zero denominator.

### Sensitivity to rounding the cumulative proposal weights

Even with exact conditional laws and ideal uniforms, a finite cumulative table can change the label probabilities. Assume as a sensitivity check that the resulting label law differs from the intended proposal by total variation at most $\epsilon=5\times10^{-10}$. The comparison with an extended-precision probability vector below checks this scale but does not certify exact real weights.

For $t=\theta$ under the intended proposal, the function $E[\rho(F-t)\mid i]$ of label $i$ takes values in an interval of length one. A change of label probabilities can therefore shift $E[A-tB]$ by at most $2M\epsilon$. The centered paired proof still applies with the actual cumulative table. Adding $2M\lambda\epsilon$ to the right side of each test suffices. At the observed $B>0$, each signed excess changes by at least $B(\lambda-2d_\lambda)$ times a displacement in its monotone direction. Expanding each endpoint of the original intersection by

$
\frac{\epsilon}{\bar\rho}\max_\lambda\frac{\lambda}{\lambda-2d_\lambda},
\qquad \bar\rho=B/(2M),
$

therefore encloses the expanded test intersection. Require this expansion to fit inside the $10^{-8}$ numerical allowance. Otherwise mark comparisons unresolved. This sensitivity concerns label widths only. It assumes unchanged event proposals, conditional weights and integrands.

### Choice of sample size, before evaluating $P$

For $\hat t=A/B$, $\bar\rho=B/(2M)$ and $v=D(\hat t)/B$, the triangle inequality and $\sum_i(\rho_{i0}-\rho_{i1})^2\le B$ give $D(\hat t\pm g)\le B(\sqrt v+g)^2$. For a planning scenario, solve

$$
\lambda g=L/(2M\bar\rho)+d_\lambda(\sqrt v+g)^2
$$

for the smaller positive root, using the smallest across the ten slopes. This gives the following approximate half-widths in **percentage points** conditional on those inputs. Larger $v$ or lower mean weights can give less precision. The value 0.024 approximates a Bernoulli variance near the cutoff, while 0.002 illustrates a possible reduction from conditional integration and stratification. Neither is an assumed upper bound.

| Pairs | $\bar\rho=.95,\ v=.024$ | $\bar\rho=.5,\ v=.024$ | $\bar\rho=.95,\ v=.002$ |
|---:|---:|---:|---:|
| 262,144 | 0.0911 | 0.1247 | 0.0286 |
| 524,288 | 0.0626 | 0.0892 | 0.0193 |
| 1,048,576 | 0.0440 | 0.0607 | 0.0133 |

The first two budgets approach or exceed the 0.0931 percentage-point margin in the harder scenarios. Use the last budget. A change in the true upper tail could still leave the result unresolved. Report observed $\bar\rho$, $v$, interval widths and component coverage.

## Controls and decision criteria

1. Before the historical calculation run manufactured checks on point-only and mixed conditional covariance, repeated locations, nonzero measurement errors, tilted likelihoods, the auxiliary integration and the ratio uncertainty. Include at least one analytic Gaussian event and a separate finite-interval integration. Check the endpoints, ties, zero denominator and order of the grid controls.
2. On the historical calculation verify the entire training covariance and prior, ordered group sizes and shape assignments. Compare point densities and marginal event probabilities against the production independent-event calculation in log scale to $10^{-8}$ absolute plus $10^{-10}$ relative. Require positive conditional variances and the original intercept variance floor $(1/16+130/\nu^2)^{-1}$ within $10^{-10}$. For each group compare a direct joint solve to the innovation formula for both the slope response to arbitrary events and conditional variance. Check the completion mean for a fixed vector in event coordinates and the event covariance separately. Use $10^{-8}$ absolute for conditional moments.
3. Record component proposal underflows, accumulated-mass differences and chosen anchor counts. Require normalized proposal probabilities, nonnegative increments, positive selected weights and agreement of binary64 cumulative increments with extended-precision probabilities within $10^{-9}$ summed absolute. Compare sampled log ratios with the existing sampler within $10^{-9}$. Require finite nonpositive log ratios without clipping, valid completions to $10^{-8}$ log cm, finite probabilities in $[0,1]$, ordered auxiliary integrands within $10^{-9}$ and agreement with the earlier conditional tail-mean formulas to $10^{-9}$. Retain underflow counts. Check the entire proposal CDF for nondecreasing values ending at one and the conditional and weighted upper Jensen probabilities for nonincrease with threshold to $10^{-9}$. Treat a nonmonotone CDF as a failed guard and report an unresolved comparison.
4. Save the denominators, numerators and quadratic coefficients for each contiguous block of 4,096 paired bins. Preserve counts, digests of the ordered sampled labels, log ratios and four conditional estimators, input and implementation identities, numerical residuals, warnings and any failures. The small release supports independent inversion and comparisons. Rebuilding individual estimates requires the fixed source, data and simulation. Do not condition a 95% interpretation on passing a random guard.
5. Retain the unadjusted simultaneous $P$ intervals alongside the decision intervals. Compare $P-Q$ using opposite interval endpoints. Enlarge $P$ limits by $10^{-8}$ and the original unwidened $Q$ brackets by $10^{-9}$, truncated to $[0,1]$. Treat a strict sign as resolved only when its entire difference interval is on that side of zero. Keep all unresolved results. These margins are floating-point sensitivities, without directed-rounding certification.
6. For $P$ require the widened upper $J_+$ limit below 0.025 to keep the high miss for every co-located averaging law. A result at 1.35 suffices over the entire hypothetical rounding range by monotonicity. For the primary threshold require the widened $J_-$ lower limit above 0.975 for a universal low miss, or both limits strictly interior for universal coverage. Retain all equality cases as unresolved. State the single-bed classification separately by the same strict rule.
7. A strictly positive lower limit on $J_+-0.025$ combined with an upper limit on $P_1$ below 0.025 establishes that some averaging rules can cross that boundary. The sharpness construction and a shared coin between equal-count couplings give interior probabilities without ties. For 1.35 use the deterministic bound $P_1(1.35)\le g(P_1(1.4))$ with $g(p)=\Phi(\Phi^{-1}(p)+\sqrt2\log(1.4/1.35)/0.3)$. The one-bed log standard deviation is always at least $0.3/\sqrt2$, so this holds for each completion before applying Jensen to the increasing concave $g$. Its derivative at interior $p$ is $\exp(-c\Phi^{-1}(p)-c^2/2)$ for the positive shift $c$, decreasing in $p$. Use continuous endpoints and widen the derived bound by another $10^{-8}$. There is no additional Monte Carlo estimate. Both sides use the same $P$ on labels and completed training readings and the same common-field distribution and section marginal conditional on them. The same section count can realize the one-bed law by identical residuals. Neither the stored approximation nor a calculation with new test error or a different position may supply the witness.
8. Keep this separate from the arbitrary-location envelope. A discrepancy under co-location does not establish the effect of actual section spacing. No confidence bound in this calculation can resolve transport model choice, the physical history of the deposit or the nature of the reported statistic.
