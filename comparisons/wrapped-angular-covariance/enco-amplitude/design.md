# Can a common Gaussian amplitude alone force concentration in the largest volumes?

[Parent concentration design](../enco-concentration/design.md) · [Likelihood arithmetic amendment](../enco-concentration/likelihood.md) · [Independent log-amplitude](../enco-precision/design.md)

## Question and previous exposure

At the same 29 stored and seven complete point-conditioned Gaussian mixtures as in the parent design, fix $\alpha=0.025$. How much of the expected coherent volume must come from the largest $\alpha$ fraction of outcomes if each entry retains only its probability, conditional mean bounds and the magnitude of one independent Gaussian log-amplitude? Ask separately whether that information forces a share above 50%, 90% or 99%. Check consistency with the parent results. Keep its reported decisions unchanged.

The earlier archive comparisons, numerical controls and extreme-volume studies informed this design. The parent input checks exposed a floating-point discrepancy in the Mount St. Helens likelihood before any historical concentration calculation. This refinement was designed before inspecting the parent study's volume comparisons. It is a separate analysis of the same mathematical laws using a different inequality. The labels and mean intervals are model inputs for this calculation. These examples supply no evidence that the modeled volumes are plausible estimates for physical eruptions.

Use the complete historical disk in the prescription at [a8c43576](../enco-concentration/design.md), with the quadratic check in [71de1e51](../enco-concentration/likelihood.md). Retain the original 29 stored Gaussian mixtures at 61df518fd05b28c0ea04cea0beaa04af0586c3d4, including all positive completed-reading slots. For the seven point-only cases also retain all positive entries **before** both screens. Keep zero weights as audited inert entries. No inference on the complete posterior follows from a bounded-reading packet alone.

## Quantile events and a consistency check

Let $0<\alpha<1$, $V\ge0$, $0<M=E[V]<\infty$, $q$ the lower $1-\alpha$ quantile. The largest possible value of $E[V1_A]/M$ for any event of probability $\alpha$ is
$$
R_\alpha=\frac{E[V1_{\{V>q\}}]+q(\alpha-P(V>q))}{M}.
$$
Where necessary, include the needed fraction of the atom at $q$ using independent uniform randomization. This event $A_*$ is optimal since $(V-q)(1_{A_*}-1_A)\ge0$ almost surely after introducing that randomization, and $P(A)=P(A_*)$. The same argument covers an event of smaller size by filling to $\alpha$. For the strictly positive Gaussian amplitudes here there is no atom and the formula agrees with the parent target. For a deterministic positive volume the fraction is $\alpha$ although the strict exceedance probability at $q$ is zero.

If a set $D$ has probability $d\le\alpha$ and mean share $r_D=E[V1_D]/M$, independently include fraction $(\alpha-d)/(1-d)$ of its complement. Thus
$$
R_\alpha\ \ge\ r_D+(1-r_D)\frac{\alpha-d}{1-d}.
$$
The right side increases with $r_D$ and decreases with $d$. A set with mass at most 0.001 and share at least one half forces $R_{.025}\ge0.512012\ldots$. This argument allows $D$ to depend on arbitrary latent variables. It does not identify the particular volume quantile. Apply it using the rare-transport witness and guarded bounds at each parent calculation, including an empty $D$. In case of overlap with the numerical comparison margin report the limit without a strict ordering. A negative witness result does not exclude a better choice of $D$.

## Independent amplitude

Index Gaussian entries by $i$, with positive probabilities $w_i$ summing to one. Given entry $i$, write
$$
V_i=Y_i\exp(s_i Z_i-s_i^2/2),\qquad Z_i\sim N(0,1),\qquad Y_i\ge0\ \text{independent of }Z_i.
$$
Here $s_i\ge0$ is known, $m_i=E[Y_i]=E[V_i]$ lies in $[l_i,u_i]$, and each $m_i$ is finite. No joint law of different entries is needed. In the historical model the first loading is four everywhere. Given all other coefficients, the first Gaussian coefficient retains conditional variance $1/(C_i^{-1})_{00}$, independent of the values conditioned upon. Thus $s_i=4/\|L_i^{-1}e_0\|$ when $L_iL_i^\top=C_i$ is the conditional covariance in whitened prior coordinates **within that entry**. Full rank and a positive finite integrated exponential imply positive $s_i$, positive $Y_i$ and an atomless volume distribution of full positive support. This argument applies to the stored Gaussians and the complete point-conditioned entries. A bounded event integrated out to a non-Gaussian coefficient law needs a separate argument.

Choose $0\le a_i\le1$ with $\sum_i w_i a_i=\alpha$. Within each entry retain the event $Z_i>\Phi^{-1}(1-a_i)$. Its expected volume contribution conditional on that entry is $m_i g_i(a_i)$ where
$$
g_i(a)=\Phi(\Phi^{-1}(a)+s_i),\quad g_i(0)=0,\quad g_i(1)=1.
$$
The identity follows by completing the square in the Gaussian density. At $s_i=0$, take $g_i(a)=a$ with independent randomization. For $0<a<1$, $g'_i(a)=\exp(-s_i\Phi^{-1}(a)-s_i^2/2)$, so $g_i$ is increasing and concave. It increases with $s_i$. Larger independent scales can be written using the stated one and an independent mean-one lognormal factor within $Y_i$.

## Sharpness with fixed probabilities

At fixed means and probabilities, $R_\alpha$ is at least
$$
\max_{\sum_i w_i a_i=\alpha}\ \frac{\sum_i w_i m_i g_i(a_i)}{\sum_i w_i m_i}.
$$
Equality is possible in the relaxed family. Set $Y_i=m_i$ deterministically. Within each entry the largest contribution at any prescribed fraction is given by the corresponding normal upper tail, with randomization at an atom if needed. Any globally optimal event induces such fractions. Hence this maximum is the exact infimum of $R_\alpha$ over the relaxed family with these means.

The deterministic choice need not be achievable in the historical spatial model. In fact a nonconstant positive $Y_i$ with $s_i>0$ and an interior $a_i$ prevents that entry's event from agreeing almost surely with a positive global volume cutoff. At fixed $Y_i$ the latter cuts the normal coordinate at a threshold depending strictly on $Y_i$. With positive finite $m_i,s_i$ the deterministic optimum assigns an interior fraction at every active entry by full support. If any such $Y_i$ is nonconstant, the actual tail share strictly exceeds the relaxed value for the actual means. This strictness has no quantitative lower gap without additional information. The numerical decisions below use weak bounds.

Now vary the means in their intervals. For $0<r<1$ form
$$
F_r(a,m)=\sum_i w_i m_i(g_i(a_i)-r),\qquad
H_r=\max_{\sum_i w_i a_i=\alpha}\sum_i w_i
\min_{m_i\in[l_i,u_i]} m_i(g_i(a_i)-r).
$$
For finite endpoints, $F_r$ is continuous, concave in $a$ and affine in $m$ on convex compact domains. The [minimax theorem of Sion](https://doi.org/10.2140/pjm.1958.8.171) gives $H_r=\min_m\max_a F_r(a,m)$. For positive finite endpoints $H_r$ is strictly decreasing in $r$ and its unique zero is the sharp worst share in the relaxed family. Indeed for every $m$ the sign compares its own sharp ratio to $r$, and $\sum_i w_i l_i>0$ bounds the denominator away from zero. In particular a **positive** value certifies a lower share bound for all admissible laws. A negative value supplies a counterexample among those laws. It cannot establish a low share for the actual spatial field.

For finite positive $l_i,u_i,s_i$, maximize at a common price $\lambda>0$ per unit probability. The maximizing entry fraction obeys
$$
\Phi^{-1}(a_i)=\operatorname{median}\left(
\frac{\log l_i-\log\lambda}{s_i}-\frac{s_i}{2},\
\Phi^{-1}(r)-s_i,\
\frac{\log u_i-\log\lambda}{s_i}-\frac{s_i}{2}\right).
$$
On the portion $g_i<r$ the inner minimum uses $u_i$. Above the kink it uses $l_i$. Setting the derivative of each smooth part to $\lambda$ and clipping gives the stated formula. The weighted sum of these fractions is continuous, nonincreasing from one to zero as the price increases. A clearing price exists but need not be unique. The resulting allocation maximizes the constrained objective since the subtracted total price is fixed.

### Edge cases and representation

* Structural zero weights contribute nothing. Splitting a positive entry into identical copies leaves the value invariant. Giving each copy the common fraction suffices. Conversely average any copy fractions with their conditional weights and use concavity of the pointwise minimum of the concave objectives. This also permits the adversary to vary the interval means independently for the copies. Changing conditional means, variances or bounds under a different representation need not preserve the relaxation.
* For $s_i=0$ with finite endpoints the priced optimum is $0,r,1$ for $\lambda>u_i$, $l_i<\lambda<u_i$, $\lambda<l_i$, respectively. At a tied price any fraction on the tied segment works, including all of $[0,1]$ at $l_i=u_i=\lambda$. Use feasible interpolation to clear the budget.
* For $l_i=0$ use the zero endpoint on the nonnegative branch. A zero mean admits a zero volume. If strict positivity is imposed, $0$ can be used as a limiting endpoint. Always require $M>0$. If $M$ can approach zero, $H_r=0$ need not imply equality of the sharp ratio to $r$. For $u_i=\infty$ only finite means are admissible. The inner infimum is $-\infty$ on $g_i<r$, so a finite lower witness requires $g_i\ge r$ at every such entry. On the remaining branch use $l_i$. More generally, the admissible means with $M>0$ form a convex set, and compactness of the fraction simplex suffices for Sion with an infimum over means. Thus existence of a common witness at $r$ still characterizes a weak universal bound. If the only available mean set has $M=0$, the share is undefined. No numerical calculation below uses an infinite endpoint, zero scale or vanishing lower mean.

## Numerical certificate and counterexample

Use the parent archives as inputs only, with log weights, log mean floors and ceilings, and independent $s_i$. Require positive finite scales greater than $10^{-8}$ and ordered finite log means at all positive entries. Use each original entry, including any duplicate completed observations, in native order. The deterministic transport classes are used only for the separate consistency check. Freeze the threshold list $r=0.50,0.90,0.99$ and the margin $\delta=10^{-8}$.

### Lower witness

For each threshold propose fractions with the displayed price formula at $r+3\delta$. For nominal use the original means and scales. For adverse arithmetic lower and raise the corresponding log mean endpoints by $10^{-7}$ in the adverse directions and reduce $s_i$ by $\delta$. Normalize the nominal weights once over the whole law. Take $\kappa=1$ nominally and $\kappa=\exp(2\times10^{-7})$ adversely, and allow any normalized vector in
$$
\mathcal W=\{w'\colon w_i/\kappa\le w'_i\le\kappa w_i,\quad \sum_i w'_i=1\}.
$$
Each mass is at most one by normalization. Zero weights stay zero. This includes any joint changes within the componentwise log-weight allowance. It does not require their extremes to be simultaneously attainable.

Seek a nominal budget $(\alpha-4\delta)/\kappa$ to leave room for uncertainty. Use 56 bisections in log price between $\min_i(\log l_i-s_i^2/2-10s_i)$ and $\max_i(\log u_i-s_i^2/2+10s_i)$, keeping equality on the higher-price side. Use that side's final cutoffs $y_i=\Phi^{-1}(a_i)$ as fixed proposals. Regardless of search accuracy, verify the budget upper using $\bar a_i=\min(1,\Phi(y_i)+\delta)$ and evaluate the gain using $\underline g_i=\max(0,\Phi(y_i+s_i)-\delta)$ in **both** settings. With $c_i=\min_{m_i}m_i(\underline g_i-r-\delta)$ require
$$
\max_{w'\in\mathcal W}\sum_i w'_i\bar a_i < \alpha-\delta,\qquad
\min_{w'\in\mathcal W}\sum_i w'_i c_i>0 .
$$
An underspent budget can always be filled. A fixed proposal proves a bound for each admissible weight vector if both tests hold. Failure of a common proposal does not give the sharp minimum for uncertain weights.

For any vector $d$, let $d_+=\max(d,0)$. The normalized support formula is
$$
\min_{w'\in\mathcal W}w'\cdot d
=\max_\eta\{\eta+\kappa^{-1}E_w[(d-\eta)_+]-\kappa E_w[(\eta-d)_+]\}.
$$
Subtract a common pivot $\eta$ before using the separate weight limits. Equality holds by starting with each lower weight and placing the residual mass on the smallest $d_i$ first, splitting ties as necessary. Thus for $\kappa>1$ use a weighted quantile at $1/(1+\kappa)$, and for an upper use the negative vector. Every trial pivot is valid for its stated direction. Check the median rule against direct bounded allocation on finite controls. Also retain the pivot-zero calculation. The witness proof uses the same $w'$ in every term within each inequality and permits different worst choices between inequalities.

### Upper control on what this information can force

A failed lower proposal is inconclusive. Construct an explicit second law with constant $Y_i=m_i$ in the **nominal** intervals and the original normalized probabilities. Propose its price at $r-\delta$ and the exact nominal probability budget $\alpha$ with the same bisection rule. Set
$$
\log m_i=\operatorname{clip}_{[\log l_i,\log u_i]}
 \big(\log\lambda+s_i\Phi^{-1}(r-\delta)-s_i^2/2\big).
$$
For $x_i=(\log m_i-\log\lambda)/s_i-s_i/2$ the exact positive-part expectation is $m_i\Phi(x_i+s_i)-\lambda\Phi(x_i)$. The candidate minimizes the positive-part expectation minus $(r-\delta)m_i$ at the given price since its derivative in $m_i$ is $\Phi(x_i+s_i)-(r-\delta)$. Optimality is unnecessary. Any such deterministic-residual mixture and price give
$$
MR_\alpha-(r-\delta)M
\ \le\ \lambda\left(\alpha-\sum_i w_i\Phi(x_i)\right)
+\sum_i w_i m_i\{\Phi(x_i+s_i)-(r-\delta)\}
$$
by $V1_A\le(V-\lambda)_++\lambda 1_A$. Reduce $\Phi(x_i)$ by $\delta$, enlarge $\Phi(x_i+s_i)$ by $\delta$, clipping to $[0,1]$. A strictly negative result proves the input summaries alone cannot force this threshold. It is a counterexample in the relaxed family, without a claim that its spatial field belongs to the fitted hierarchy.

### Arithmetic, decisions and reporting

* Keep small inputs and large moments in log or separately scaled signed sums. In a positive sum a lower evaluation may omit contributions over 700 log units below the maximum, an upper must charge at least their count times $\exp(-700)$ relative to the maximum. For bounded probability sums the same absolute unit charge per omitted term suffices. In each signed decision require the favored sum to exceed the opposing sum by more than $\delta$ times their combined magnitude, counting any pivot terms. Keep both positive and negative logs and all weak results. A pivot chosen in approximate arithmetic must still be verified in the correct direction. For an independent small-control comparison use compensated or extended-precision arithmetic.
* A forced share requires a protected lower witness under **both** numerical settings. A protected counterexample means the summary information is insufficient. Otherwise report unresolved. Stop on incompatible results. Preserve the two original settings and every original decision separately. For the actual spatial model, take the union of valid positive conclusions and retain any original upper limits. Require consistency with the rare-set consequence above. Do not turn a relaxed counterexample into a negative conclusion on that model.
* Before archive use verify a single lognormal, a deterministic equal-value tie, mixed atoms, zero and infinite mean endpoints, the case where prices are nonunique, and duplicate splits. Compare optimal values to a direct two-entry exhaustive or bounded scalar optimization, exact normalized mass corners and direct quadrature of manufactured mixtures. Include a law whose arithmetic lower certificate is weak and an example where the same input means and amplitudes allow very different shares. Require agreement of independent probabilities within $10^{-8}$ and log contributions within $10^{-7}$ away from cancellation. Preserve sensitivity cases or discrepancies and stop on any error that changes a decision. The checks are floating-point safeguards without formal directed rounding.
* Reuse the original signed parent replay via its numerical input interface. Require agreement of the survey, native labels and group metadata with its public receipts. Keep a digest of the native numeric arrays and the implementation and platform identity. Flag a differing numerical digest as a distinct replay. Within such a replay compare the group weights, means, component sizes and decision guards to the parent release before reporting agreement. Changes to inputs or model require a new study. Retain compact public aggregate and arithmetic checks with scripts for full regeneration.
* Report one record per threshold and law, including the fixed-probability nominal experiment, normalized-mass sensitivity, and attempted counterexample. Keep solver prices, actual allocated probabilities, signal and slack diagnostics. Compare with the parent study as an additional source of evidence about the same observable. No claim about predictive validation, geological calibration or the occurrence frequency of extreme eruptions follows.
