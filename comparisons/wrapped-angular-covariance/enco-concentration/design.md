# Can apparently ordinary volume percentiles conceal a dominant extreme tail?

[Historic packets](../enco-tail/README.md) · [Vertex enclosures](../enco-interpolation/design.md) · [Translation inequality](../enco-projection/design.md) · [Label definitions](../calibration/screen/OCCUPANCY.md)

## Questions and exposure

The 29 historical surveys were previously examined on two finite Earth quadratures. Enco, Pollena, Pirehueico and Sakurajima Bunmei provided examples of a large expected volume under the *stored* mixture despite a much smaller empirical 97.5th percentile. Huilo later showed why a stored posterior and the complete joint posterior can differ substantially in expectation. At Enco a separate [registered analysis](../enco-projection/README.md) bounded the original complete model's 97.5th percentile below 10,000 km³ while assigning appreciable probability to planetary volumes. The previously reported fits, numerical comparisons, source reviews and tail findings are known. This is a deliberate generalization of a diagnostic to the same archive. These surveys cannot provide independent predictive validation.

Let $V$ be the continuous coherent regional volume in bulk km³, $q$ its 97.5th percentile, and $\mu=E[V]$. Test separately for each law:

1. **Primary.** Do fields in the top 2.5% by volume contribute more than half of $\mu$? Report the lower and upper bounds for $R=E[V\,1_{\{V>q\}}]/\mu$. Also compare them to 90% and 99%.
2. **Scale.** Does the mean exceed $q$ by a factor greater than ten? Report enclosures for $q,\mu,\mu/q$ including a comparison to one. Compare $q$ with 100, 10,000 and one million km³. These are numerical benchmarks, not plausible-volume restrictions.
3. **Rare transport.** Can a specific set of transport labels with at most 0.1% posterior weight contribute more than half the mean? Use the deterministic grouping, budget and selection below. Compare a probability change with a change in expectation, without assuming a small probability change implies a small movement of any particular percentile.

A positive decision for a strict comparison requires the smaller of the nominal and adverse lower bounds to exceed its cutoff. A negative decision requires the larger upper bound at or below the cutoff. Otherwise record unresolved. Require an additional $10^{-8}$ separation on either side in shares or dimensionless ratios and the same margin on log volume for absolute thresholds. For the secondary 0.1% budget the adverse mass ceiling itself must be below 0.001 by at least $10^{-8}$. Keep negative and open cases and comparisons under each setting. Compare the complete and stored envelopes for a given survey only when the laws are both covered here. Claim a numerical ordering only on separation at the same margin. A reported decision about one law does not automatically transfer to another.

## Fixed laws

Use the 29 surveys at revision 61df518fd05b28c0ea04cea0beaa04af0586c3d4. Freeze the [two-grid inventory](../enco-tail/posterior-tails.csv), SHA-256 611b84f95a37fb33f74b961af75199da218dbc428665a3d16a1abb3b66f87322, the [point-only inventory](../enco-tail/point-wedges.csv), SHA-256 f613cb9ce81e87fedbb8a42ec952555567ca31b611f682302b1daf4a7f847be1, and [occupancy checks](../calibration/screen/occupancy/checks.csv), SHA-256 b1b934970bf54b0e15c07ce89fb7d46546b10310c652de1d9edfb6eb59572a66. Require agreement in the survey identity and the input, native posterior and Earth-integral hashes. Verify effective continuation, axis, vent, row IDs, minimum convention, bounded-reading counts, component groups and weights. Use the native continuation, including its original inner radius and angular support. The two historical quadrature estimates and the draw percentiles are descriptive comparisons only.

* **Stored.** Evaluate all 29 conditional Gaussian mixtures exactly as stored. Read every original nonnegative weight, design, shape, conditional coefficient mean and covariance. Preserve the two populations together with their actual mixture proportions. Use no new completion of bounded observations and no second adjustment by their likelihood. A repeated label can represent different completed readings. Do not deduplicate it. Audit any zero-weight slots. A shape or coefficient quantile is a different target from the quantile of an integrated coherent volume.
* **Complete.** Use all 225,792 native labels at each of the seven surveys without intervals or upper limits in the point-only inventory. Include every fitted point, treating each reported minimum at its value as in the original fit. Recompute the log prior and exact Gaussian point likelihood in canonical row order with the historical spatial and independent variances and $10^{-9}$ training diagonal. Normalize only once over the whole mixture. Keep tiny positive prior and likelihood masses in log arithmetic, including labels discarded by both production screens. Retain structural zero priors with zero contribution and a count. For these seven, reapply the original retention policy for a check only. The archived Gaussian laws and weights must agree with their complete-law restrictions under the actual selected labels to the tolerances below. Compare each positive group to a separate observation-space calculation. Never use retained weights in the complete calculation.
* No claim about the complete law is based solely on a bounded-reading packet. The other 22 surveys have no complete-law calculation in this experiment. The fitted regional field includes its native continuation across the disk. Exclude packets with any separate source model and stop if one appears. No local observation noise or independent measurement error enters the volume functional.

## Two-sided spatial bounds

Use a 2,048-cell positive-area partition over the entire WGS84 equal-area disk, including the archive's unsampled-core transition when positive. Use the [signed bilinear vertex boxes](../enco-interpolation/design.md), 64 radial error strips and four transport subdivisions per coordinate as in the preceding Enco study. Retain the entire disk if a duplicated edge or zero inner radius reduces the actual number of cells, record its dimensions and use every resulting vertex. Work in the area-preserving chart with the axis adjustment applied exactly once. The taper uses $\sqrt{\max(0,1-r^2/D^2)}$ with the model diameter $D=2\cdot6371.007180918$ km. The physical disk radius comes from the WGS84 surface area. Keep that small distinction at the outer rim.

Within a label write the regional log field as $m(x)+r(x)^\top\beta$, with posterior coefficient law $\beta=b+LZ$, $LL^\top=C$, $Z$ standard normal. The first basis entry is four everywhere. Require $0\prec C\preceq I$, allowing the signed eigenvalue tolerance below. The independent common Gaussian log-amplitude has SD $s=4/\|L^{-1}e_0\|>0$. This ensures a strictly increasing continuous volume CDF on positive volumes and a unique quantile with probability exactly 0.025 above it. Any zero-variance control is treated as a deterministic value with strict exceedance at a tie equal to zero. Do not silently perturb a singular historical covariance.

At each vertex $j$, signed allowances put the basis in a bilinear combination of the boxes $c_j+[-d_j,d_j]$. The intercept entry is exactly four with zero allowance. For any such box and every vector $x$ in it, define
$$
v^-(c,d)=\max\{s^2,c^\top Cc-2d^\top|Cc|\},\qquad
v^+(c,d)=c^\top Cc+2d^\top|Cc|+\|d\|^2 .
$$
These enclose $x^\top Cx$ by positivity, contraction and the independent intercept. Let $B=\max_j\sqrt{v^+(c_j,d_j)}$. Convexity of the loading norm makes $B$ a global upper bound.

### Deterministic transport

For the upper masses $W_j$, integrate the upper exponential transport times the bilinear weights on all fine cells, including $10^{-5}$ for centimetres times km² to km³. Use the earlier [transport maxima](../enco-envelope/design.md) for planar normalization plus the constant original transport shift $4u$, or their algebraically identical form without subtracting the shift. This change of coordinates concerns the deterministic transport only. Coefficients and posterior label probabilities always remain those of the original model. Preserve the continuation geometry and both the common cubic adjustment and each additional dilution term.

For the lower use a **log** transport minimum on each fine cell. In a wedge at radius $a\le r\le b'$ write $p$ for scale, $Q(r)=\sqrt{p^2+r^2}$, $h(r)$ for the taper, $e$ for eccentricity and $\alpha$ for the mean-shape inverse decay scale including the factor $1/(1-e)$. Let $c$ be the minimum cosine relative to the bearing. A lower on the tapered directional cosine is $k=c h(b')$ if $c\ge0$ and $k=c h(a)$ otherwise. A lower on the along-bearing projection divided by $Q$ is $d=k a/Q(a)$ for $k\ge0$ and $k b'/Q(b')$ otherwise. The radial log prefactor decreases with $Q$ so use $Q(b')$. The advection term is at least
$$
-\alpha\max_{r\in\{a,b'\}}[Q(r)-p-e k r]
$$
by convexity of $Q(r)-p-e k r$. In every negative dilution term use upper limits $1-d$ on deflection, $p/Q(a)$ on the core factor and $e(1-p/Q(b'))/(1-e)$ on the stretching rate. The common cubic uses the fixed opposing angular variance. The finite and long dilution branches apply their respective extra negative terms. Compute the mean log transport floor in each parent cell by weighting the subcell minima by physical areas. Never use the upward exponential clamp for a lower integral.

### Label moments and a Gaussian probability floor

For parent cell $k$ let $A_k$ be its area times $10^{-5}$, $\bar m_k^-$ the mean log transport floor and $(a_k,d'_k)$ the centre and radius of its averaged basis box. Average the four corners with the exact area means of their bilinear coordinates. The signed box inclusion is preserved by positive averaging. Thus the true average loading $x_k$ belongs to this box. Define
$$
y_k=\log A_k+\bar m_k^-+a_k^\top b-(d'_k)^\top|b|.
$$
Jensen's inequality on the positive area measure, followed by Gaussian expectation, gives
$$
l=\sum_k\exp\{y_k+\tfrac12 v^-(a_k,d'_k)\}
\ \le E[V\mid\text{label}]
\ \le u=\sum_j W_j\exp\{c_j^\top b+d_j^\top|b|+\tfrac12 v^+(c_j,d_j)\}.
$$
The upper is Jensen's inequality in the opposite order, bounding the convex exponentiated Gaussian moment at a bilinear combination by the corresponding combination of its corner values.

Use $\theta_k\propto \exp y_k$ for an affine lower bound on log volume. For any probability vector $\theta$, the log sum of positive terms is at least its mean log term plus entropy. With these particular weights,
$$
\log V\ge \ell + \left(\sum_k\theta_k x_k\right)^\top LZ,\qquad
\ell=\log\sum_k\exp y_k .
$$
The coefficient of $Z$ is fixed independently of $Z$. Bound its norm between $\sigma_-$ and $\sigma_+$, the square roots of $v^-,v^+$ applied to the $\theta$-weighted average box. For a volume level $t>0$, a survival floor is
$$
p^-(t)=\Phi\big((\ell-\log t)/\sigma_*\big),\qquad
\sigma_*=\begin{cases}\sigma_+&\ell>\log t,\\ \sigma_-&\ell\le\log t.\end{cases}
$$
In the degenerate control, if zero SD is possible with equality, use zero instead. The exponentiated lower affine field, the mean of the exponentiated field and the actual random volume are distinct quantities.

### Survival upper and computation budget

Use the [Gaussian translation inequality](../enco-projection/design.md) within each label. Let $u(h)$ be the upper expectation above evaluated at $b+Lh$, and put
$$
z(h,t)=\min_{s\le v\le B}\left\{\tfrac12 v-\frac{\log u(h)-\log t}{v}\right\}-\|h\|.
$$
A survival ceiling $p^+(t)$ is the smallest $\Phi(-z(h,t))$ over available translations after guards, also capped by one and $u/t$. Every label gets the zero translation. No quadrature of the Gaussian CDF or sample of whole fields is required.

Find the initial upper quantile $T_0$ using the nominal zero-translation ceilings and the bisection rule below. Rank positive entries by descending nominal posterior weight times $\max(0,p^+(T_0)-p^-(T_0))$, with native slot or component order breaking ties. Select the first 128 or all positive entries if fewer. Keep original membership and weights of every entry. Each selected Gaussian receives the preceding sequence of 25 translations including zero, proposed for $T_0$ with nominal inputs. At step $k$ let $g$ be the subgradient of $\log u(h)$ using zero derivative of absolute value at zero, $D=\|g\|$ and $A=\log(u(h)/T_0)-g^\top h$. Move a fraction $2/(k+2)$ toward $-\max(0,1/2+A/D^2)g$. Require $s\le D\le B$ up to tolerance. Retain log means and shift norms. Reuse the same fixed proposals for all levels and sensitivity comparisons, evaluating the support inequality afresh at each level. A translation is a numerical instrument, leaving the law under test unchanged. The budget follows a post hoc result at Enco that only the first 17 of 4,096 translations were needed for the previous threshold decision. This new study covers thresholds and laws where those 17 would provide no assurance.

## Quantiles and tail contributions

Use weighted sums of $p^-$ and $p^+$ over the complete respective law. For $\delta=10^{-8}$ find a lower quantile bound $L_q$ where the lower survival exceeds $.025+3\delta$ and an upper bound $T$ where the upper survival is less than $.025-3\delta$. Use initial log endpoints $-128$ and $512$ and 44 bisections for each limit, checking the endpoints and reinstating the decision inequalities at the reported limits. Move final log limits apart by an additional $10^{-6}$ each. Use the same rule for $T_0$. Do not infer endpoint precision from a small forward probability residual. Larger downward and upward input perturbations correspond to the adverse run below. Require $L_q\le T$.

Let $w_i$ denote the weight of Gaussian entry $i$. For each entry take the following upper limit on its contribution conditional on that entry to the body, the expectation restricted to $V\le q$:
$$
B_i=\min\left(u_i,\;T(1-p_i^-(T)),\;
\int_0^T p_i^+(x)\,dx-Tp_i^-(T)\right).
$$
The integral identity uses $E[\min(V,T)]$ and subtracts $T$ times the probability above $T$. Use a 32-part equal-width upper sum, with value one at zero. Since $q\le T$,
$$
A_i=\max\{0,l_i-B_i,Tp_i^-(T)\}
$$
bounds from below the corresponding expectation in the upper tail. With $\alpha=.025$ and $M_-=\sum w_i l_i,\ M_+=\sum w_i u_i$, combine
$$
B_+=\min\{(1-\alpha)T,\sum_i w_i B_i\},\qquad
A_-=\max\{\alpha L_q,M_--B_+,\sum_i w_i A_i\}.
$$
A lower bound on the body is
$$
B_-=\max\left\{0,\int_0^{L_q}\sum_i w_i p_i^-(x)\,dx-\alpha L_q\right\}.
$$
Use a 32-part equal-width lower sum. Indeed $E[\min(V,L_q)]\le E[V\,1_{\{V\le q\}}]+\alpha L_q$. Compare the resulting limits
$$
\frac{A_-}{A_-+B_+}\le R\le1-\frac{B_-}{M_+},\qquad
\frac{M_-}{T}\le\mu/q\le\frac{M_+}{L_q}.
$$
Evaluate the limits in log or scaled arithmetic. A near-one lower share must also be reported by an upper on the missing fraction. No claim of tightness is made.

## Secondary transport diagnostic

Use the [transport definition](../calibration/screen/OCCUPANCY.md#estimand) including the isotropic collapse. A transport class consists of all entries with the same scale, reach, eccentricity, bearing and dilution. At zero eccentricity the three dilution shapes agree, so use one class for that reach and scale. Include all amplitude, angular power, independent and spatial noise settings, and every completed observation in the class. Check the archived transport counts where available. Splitting a Gaussian into identical slots of the same total weight must not change this calculation, up to the stated numerical margins.

For each class form the ratio of its **nominal** weighted mean floor contribution to its nominal posterior mass. Order classes by descending ratio, breaking ties by native scale then smallest native shape index. Starting from the empty set, add each whole class if the cumulative **adverse** mass upper remains at most $0.001-10^{-8}$, skipping a class that would exceed this budget. Use this one set $D$ in both numerical settings. This selection is a reproducible witness and need not be optimal.

With $L_D,U_D$ the two total expectation contributions from $D$ and $L_H,U_H$ those from its complement, the fraction carried by $D$ lies in
$$
[L_D/(L_D+U_H),\ U_D/(U_D+L_H)].
$$
An empty set carries zero. Conditioning the **same** posterior on $H$ changes any event probability by at most $P(D)$. This includes events defined by the same coherent regional volume on the two sides. It does not bound a change in the location of a quantile or transfer to a newly fitted model. Give a lower bound on the ratio of the old mean to the mean after this restriction using $(1-P(D))\,(1+L_D/U_H)$. Distinguish a positive witness from the weaker statement that this particular construction did not resolve the question.

## Computation, safeguards and stopping

* Before survey calculations test exact constant and affine log-amplitude laws, including a deterministic tie, independent positive quadrature of a two-location example with correlated coefficients, signed boxes at both angular seams and radial endpoints, contraction failures, missing and repeated entries, zero weights, tiny terms and several partitions of exactly duplicated slots. Check the lower deterministic formula and averaged basis boxes against direct production evaluations on manufactured geometry. Compare upper transport with the existing normalized formula plus $4u$. Include posterior means far below and above the threshold, near-flat mixture quantiles and both signs of the lower-variance rule.
* For every historical group check native dimensions, finite weights and coefficients, covariance symmetry within $10^{-12}$, positive Cholesky and contraction within $10^{-12}$, exact intercept and positive $s>10^{-8}$. Verify area and vertex mass restoration, independent amplitude by direct precision, ordered mean and variance limits and spatial decision inequalities. Require $10^{-7}$ agreement for log moments and point log weights, $10^{-8}$ absolute agreement for covariance, coefficient and probability checks. In the complete point laws compare the independent direct observation-covariance solve and the native factorization. Account for the uniform normalization constant consistently. Require agreement of recovered stored weight sums within $10^{-8}$ and check relative weights in logs where positive.
* For both settings lower each inferred translation probit by $10^{-7}$. Keep the signed vertex interpolation allowances of the previous study. Subtract at least $10^{-9}$ from lower deterministic log transport and add at least $10^{-9}$ to its upper. For adverse arithmetic also lower $\ell$ and log mean floors by $10^{-7}$, raise log mean ceilings by $10^{-7}(1+\|h\|)$, reduce all SD floors by $10^{-8}$, enlarge upper SDs by $10^{-8}$ and increase each translation penalty by $10^{-8}(1+\|h\|)$. Use lower and upper posterior masses $w_i\exp(\mp 2\cdot10^{-7})$, capped at one individually where necessary, to allow opposite changes in log numerator and normalization. In positive sums use the lower masses for lower contributions and the upper for upper contributions. For adverse calculations widen each conditional probability used in body and tail moment operations by $10^{-8}$ on the appropriate side, within $[0,1]$. Preserve at least $10^{-8}$ further comparison clearance as specified above. These are sensitivity checks in floating-point arithmetic without a directed-rounding guarantee.
* Avoid exponentiating small posterior weights separately when multiplying by possibly enormous volumes. Use log-sum-exp with per-sum scaling. In every positive sum where terms more than 700 log units below a finite maximum may round down, a lower sum may drop them while an upper sum charges at least their count times $\exp(-700)$ in relative units. For bounded probability sums the analogous absolute charge $N\exp(-700)$ is also sufficient when terms below that absolute threshold are omitted or rounded to zero. In selecting shifts an underflow can weaken a proposal, leaving the verified bound valid. Retain counts of structural zero weights and tiny terms.
* Stream one survey at a time. Keep the zero-translation limits, selected identities and trials, aggregate and group-level mean, decision and tail contributions, class-level ledgers, checksums and CPU times. Use signed survey checkpoints and preserve enough intermediate values locally for independent aggregation. Require a separate arithmetic check of all primary bounds and decisions within the comparison tolerances, including log-scale contributions. Preserve scientific results for every completed case even if weak. Stop and resolve a failed input or numerical guard before interpreting its result. No change to an archived packet, fit or scientific release is part of this experiment.
