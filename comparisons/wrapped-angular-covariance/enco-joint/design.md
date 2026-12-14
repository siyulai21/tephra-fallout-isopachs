# Can dependence change a pair of thickness forecasts when both local probabilities look similar?

[One-location design](../calibration/screen/MARGINALS.md) · [Geometry audit](../calibration/screen/MARGINAL-GEOMETRY.md) · [Stored labels](../calibration/screen/OCCUPANCY.md) · [Survey checks](../enco-overlap/README.md)

This exploratory study follows the one-location checks. A measured layer gives no direct evidence for the joint posterior at the proposed sites. The comparison evaluates the effect of numerical approximation under one model on three examples. It cannot establish which predictions are empirically correct.

## Cases and questions fixed before paired results

Use Enco, Huilo and Satsuma from the normalization study because their point conditioning and paired censoring calculations already have independent checks. Restore the historical inputs and posterior packets at 61df518fd05b28c0ea04cea0beaa04af0586c3d4. Retain its **original** crosswind-polar likelihood, archived geometry, minimum treatment and data hashes. Use $P$ for the exact mathematical posterior over 225,792 discrete labels and regional coefficients. Here $Q$ denotes the historical **stored** approximation to that same law. The earlier planar normalization alternative does not enter. A fresh computation must verify all three earlier inventories and survey guards.

Use the archived continuation, axis scale and basis in both training and prediction. Condition on every point plus the joint event at any bounded readings with the same $10^{-9}$ reading diagonal. Predict coherent regional log thickness in cm only, excluding additional independent or spatial preservation noise. For $Q$ use every positive slot at its normalized weight and retain multiplicities. Check the original sum within $10^{-10}$ of one. Identify the covariance group and mean shape by the same assignment procedure and require the preceding SHA-256 for the ordered assignment. Check positive probe covariance and flag any use of the packet's $10^{-12}$ marginal variance floor.

Use the five fixed [roles](../calibration/screen/marginals/sites.csv) from MARGINALS and all ten unordered role pairs. At each site keep the seven fixed [threshold definitions](../calibration/screen/marginals/thresholds.csv), namely 0.5, 2, 8 and 32 cm and the 2.5th, 50th and 97.5th percentiles of the historical local packet. For each pair combine the **same definition** at both ends. The two median thresholds, for example, usually refer to different thicknesses. Require the original site and log threshold tables at commit 012e9765d3a13af51c7b475de1a0a58d90e7786e. Reproduce the locations and thresholds within $10^{-8}$ km and $10^{-8}$ log cm respectively and the packet CDFs within $10^{-8}$. Evaluate at the original thresholds. Compare each new full marginal interval to the [adjusted limits](../calibration/screen/marginals/adjusted/thresholds.csv), preserving any disjoint cases for investigation before interpretation. The earlier limits refer to CDFs. A CDF interval $[l,h]$ gives a survival interval $[1-h,1-l]$ at exactly the original threshold, reversing the difference sign.

There are 210 pair queries and 105 local exceedance controls. Each pair event requires **both** regional thicknesses strictly above their respective thresholds. The signed contrast is always $P-Q$. Keep three survey results separate. Do not treat the 210 dependent queries as a random sample of deposits.

## Separate joint prediction from dependence

For a fixed query let $a,b$ be the two single-site survival probabilities under one law. Let $J$ denote their coherent joint survival probability. Define $I=ab$ and $D=J-I$, the covariance of the two exceedance indicators. Before evaluating a joint probability, record what follows from marginals alone,

$$
\max(0,a+b-1)\le J\le\min(a,b).
$$

For $D$ subtract $ab$ using opposite endpoints, or minimize and maximize the piecewise bilinear expressions over the same marginal intervals. Use opposite endpoints for signed and absolute differences between laws. Require the independent-label control $I$ inside the Fréchet bounds. No positive association assumption is made.

The two primary contrasts are $\Delta J$ and $\Delta D$. A change hidden from the individual checks at cutoff $\tau$ requires both single-site absolute differences strictly below $\tau$ and the specified joint or dependence absolute difference strictly above $\tau$. Use $\tau=0.01$ primary and 0.025 secondary for each contrast. Retain signs, absolute lower and upper limits and unresolved results. Give the maximum lower and maximum upper over each survey and threshold class separately. If no separation is supported, state how many queries are explicitly below the cutoff and how many remain open.

Two additional controls explain where differences might enter. For each law write $i$ for one **native label**, the covariance setting and mean shape. Given that label and completed bounded readings $z$, let $a_i(z),b_i(z)$ be the two local conditional survival probabilities. Define

$$
H=E_i E_{z\mid i}[a_i(z)b_i(z)],\qquad
L=E_i\{E_{z\mid i}[a_i(z)]\, E_{z\mid i}[b_i(z)]\}.
$$

At the packet use slots within their assigned native label, renormalizing their actual probabilities within each native label. Preserve aliases such as distinct isotropic direction labels. Regrouping them can change $L$ when different packet slots have different completions. This term is specific to the native labels. At Enco there are no bounded readings, so $H=L$. For $P$ and $Q$ separately,

$$
J=I+(L-I)+(H-L)+(J-H).
$$

Independent labels and independent coefficients give $I$. Sharing a native label while independently completing its readings gives $L$. Sharing both label and readings but using independent residual regional coefficients gives $H$. A single coherent field gives $J$. Report differences of these three dependence contributions and their sum $\Delta D$. This is a probabilistic decomposition. None of the controls with independently sampled fields is proposed as a physical deposit.

## Computing the full-law integrals

Condition on point readings first. Normalize these label weights to sum one. Write the remaining readings as $\mu+L_yz$ with standard normal innovations $z$. At the probe pair write the conditional log field as $m+Wz+\epsilon$, with covariance $R$ of the residual $\epsilon$ independent of $z$. Use the existing unscreened conditional calculation. Check a second full Gaussian solve for means, covariance and reading cross-covariance. For $J$ retain $R$. For $H$ replace $R$ by its diagonal. This preserves $WW^\mathsf T$, so the same completed readings still influence both probes.

Within each label write $e$ for the probability of the remaining reading event $G$. For a single-probe event $F_s$, let $m_s$ be the joint probability of $F_s$ and $G$. For a pair $F$ use the corresponding probabilities for $J$ and $H$. The unnormalized contribution for $L$ is $m_s m_t/e$. For $e=0$ that contribution is zero. Bound the ratio using positive endpoints and cap by $\min(m_s,m_t,e)$. If the lower denominator is zero, retain the cap as the upper. Sum each contribution against the point-conditioned weights and divide once by the aggregate event mass using opposite endpoints. Keep all labels in the denominator. With no bounded readings $e=1$ and only univariate or bivariate Gaussian probabilities are needed.

### One-dimensional integral for one or two probes and two bounded readings

Negate and standardize the probe variables to turn exceedances into upper limits. Standardize the two remaining readings keeping their original orientation. Call the resulting Gaussian blocks $X,Y$, with covariance matrices $A,B$ and cross covariance $C$. Let $f(t)$ be the joint probability of $F(X)$ and $G(Y)$ when only the cross covariance is changed to $tC$, $0\le t\le1$. Then $f(0)=P(F)P(G)$, and $f(1)$ is the required numerator term. Check positive definite blocks and full covariance. Coincident probes under the coherent law reduce to one threshold at the larger physical cutoff. Do not make this reduction for the independent-residual calculation, even at coincident probes. For other singularities fail the affected comparison.

Differentiate the Gaussian density in a cross-covariance entry. Its derivative is the corresponding mixed derivative in the two coordinates, by the Gaussian Fourier transform. The compact interval of positive definite covariances gives an integrable polynomial times a common Gaussian envelope. Integrating by parts over the rectangles gives

$$
f'(t)=\sum_{i,j} C_{ij}
\sum_{x,y} s_x s_y\,\phi_2(x,y;tC_{ij})\,
P_t(F_{\setminus i},G_{\setminus j}\mid X_i=x,Y_j=y).
$$

The inner sum runs over the finite endpoints on those two coordinates. The sign $s$ is positive for an upper endpoint and negative for a lower. The conditional probability has at most two remaining coordinates and is evaluated using the Schur complement. Treat endpoints at infinity as zero boundary terms.

### A deterministic Gauss–Legendre remainder

Whiten each block and rotate by the singular vectors of the whitened cross covariance. Let $\rho<1$ be its largest singular value. Expand the indicators in orthonormal probabilists' Hermite polynomials with coefficients $a_\alpha,b_\alpha$. If the block dimensions differ, append an unused independent coordinate. The generating function of a correlated standard normal pair gives zero cross expectation for unequal degrees and $(t\sigma)^k$ at matched degree $k$ and correlation $t\sigma$. The independent canonical pairs therefore give

$$
f(t)=\sum_{k\ge0} c_k t^k,\qquad
c_k=\sum_{|\alpha|=k} a_\alpha b_\alpha \prod_j \sigma_j^{\alpha_j}.
$$

For positive degrees, Cauchy–Schwarz and Parseval bound $\sum_{\alpha\ne0}|a_\alpha b_\alpha|$ by $\sqrt{\mathrm{Var}(F)\mathrm{Var}(G)}$. Since $k\rho^k$ is bounded, the differentiated series converges uniformly. For the $N$-node Gauss rule on the unit interval put

$$
m_j=\sum_\ell w_\ell t_\ell^j,\qquad \delta_k=1-km_{k-1}.
$$

The error $\delta_k$ is zero for $1\le k\le2N$. For larger $k$ the interpolant matching values and derivatives of $k t^{k-1}$ at all $N$ nodes lies below the monomial, by its nonnegative order-$2N$ derivative and the product of squared nodal factors in the Hermite interpolation remainder. The rule integrates the interpolant exactly and has positive weights. Hence $0\le\delta_k\le1$. The resulting absolute error on $f(1)$ is at most

$$
\sqrt{\mathrm{Var}(F)\mathrm{Var}(G)}
\max\left\{\rho^{K+1},\ \max_{2N<k\le K}\rho^k\delta_k\right\}.
$$

This is always bounded by $\rho^{2N+1}/4$. Use $K=16N$. Compute $\delta_k$ in rational arithmetic. The nodes are roots of $\sum_{j=0}^N p_jt^j$ with $p_j=(-1)^{N-j}\binom Nj\binom{N+j}j$. Starting with $m_j=1/(j+1)$ for $j<N$, use $p_Nm_j=-\sum_{h<N}p_hm_{j-N+h}$ for $j\ge N$. Check every asserted exact zero and sign. Enlarge each numerical canonical correlation by $10^{-10}$ before applying this bound, capped at one. Keep Gaussian CDF, matrix and floating-point errors separate from this real-arithmetic remainder.

## Numerical choices and checks

1. **Marginal-only limits first.** Run the existing Huilo covariance and study checks, convex study checks and calibration marginal archive and transfer checks. Before evaluating any historical pair, build the Fréchet ranges for all 210 queries from the earlier adjusted one-site limits and record the parent table hashes. Repeat with the new one-site calculations. These older limits retain the original simulation qualifications. Compare to a manufactured pair of standard normals with correlation $+0.9$ under one law and $-0.9$ under the other. The marginal medians match exactly and the joint probability difference at zero is $\arcsin(0.9)/\pi$. In a second construction use two equiprobable native labels, no bounded readings, independent unit normal residuals and mean pairs $(1,1),(-1,-1)$ under one law versus $(1,-1),(-1,1)$ under the other. The difference at zero appears exclusively in $L-I$.
2. **Gaussian probabilities.** Use univariate normal CDFs and Owen's $T$ for bivariate Gaussian CDFs, with explicit cases at zero cutoffs and perfect correlation. Compare against independent conditional-normal quadrature for positive and negative correlations, near-singular limits, equal, opposite and remote cutoffs and values near zero. Test the Plackett calculation with finite intervals, one-sided reports, zero and signed correlations, coincident probes, duplicate training rows and an independent conditional integration over the standardized remaining readings. Check the rational monomial remainders against numerical quadrature. Keep manufactured discrepancies and fail comparisons exceeding the analytic allowances plus $10^{-8}$.
3. **Numerical sensitivities.** Enlarge each computed one- or two-variate probability and final joint numerator by $10^{-9}$ on either side in addition to its analytic truncation allowance. Propagate every CDF allowance through signed endpoint differences, products and signed Plackett terms, including large density factors, before adding the final numerator allowance. Intersect with the corresponding Fréchet limits and the unit interval. Require nonempty intersections. Propagate positive lower and upper sums and denominator bounds with opposite endpoints. The real-arithmetic estimates take all Gaussian probabilities before any floating-point clipping. Use a separate final $10^{-8}$ margin for strict probability decisions. These allowances check sensitivity to numerical error. They do not imply directed-rounding certification.
4. **Effort limits.** At Enco and in all stored packets evaluate the entire mixture directly. For the two bounded surveys, sort labels by descending point weight times upper event probability, resolving ties in native order. Permit a suffix with total upper joint mass at most $10^{-6}$ times the lower evidence. For a computational cap, stop at 32,768 retained labels if the prefix would be longer. Carry the entire remaining suffix explicitly with zero to full-event upper contributions and report if the omitted fraction exceeds the target. Retain the denominator of all 225,792 labels. Within each retained geometry, event dimension and probe choice use the first order in $2,4,6,8,12,16,24$ for which one quarter of the rational remainder factor is at most $4\times10^{-6}$ times the aggregate lower event evidence. If necessary use 24 with its actual bound. For each joint term tighten by the separate variance factors when available, using the maximum $p(1-p)$ over its interval. Aim for absolute widths below $10^{-4}$ on $J$ and $D$. Record any wider limits without relaxing a decision rule or changing the probes.
5. **Recalculation.** Require agreement between the two point and completed covariance constructions within $10^{-8}$, and compare the point log masses to the historical normalization controls within $10^{-7}$. Check the bivariate reading event at the new full-precision geometry against the earlier 64- and 256-cell brackets and order-128 calculation in aggregate. Confirm every stored label assignment and all normalized weights. Recompute the largest point-weight-times-event label in each bounded survey with independent tensor quadrature of the independent reading innovations, conditioning explicitly on each completed vector. Use the coherent pair with largest canonical correlation and its independent-residual control at 2 cm and the local median. Break ties by role order. Integrate the first standardized innovation over its interval intersected with $[-9,9]$ and the second over its conditional interval intersected with $[-9,9]$. Omitted probability is at most $4\Phi(-9)$. Compare 32 and 64 nodes per coordinate. Extend once to 128 for a discrepancy above $10^{-8}$. Require agreement of the last two orders and inclusion in the analytic enclosure expanded by $10^{-8}$. At the point-only survey check the largest posterior-weight label by direct bivariate conditional integration.
6. **Reporting.** Preserve the exact input, code and numerical source inventory, ranks, evidence intervals, omitted weights, attained orders, maximal numerical residuals, all pair and component limits, decision counts and CPU cost. Report a disjoint historical marginal or failed guard explicitly and withhold interpretation pending resolution. Reuse only complete case checkpoints with verified source hashes. No fit, change of model, new survey or tuning of the comparison to the resulting differences is proposed.

The original site and cutoff inventories and the adjusted transfer margins have the following SHA-256 values.

| Record under calibration/screen/marginals | SHA-256 |
|---|---|
| sites.csv | b7f2fa460b4c560697859813b8b396e087c40040ea1b1b502847b900b6acd8cd |
| thresholds.csv | 6711c41e76624a3bf52cb247e27ccf2a326ed36a3836106adb949a0444f70687 |
| adjusted/thresholds.csv | 01f69519524aeefcc5e3f2b202253a764a32829e7d9ef70fc45ff9f9416e2f0c |
