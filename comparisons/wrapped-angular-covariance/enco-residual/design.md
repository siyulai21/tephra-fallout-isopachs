# How much probability change can an event actually attain?

**Exploratory follow-up to the [normalization comparison](../enco-overlap/design.md).** The question arose from the common intercept coordinates and the exact-field argument while the three-survey comparison was running. This study uses the same two posterior laws with all 225,792 labels, in the same archived geometry at Enco, Huilo and Satsuma. No selection of a smaller set of labels, survey refit or new volume bound is proposed.

## Decisions fixed before evaluation

1. Does the posterior change permit more discrimination on the complete state than on the discrete label alone? Require a new total variation lower bound strictly above the earlier upper for label variation.
2. For each of the twelve transfer questions in the preceding design, fix the same source ceiling $r$, direction, physical threshold and 256-cell event calculation (point-only at Enco). Let $S(r)$ be the supremum of target probability attainable by an arbitrary state event of source probability at most $r$. Compare its new lower bound with an upper bound using only label information, allowing randomized decisions in that benchmark.
3. If the attainable lower bound exceeds 0.025, the source ceiling **alone** cannot establish that every such target probability is at most 0.025. If the previous generic upper is below 0.025, it can. Otherwise leave that question unresolved. The attainable lower bound need not apply to the volume event that motivated the calculation. Do not extrapolate to specific contours or physical deposits.

Require absolute separation beyond $10^{-8}$ for every strict probability comparison. Retain unresolved results and repeat both censored comparisons at 64 cells as a sensitivity check. Use no fraction of a measured change as a decision threshold.

## An observed residual in the full state

Use the [original notation](../enco-overlap/design.md#a-common-likelihood). After point readings, write the remaining readings as $Y=\mu+Hz$ with standard normal vector $z$ under $P$ within one label. Before restricting the readings to their event, the conditional coefficient mean is $b+T^\mathsf{T}z$ and the covariance is $C_*=C-T^\mathsf{T}T$. Let $v=C_{*,00}>0$. Define

$$
X=-\frac{\beta_0-b_0-T_{\cdot,0}^\mathsf{T}z}{\sqrt v}.
$$

For point-only data omit $z$. Under the original posterior $X$ is standard normal independent of the remaining readings at that label. Under the normalized posterior $Q$, multiply the density by a label constant times $\exp(-u_i\beta_0)$. Substitution separates the reading factor and $\exp(u_i\sqrt v X)$. Thus $X$ has mean $d_i^-=u_i\sqrt v$ and variance one under $Q$, still independent of the remaining readings. Restricting the latter to their event leaves both statements true. Reverse the comparison by using $d_i^--X$. This construction needs positive conditioning mass. The **upper** from the earlier study additionally assumes convexity of the conditioning event.

Retaining just the label and this scalar gives conditional comparison curves $G_{d_i^-}$ from the preceding design. Using the same normalized weight brackets $p^\pm,q^\pm$ for source and target, the state distance is therefore at least

$$
\sum_i R(p_i^+,q_i^-,d_i^-).
$$

Take the larger of both directions and the previous label-only floor. Compare with the earlier upper using $d_i^+=u_i\sqrt{C_{00}}$. With point-only data both shifts coincide.

## Feasible events and a label-only ceiling

Use conditional source sizes $x_i\in[0,1]$ with $\sum_i p_i^+ x_i\le r$. Taking upper Gaussian residual tails within labels gives target mass at least $\sum_i q_i^-G_{d_i^-}(x_i)$. Use the earlier 28 bisections in $\log\lambda\in[-32,32]$ with $p_i^+,q_i^-,d_i^-$ and a source budget of $(1-10^{-10})r$. The small relative margin is an arithmetic sensitivity. Retain both final multipliers and the all-zero and all-one sizes. Mix a feasible and an over-budget proposal to meet the reduced budget, or use a feasible proposal unchanged. By concavity, the mixture of target values is a lower bound for the event using the mixed conditional sizes. Evaluate zero-displacement ties explicitly. Check feasibility again in log space, including Gaussian tail arguments where a probability underflows. Reject any final witness above the original budget.

For the label-only benchmark use

$$
C(r)=\sup\left\{\sum_iq_ix_i : 0\le x_i\le1,\ \sum_i p_i x_i\le r\right\}.
$$

The dual upper from the previous study with displacement zero gives $C(r)\le\lambda r+\sum_i(q_i^+-\lambda p_i^-)_+$. Repeat its search and include one as a trivial upper. This compares the information carried by label weights with information available in the full state. It says nothing about deleting labels or their sampling frequencies.

The same **optimal** tradeoff $S(r)$ holds on an ideal noiseless exterior coherent field if the [post hoc sufficiency argument](../enco-overlap/FIELD.md) applies. A state event can be replaced by a most powerful threshold on $dQ/dP$ at the same source size. Split ties, if needed, by one fixed log-field evaluation. Its distribution has no atoms since the coefficient posterior has positive density and the intercept column is 4. This preserves attainability even if the chosen residual itself cannot be recovered from the field.

## Checks

* Keep the original comparison inputs, checkpoint digests, evidence intervals and all grouped labels. Reconstruct each of the 256 common covariances from the actual survey and compare $v$ with direct conditioning on all readings, including their $10^{-9}$ training diagonal. Check the identity $d_i^-\le d_i^+$ for every label, source weights in both directions, probability budgets, and both upper and lower results at Enco.
* Include a correlated Gaussian example with one bounded reading, an atom or a tied label, and an endpoint or remote-tail budget. Independently check the Gaussian residual translation. Check the label-only dual against the exact fractional allocation on manufactured masses.
* Exhibit the distinction between a best event and a specific threshold. With independent unit normals $(X,Y)$ shift only $X$ by one. At source probability 0.01 the upper normal tail of $X$ can exceed 0.025 under the target. A fixed threshold on $e^Y$ at the same source probability retains probability 0.01. This is a mathematical example. No independence of actual volume and intercept is assumed.
* Preserve all multipliers, witness mixture weights, source costs and attained floors. Check absolute probabilities to $10^{-8}$ and component log masses to $10^{-7}$. Report rounding sensitivities and CPU cost. For any failed comparison retain the failure and investigate before interpretation.
