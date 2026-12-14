# When does a probability ceiling fail to settle a volume percentile?

At Enco the normalized model assigns at most 0.664% probability to volumes above 10,000 km³. An event respecting the [exact same probability budget](../enco-overlap/transfers.csv) can reach **4.357%** under the original model. That exceeds 2.5%. The budget alone cannot place the original 97.5th percentile below 10,000 km³. Settling that question requires information about the volume event itself.

This calculation concerns the **best possible event** under a probability budget. The 4.357% is attainable by a constructed decision rule. It gives no lower bound on the actual volume probability. The [previous volume calculation](../enco-overlap/README.md) still puts the original percentile above 100 and at most one million km³.

## Which budgets settle the question?

The [design](design.md) uses four source ceilings per survey. Enco starts from the normalized model and transfers to the original. Huilo and Satsuma start from the original model and transfer to the normalized one. For each exact source budget $r$ let $S(r)$ denote the largest target probability an event can have while spending at most $r$. The table gives upper bounds for rules based only on the discrete label, allowing randomization, followed by limits on $S(r)$ using the complete state. Thresholds identify **which budget** is being used.

Every numerical entry is a probability in **parts per million**. The comparison cutoff of 2.5% is 25,000 parts per million. The table adds 0.01 parts per million to each upper endpoint and subtracts the same from each lower endpoint before rounding outwards. The budgets themselves stay fixed.

| Survey | Budget from volume above | Label-only ceiling | Attainable floor | State ceiling |
|---|---:|---:|---:|---:|
| Enco | 100 km³ | 117,495.49 | 119,108.27 | 119,108.30 |
| Enco | 10,000 km³ | 40,513.43 | 43,574.20 | 43,574.23 |
| Enco | One million km³ | 18,654.95 | 19,059.07 | 19,059.10 |
| Enco | Earth volume | 13,003.17 | 13,004.52 | 13,004.55 |
| Huilo | 100 km³ | 9,686.48 | 9,680.52 | 9,686.87 |
| Huilo | 10,000 km³ | 50.82 | 50.93 | 51.16 |
| Huilo | One million km³ | 33.06 | 33.18 | 33.37 |
| Huilo | Earth volume | 10.49 | 10.59 | 10.71 |
| Satsuma | 100 km³ | 58,869.32 | 59,532.69 | 60,098.57 |
| Satsuma | 10,000 km³ | 87.63 | 110.63 | 111.96 |
| Satsuma | One million km³ | 25.24 | 34.03 | 34.46 |
| Satsuma | Earth volume | 10.62 | 14.97 | 15.18 |

Nine budgets force a target probability below 2.5% even for the best event. Three allow a larger probability. At 100 km³, the source ceilings at Enco and Satsuma already exceed 2.5%. Those ceilings alone give no lower limit on either source probability. The Enco 10,000 km³ case crosses the cutoff from below. For point-only Enco the attainable floor and state ceiling agree within $7.2\times10^{-12}$ before the display adjustments.

The complete-state rule beats the label-only ceiling in 11 of 12 primary comparisons. The numerical test remains unresolved at Huilo's 100 km³ budget. The three other Huilo gaps are each below 0.15 parts per million **between these bounds**. They furnish small positive lower limits on the advantage, with no claim that the true advantage is equally small.

The [coarser 64-cell event calculation](decisions.csv) leaves the Satsuma 100 km³ label comparison unresolved too. Huilo's coarser 10,000 km³ advantage passes the registered absolute difference margin $10^{-8}$, but the gap of $1.96\times10^{-8}$ would disappear if both endpoints were enlarged separately by $10^{-8}$ in adverse directions. All eleven primary separations survive that extra check. No conclusion on the 2.5% cutoff changes at the coarser resolution.

## Total variation

The [new variation limits](variation.csv) give a state distance of about 0.04707 at Enco, above the label distance of 0.04558. At Satsuma the finer partition gives a state floor above 0.00733 and a label ceiling below 0.00706. The coarser calculation could not separate these. At Huilo the state floor above 0.00962 remains below the label ceiling of about 0.00972. The registered criterion fails there at both resolutions.

## A threshold can behave differently from the best event

Take independent standard normals $X,Y$ and shift only $X$ by one. At source probability 0.01, an upper tail of $X$ reaches about 0.09236 under the shifted model. An upper threshold on $\exp(Y)$ at the same source probability retains exactly 0.01. The [example](controls.csv) illustrates why one cannot assign a generic attainable floor to a particular integral. It makes no independence assumption about the volcanic model.

## From a source ceiling to an attainable event

Write $P$ for the original crosswind-polar posterior and $Q$ for planar normalization. Both are the full unscreened regional laws in common coefficient coordinates from the [preceding comparison](../enco-overlap/README.md). Every discrete label retains its own posterior probability. All 256 covariance settings, 882 shapes per setting, point observations, reported minima and bounded observations match that calculation. At Enco the transfer goes from $Q$ to $P$. At Huilo and Satsuma it goes from $P$ to $Q$.

Under $P$, within a label, let $z$ be the remaining reading innovations after conditioning on the point reports. The conditional intercept mean is $b_0+T_{\cdot,0}^{\mathsf T}z$ and its remaining variance is $v=C_{00}-\lVert T_{\cdot,0}\rVert^2$. The intercept is a whitened coefficient multiplying a column of 4. The negative standardized intercept residual $X$ is independent of $z$ and standard normal. Under $Q$ the intercept tilt multiplies the density by a constant times $\exp(-u\beta_0)$. The resulting factor in $X$ is $\exp(u\sqrt v X)$, shifting its mean by $d=u\sqrt v$ without affecting independence. Conditioning on a positive-mass event in the readings leaves this residual law unchanged. In the reverse comparison replace $X$ by $d-X$. Convexity of the event is needed for the earlier upper bound. The lower construction needs only a measurable event with positive probability.

These statements give an explicit decision rule within each label. A Gaussian upper tail of source size $x_i$ has target probability $G_{d_i}(x_i)=\Phi(\Phi^{-1}(x_i)+d_i)$. The rule remains a deterministic threshold on the residual when $d_i=0$. With upper source masses $a_i$ and lower target masses $b_i$, the inequality $\sum a_i x_i\le r$ suffices for feasibility and $\sum b_iG_{d_i}(x_i)$ is an attainable lower bound. The [registered derivation](design.md) also gives a total variation floor, obtained by maximizing $\sum(b_iG_{d_i}(x_i)-a_ix_i)$ without a budget and checking the reverse direction.

The supremum over arbitrary events with this budget also applies on an ideal noiseless exterior field under the hypotheses of the [sufficiency argument](../enco-overlap/FIELD.md). The likelihood ratio is measurable there. A most powerful likelihood ratio test achieves the same optimum, with any tied probability split by an atomless fixed field evaluation. The proposed residual itself need not be recoverable from the field. An integral, raster or bed observation can lose information.

## How the sizes were chosen

For a multiplier $\lambda>0$ maximize $b_iG_{d_i}(x)-\lambda a_ix$ over $x\in[0,1]$. For a positive shift, differentiating gives

$$
x_i=\Phi\left(\frac{\log b_i-\log a_i-\log\lambda}{d_i}-\frac{d_i}{2}\right).
$$

For zero shift take $x_i=1$ when $b_i>\lambda a_i$ and zero otherwise. At an exact tie test both including and excluding all tied labels. Keep the two final multipliers after 28 bisections in $[-32,32]$ on the log scale, together with the all-zero and all-one vectors. The ordinary-scale search only proposes sizes. Recalculate their source costs and target values by log normal probabilities and log sums, including terms that underflow on the ordinary scale.

The search aims at $r'=(1-10^{-10})r$. Compare every feasible proposal and every combination of a proposal below this budget and one above it that gives cost $r'$. For costs $c_1<r'<c_2$ the first weight is $(c_2-r')/(c_2-c_1)$. Compute the two weights from log slacks. A single threshold using each mixed size attains at least the mixed lower bound because each $G_d$ is concave. Recheck the winning source cost in log space against $r$. Also evaluate the actual threshold power via inverse log CDFs. If a unit log size rounds slightly above zero, keep the original cost and clip that size to one for this check. Use the smaller of the mixed and direct values, capped at one.

The [size ledger](sizes.csv) and [decision table](decisions.csv) preserve the proposed multipliers, chosen mixture, weights, costs and powers. The [price ledger](prices.csv) retains the separate dual comparison with zero displacements. That comparison even lets a decision based on labels alone randomize within each label. A strict advantage over its ceiling is sufficient evidence that the labels alone lose predictive information for some decisions. Failure to separate the bounds leaves the comparison open. Reported decisions require a margin greater than $10^{-8}$.

## Checks and replay

The [group diagnostics](groups.csv) compare the intercept variance with $1-16\mathbf 1^\mathsf{T}K^{-1}\mathbf 1$ using a second full covariance construction, all completed readings and the original $10^{-9}$ diagonal. Revealing every other coefficient and preservation effect would leave variance $(1+16\sum_i 1/\nu_i^2)^{-1}$ from the independent log errors $\nu_i$, including the diagonal. This supplies a positive lower check. Every label's residual shift is also checked against the preceding, generally larger shift $u\sqrt{C_{00}}$. At Enco they agree identically.

The [conditional controls](conditional.csv) instead integrate over the original coefficient, with a conditional reading interval. They include both signs of correlation, finite and one-sided events, and both posterior tilts. The [remaining controls](controls.csv) include a fractional knapsack comparison, ties, endpoint and remote-tail budgets, and [explicit sizes](control_sizes.csv) and [dual prices](control_prices.csv). The sensitivity margins address arithmetic resolution. They do not certify directed floating-point bounds.

The 32 conditional tests agreed to $3.34\times10^{-16}$ in probability. Across 768 groups the maximum absolute discrepancies were $2.12\times10^{-15}$ in variance and $3.56\times10^{-15}$ in displacement. The log point weights agreed exactly in the original model and to $2.33\times10^{-10}$ in the normalized model. All 20 budget searches found brackets. Up to 183,991 finite log sizes at one multiplier would convert to zero in ordinary floating-point arithmetic. The smallest difference between a direct threshold power and its mixing lower bound for an individual label was about $-3.0\times10^{-15}$. We kept the smaller aggregate value.

A separate calculation reconstructed the residual shifts from the direct covariance solve, used ordinary normal tails and summed the weighted probabilities in extended precision. The largest of 210 absolute discrepancies in variation, candidate probabilities and final mixtures was $1.55\times10^{-15}$ or less. Sorting the labels by their likelihood ratios and splitting one boundary label gave an independent optimum for the relaxed label-only comparison. The computed label ceilings exceeded these optima by between $1.09\times10^{-15}$ and $8.23\times10^{-11}$.

The first run emitted a CSV parser deprecation warning. We retained the round-trip parser on older pandas versions and used the standard parser from pandas 3.1 onward. A second full run reproduced all ten scientific tables byte for byte. The only change among the 44 inventory entries was the parser compatibility edit in the study driver. Each run used about 21 seconds of CPU time after the earlier checkpoints were available.

First follow the [previous replay](../enco-overlap/README.md), retaining its three local blocks under "$out/overlap/blocks". The [source inventory](sources.csv) and [survey checksums](surveys.csv) identify the exact files and numerical arrays used. The compressed block digests include elapsed CPU metadata. For a new run use each regenerated block with its own verified sidecar. Compare the array digests separately. No missing block triggers an automatic fit. From the same repository root and single-thread environment run

~~~sh
python -m benchmarks.wrapped_angular.enco_residual_study \
  --root "$old" --previous "$out/overlap" --output "$out/residual"
python -m pytest -q tests/test_enco_residual.py tests/test_enco_residual_data.py \
  tests/test_enco_residual_study.py
~~~

Use a fresh output directory. The transfer study requires the same numerical source files and historical evidence as the preceding run. Its local blocks support independent recalculation. They are unnecessary for the public table checks.

## Qualitative strictness beyond the registered tests

**Post hoc proof.** The following argument came after the numerical comparisons. It requires a finite collection of strictly positive masses under both laws and at least one label with $d_i>0$. Those conditions hold here. The proof gives no lower bound of practical size and leaves the unresolved numerical comparisons above unchanged.

Consider the exact label masses $p_i,q_i$. A randomized decision based on labels alone maximizes $\sum_i q_i x_i$ over $0\le x_i\le1$ and $\sum_i p_ix_i\le r$. Compactness gives an optimizer. For $0<r<1$ it spends the full budget. A residual threshold at the same sizes achieves $\sum_i q_iG_{d_i}(x_i)$. For a positive shift $d$,

$$
G_d(x)>x\quad(0<x<1),\qquad
G'_d(x)=\exp(-d\Phi^{-1}(x)-d^2/2),
$$

so its right derivative at zero is infinite and its left derivative at one is zero.

* If any shifted label has an interior size, the residual rule already improves the objective.
* If a shifted label has zero size, move a small amount of source probability into it from any label with positive size. The donor's loss per unit transferred stays finite. The recipient's gain per unit tends to infinity.
* Otherwise all shifted labels have size one. Since $r<1$, an unshifted label has space. Move a small amount of source probability from a shifted label into that space. The donor's loss per unit tends to zero and the gain per unit is strictly positive.

Each transfer uses source probability, so a change of size on label $i$ divides the transferred amount by $p_i$. All ratios $q_i/p_i$ are positive and finite. Thus the residual rule can strictly improve on label-only decisions at every interior budget in exact arithmetic. The proof does not apply at zero or one.

Total variation also increases strictly when the residual is included. For a positive shift, the maximum of $q_iG_{d_i}(x)-p_i x$ is strictly above both endpoint values by the derivative limits. Without that shift the maximum is $(q_i-p_i)_+$. Summing over labels yields the claim. More generally the identity

$$
R(a,b,d)-(b-a)_+=R(\max(a,b),\min(a,b),d)
$$

follows by exchanging the laws and complementing the Gaussian threshold event. Here $R$ is the [weighted one-label maximum](../enco-overlap/design.md). The identity permits a direct bound on the increase using matched mass intervals. The registered tests deliberately compare separate upper and lower bounds. We did not run a second optimization of the increase.
