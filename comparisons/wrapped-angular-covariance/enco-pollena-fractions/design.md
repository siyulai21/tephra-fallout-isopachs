# Can a single fraction law account for revealing either Pollena component?

[First masking study](../enco-pollena-components/README.md) · [Survey evidence](../../../data/audits/vesuvius-pollena-472/README.md) · [Partial reports](../partial-exposure/PLAN.md)

The first comparison found that assigning a higher fraction to the revealed part helped when the main sequence was visible and harmed when only ash was visible. These two hypotheses each gave the revealed part a mean fraction of 0.75. Their expectations cannot jointly describe a partition of one recorded sum. Compare explicitly complementary models. This is a development study motivated by the outcomes at these same sites. It is not a prospective validation.

## Fixed targets and shared constraints

Repeat the [masked comparison](../enco-pollena-components/design.md) on the same 37 complete sections in the 123-site historical input. Require the four earlier source hashes and repeat the source join and duplicate checks. The previous [join](../enco-pollena-components/joins.csv) has SHA-256 `8d22107fe9eacb420a87c6739741cc1c13c2ed83a4f19367b1c57706b27eb20d` and its [forecasts](../enco-pollena-components/forecasts.csv) have SHA-256 `284346154bb5c3ecac6cae9fa929f49c42f3db00455aad058d13c464c619e4f9`. Use those forecast values only for final checks.

Keep both training panels, all three transport laws and every one of the 225,792 component priors. Use each panel's full set of known locations to fix its own geometry, as before. Hold out each complete sum and both its constituents before training the predictive sum distribution and any share law. Then reveal just one constituent, in separate trials for main and ash. The recorded sum is used to score predictions. Training pairs each contribute once to the fraction fit. Do not use an inferred share from any of the 86 minima.

Let $Y$ be log reported total thickness including the same preservation and reading scatter as in the previous study. Write $g(y)=\sum_iw_i\phi_{v_i}(y-\mu_i)$ for its predictive density at the held site before revealing the part. The weights and Gaussian moments use only the training readings. Let $F$ denote the **main sequence** share, so the ash share is $1-F$. Test the assumption that $F$ is independent of $Y$ under each candidate law. No extra measurement mechanism, rounding distribution, ash transport process or spatial field of shares is inferred. In particular a single revealed part can arise from many sums and shares. Recovering a marginal sum does not identify that partition.

## Models fixed before this comparison

For the main share test $\operatorname{Beta}(3,1)$, its reflected control $\operatorname{Beta}(1,3)$, and $\operatorname{Beta}(1,1)$. Always interchange the two parameters for an ash reveal. Include these additional models.

1. **Training-only beta law.** For every integer pair $1\le a,b\le6$ maximize the following product over the other complete pairs in the training set, with $f_i$ the main share,
$$
 B(a,b)^{-n}\left(\prod_i f_i\right)^{a-1}
              \left(\prod_i(1-f_i)\right)^{b-1}.
$$
Use exact rational products in source units, including $0^0=1$ for an exponent zero. This finite grid defines a proper finite law even at a boundary maximum. Record every maximizer and whether a parameter hits six. Mix tied densities equally **before** conditioning on the revealed amount. Use the uniform density with no training pairs. The product is a fitting criterion on a nonrandom set of dependent sections. No uncertainty interval for the parameters follows from it.
2. **Training shares reweighted by the total model.** Place mass $1/n$ on each other recorded main share, preserving repeats. For a revealed log part $\ell$ let $f$ be the corresponding share of that part. An atom gives the implied log sum $\ell-\log f$. Its conditional weight is proportional to $g(\ell-\log f)$ since the derivative of log total with respect to log part is one. A zero share is incompatible with a strictly positive reveal. If all atoms are incompatible or no training shares exist, use the uniform fallback and flag the result. The actual complete pairs are all strictly positive.
3. **Unweighted other-site ratios.** Repeat the original empirical reference using exactly those same pairs with equal weights after the reveal. Its discrete observations are the reciprocals of the corresponding shares. This conditional reference does not multiply by a density of totals. As in the first study its two primary scores must agree by reversal of the three complementary thresholds in the absence of ties.

Keep the original threshold completion as the paired score reference. Include the original deterministic part-as-sum and high-fraction results as checks. For a main reveal the first fixed beta must reproduce high-fraction completion, and for an ash reveal its reflection must do so. Test the uniform case on both arms. Neither the asymmetric fixed laws nor any estimated law is presumed transportable to an actual eroded or missing section.

## Likelihood and numerical checks

For an ordinary revealed thickness $p>0$ at log sum $y$ and a continuous revealed-share density $h$, the density of $p$ is $e^{-y}h(p e^{-y})$ on $p<e^y$. On changing to $\ell=\log p$, multiply by $p$. The resulting density is $f h(f)$ at $f=\exp(\ell-y)$. The two likelihoods differ only by the known observation factor $p$ and give the same conditional laws of totals. For a discrete share the analogous ordinary density is $g(\ell-\log f)/p$. Omitting the share Jacobian in the continuous likelihood would change the forecast.

For the beta laws use $x\ge\ell$ and
$$
H_r(x)=\sum_i w_i\exp\left[r(\ell-\mu_i)+r^2v_i/2\right]
     \Phi\!\left(\frac{\mu_i-rv_i-x}{\sqrt{v_i}}\right).
$$
The unnormalized probability of $Y>x$ given the log reveal is
$$
N_{ab}(x)=B(a,b)^{-1}\sum_{k=0}^{b-1}(-1)^k{b-1\choose k}H_{a+k}(x).
$$
Divide by $N_{ab}(\ell)$ after forming any mixture of tied densities. Preserve the normalizing constants in a mixture. For threshold completion use $H_0(x)/H_0(\ell)$. Evaluate log Gaussian sums and use compensated or extended precision for the signed sums after rescaling. Track the sum of absolute terms divided by the net value. A nonpositive net density, a condition ratio exceeding $10^5$ or a probability outside $[0,1]$ by more than $10^{-10}$ requires independent positive quadrature and replacement only after reporting and resolving the discrepancy.

Check the positive density integral
$$
\int_{x-\ell}^{\infty}g(\ell+t)\exp(-at)(1-\exp(-t))^{b-1}/B(a,b)\,dt
$$
independently by adaptive integration. Use all laws on manufactured mixtures and all continuous fraction hypotheses at the first, middle and last original target in each panel and transport for ordinary site withholding. Compare the normalizer and at least the three primary probabilities. Require absolute probability agreement to $10^{-8}$, with changes of ordinary units, arm reflection and exact decimal ties also tested. Check that interchanging every pair of constituent values, swapping the arm and reflecting the fraction law leaves the predictions invariant. Compare against the first study on both masks, including CDFs at the observed sum. Preserve any failures. No asymptotic or directed-rounding guarantee is assumed.

## Dependence and overlapping evidence

The historical [site audit](../../../data/audits/vesuvius-pollena-472/README.md#checks-on-unusual-sections-and-missing-beds) already identified Cimitile US1 and US2 within a single excavation, possible disturbance also flagged in lahar deposits, and closely spaced profiles. Keep disputed ID 146 and ambiguous ID 288 excluded. Keep accepted 147 as a minimum only in its usual panel and 101 as a complete section with unknown erosion. The separately recorded main and late-ash columns are counted once each in cm. The pairs cannot establish that all contributing observers drew identical stratigraphic boundaries.

In addition to ordinary single-site withholding, connect accepted coordinates at Euclidean separation at most 100 m in the source UTM zone 33N coordinates. Form connected components on the entire 123-site survey. This fixed spatial sensitivity is motivated by a preliminary check of positions. It is not a declaration that nearby sections are duplicates or that 100 m is a correlation range. Three nonsingleton sets contain complete targets.

* IM-CM1 (111) and Pozzonuovo US2 (147).
* Saviano IDs 150 through 161, containing eight complete sections.
* Nola Croce IDs 228, 229, 231, 232 and 233, containing one complete section.

When predicting a held site, exclude the entire connected set from both the training likelihood and the training pairs, preserving the original coordinate-only geometry. In the complete-only panel a set containing a single complete section therefore changes nothing. Recompute all affected predictive mixtures, including threshold and both empirical references. Reuse an ordinary result only when both training sets are identical. Verify the exact excluded IDs and at least one affected target per set and panel against explicit conditioning and held-reading perturbations. Report the number of sites and distinct groups. Keep predictions at every target, without counting the two arms as independent.

## Reporting

Repeat the original strict ratio thresholds, equal-site primary Brier score at 1.25, 2 and 5, separate 10 and 20 results, CDF limits and central coverage indicators. Use integer ratios for empirical prediction ties and generalized inverse quantiles. Report separately by site or group withholding, arm, law, transport and training panel. Include model differences from the threshold reference and counts of sites with smaller, equal and larger losses. Include the range of paired differences when removing each whole connected set from scoring, holding predictions fixed. Report the mean of the within-set mean losses with equal weight on each connected set, in addition to the primary equal-site score. Preserve all paired rows, chosen beta parameters, normalizers and numerical diagnostics. Do not rank real catalogue reconstructions or infer physical erosion effects from these scores.
