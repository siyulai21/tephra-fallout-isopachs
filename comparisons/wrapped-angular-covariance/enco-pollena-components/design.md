# How well can the Pollena total be predicted from one recorded component?

[Field interpretation and omissions](../../../data/audits/vesuvius-pollena-472/README.md) · [Observation laws](../partial-exposure/PLAN.md) · [Separate tail audit](../enco-pollena/design.md)

## Purpose and population

The accepted Pollena thickness is the main sequence plus late ash. Of the 123 accepted sites, 51 have the main component only, 18 have ash only and 17 report both with possible erosion. They currently enter as point readings at the reported minima. Both positive thicknesses occur at the other 37 sites. Hide one component at a time at these 37 complete sites and test how well the partial reading predicts the reported sum. Keep every site and both masks. This diagnostic tests missing components at complete sections. It cannot establish the effect of erosion. The exercise uses an existing nonrandom survey and leaves the fit to the 86 minima and all deposit-volume estimates unchanged. Sites with both components may differ systematically from the actual incomplete sites.

Use [revision 61df518f](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). Require these SHA-256 values.

| Input | SHA-256 |
|---|---|
| Registered fitting table | 8f4a996ee32fca3b9fbf7804c5f63ddecc0799256e8052d067d6e14590e72535 |
| Reported table | 0ac8319c9adb39379ac6d9669fc2912f81f50b666bb0a6dc8283a67c0ce93234 |
| [Locality ledger](../../../data/audits/vesuvius-pollena-472/localities.csv) | a7d394b82ff301501e431b150ae7cb1d32eb2901d5351c95dddeb523d98ec7dc |
| [Workbook transcription](../../../data/audits/vesuvius-pollena-472/workbook-rows.csv) | b3ac3172aada2019d3871263da854a04691fef018781afaf87778d5361f1d4be |

Join on the original evidence identifier and workbook row. Keep the main and ash columns, original unit convention, source identifier, location, erosion flag, accepted observation kind and total. Verify the accepted sums, tags, positions and unique identifiers against the source transcription. Check for duplicate and repeated coordinates. A repeat among the 123 would require withholding the entire cluster and a new protocol. Preserve the explicit ash zero at T38 as an incomplete site. Include the historically accepted complete row at ID 101 with unavailable erosion assessment, labeling it separately. No missing or disputed site enters as a zero.

## Fixed forecasting experiments

Use the original crosswind polar transport and both revised laws, always with the wrapped covariance. For each complete site use the other 36 complete sites only in the first panel. In a second panel add the 86 actual minima as point measurements at their stated values. Neither the masked site’s total nor its other component enters the likelihood. The location of the partial report is known. Fix each panel’s continuation, inner radius, angular variances, local support and shape prior using the coordinates of the entire panel including this location. Retain all 225,792 prior components, the archived scales, observation errors, covariance kernel, dependence, original catalogue vent and $10^{-9}$ regularization on the observed log reading. The component weights must be recomputed with the target reading absent in every holdout. No hyperparameter can use its withheld value. The panel comparison changes both support and data, so it cannot isolate the effect of observations with support fixed.

Let $Y$ be the would-be log sum at the held site, including preserved-bed and observation scatter. Write $\ell$ for the log of the one revealed component in cm. Given training data, the posterior predictive law before revealing $\ell$ is a mixture of Gaussians with means $\mu_i$, variances $v_i$ and normalized weights $w_i$. Compute it by conditioning on the permanent training subset, if any, followed by explicit Gaussian conditioning on the other 36 complete sums. No observation is sampled. Use the [existing observation laws](../../../benchmarks/wrapped_angular/partial_exposure.py) with the following meanings.

1. A point completion sets the would-be recorded total to $\exp(\ell)$. This deterministic reference is the completion implied by taking the part as the whole. It does not measure the out-of-site prediction error or posterior scatter of a fitted map.
2. A threshold completion conditions on $Y\ge\ell$.
3. Under the uniform and high-fraction assumptions, the observed fraction of the would-be total is independent of $Y$ and has density $\lambda f^{\lambda-1}$ on $0<f<1$, with $\lambda=1$ and 3 respectively.
4. As a nonspatial reference, use the empirical distribution of complete total divided by this same component at the other 36 complete sites. Use each once and keep main and ash separate. The target site is excluded. Use no smoothing, pooled masks, proximity tuning or choice among benchmarks based on outcomes.

For the threshold law take $\lambda=0$. For all three nondeterministic parametric laws the predictive probability of $Y>x$ after revealing the part, for $x\ge\ell$, is

$$
\frac{\sum_i w_i \exp\left\{\lambda(\ell-\mu_i)+\lambda^2v_i/2\right\}
\Phi\left((\mu_i-\lambda v_i-x)/\sqrt{v_i}\right)}
{\sum_i w_i \exp\left\{\lambda(\ell-\mu_i)+\lambda^2v_i/2\right\}
\Phi\left((\mu_i-\lambda v_i-\ell)/\sqrt{v_i}\right)} .
$$

The common log-density factor $\lambda$ for $\lambda>0$ cancels. This ratio uses full joint training likelihoods and one masked reading. It requires no independent-marginal screen, importance correction, multidimensional event sampler or Monte Carlo. Use log-domain sums and expose any numerical failure.

## Scores, interpretation and checks

For each mask separately predict whether total divided by the observed part strictly exceeds 1.25, 2 and 5. Compare the mean of the three Brier losses per site, with equal weight on the 37 sites. Report counts, mean forecast probabilities and mean Brier loss at each ratio separately too. Include 10 and 20 as additional severe-loss thresholds without including them in the primary mean. Score exact ties in source decimal units. Give sitewise paired differences from the threshold reference for all laws. Summarize the number of sites won, tied and lost, and the range of paired mean differences after deleting one scored site at a time. This descriptive range uses fixed predictions. It has no confidence level.

Retain the left and right predictive CDFs at the reported total, distinguishing atoms, and coverage of central 50% and 95% intervals. Use generalized inverse quantiles for the empirical and deterministic references. With continuous laws use the CDF value to test equal-tail coverage. Report each mask, panel and transport separately. The two masked outcomes from a site are dependent. Do not pool them or infer statistical significance by treating the 74 outcomes as independent. Never select a law for real incomplete sections or draw volume conclusions from this diagnostic alone.

Verify an independent direct single-step factorization on the first, middle and last held positions by ascending original ID, in both panels and every transport. Compare the component probabilities, conditional means and variances, and final predictions. Perturb withheld sums while holding coordinates, reporting errors and the revealed part fixed. All fitted weights and forecasts for that held site must remain unchanged. Test decimal ties, a deterministic response, very small threshold probabilities, mixed Gaussian components and agreement with direct positive quadrature on synthetic cases. Verify against the complete-quantity data audit, store the joins and all held predictions, and retain implementation discrepancies and limitations. A new case fit or packet release is outside this experiment.
