# What does an exposed minimum tell us?

Freeze this development comparison before running any alternative. The [principal convention](../../../docs/methods/reported-minimum-fitting.md), several point fits and the [Mount St. Helens evidence study](../field-identity/design.md) are known. A component depth, an interval of time covered by a collector and a section ending at the exposure limit are different observations. Treating the stated depth as the whole bed can penalize plausible thick deposits. Treating every such observation as a predetermined detection threshold can discard useful magnitude information. Neither assumption follows solely from a greater-than sign.

## Fixed surveys

Use these three development surveys. Their contrasting origins for the lower limits motivated this comparison. There is no claim of a random sample or of external validation. Use every accepted distance and bearing and keep all non-minimum observations fixed. The CSV identities include row order, coordinates, within-row qualifiers and histories of origin. The principal release policy is unchanged.

| Survey | Sites | Minima | SHA-256 of fitting CSV |
|---|---:|---:|---|
| Mount St. Helens 1980 reinspection | 206 | 20 | `abb47e6ee40811288e1a4537c7fdde727841125d92344cb4aac39d83bc4e28ca` |
| Tajogaite 2021 field surveys | 282 | 20 | `8a8cecf35cfec06baba2ceb60fc9f4d50d2214a2974dbc24b6c8d74705c48cfe` |
| Chaitén 2008 revised composite | 328 | 36 | `ac6e93ea0f659bc2581f74319f64a8321573d68b1dd7751a81de01843861d15b` |

Retain the [all-site model and numerics](https://github.com/siyulai21/tephra-fallout-isopachs/tree/5570b366e13399526e18171dbd93b0278c415418) with the accelerated implementation and one BLAS thread throughout. Keep training-defined local support, the same priors and grids, EP selection and Sobol correction settings, coefficient parameterization and two positive whole-Earth integration rules. The comparison changes only the law for a row carrying a positive reported minimum. It uses no separate near-source excess, estimated detection curve, altered scatter grid or imputed missing depth.

## Four interpretations of the same number

Write $Y$ for the modeled complete bed reading in log centimetres, including its scatter, and $\ell$ for the logarithm of the stated minimum.

1. **Point.** Fit the log density of $Y$ at $\ell$, as in the catalogue.
2. **Threshold.** Use the event $Y\ge\ell$ for every minimum. This would be the usual right-censoring likelihood for an externally set limit independent of the reading.
3. **Uniform fraction.** Model the stated depth as $F\exp Y$, where $F$ is uniform on $(0,1)$, independent of the complete bed and of other fractions.
4. **High fraction.** Use the same construction with a $\operatorname{Beta}(3,1)$ fraction. The median fraction is $2^{-1/3}\simeq0.794$.

The latter two are sensitivity models. There are no independently validated fractions. A common fraction law across different sites is a strong, deliberately exposed assumption. In particular, a physically connected phase might have spatially coherent fractions and exposure can be preferential. The analyses condition on the choice to report a minimum. No law here predicts which sites were examined, preserved or reported.

For $F\sim\operatorname{Beta}(\lambda,1)$ the observation density on log depth at $\ell$ conditional on $Y$ is $\lambda\exp[\lambda(\ell-Y)]\,1\{Y\ge\ell\}$. As $\lambda$ increases the fraction concentrates at one. As it decreases to zero the relative likelihood, after dropping the common factor $\lambda$, approaches the threshold case. Do not compare marginal evidences across reporting laws with different units or conditioning.

## Conditioning calculation

For each component first condition on the true point readings. In the remaining vector of jointly Gaussian bed readings let $m,C$ be the conditional mean and covariance, including reporting scatter. Let $t_i$ equal $\lambda$ at a minimum and zero elsewhere. Denote the vector of log limits by $l$. Let $B$ encode all lower and upper limits and intervals. Completing the square gives

$$
\int_B e^{t^\mathsf{T}(l-y)} \phi(y;m,C)\,dy
=\exp\{t^\mathsf{T}(l-m)+t^\mathsf{T}Ct/2\}
 P_{N(m-Ct,C)}(B).
$$

Use the diagonal of $C$ only in the fast marginal screen, as in the baseline. After selection use full $C$, including the regularization of the conditional factor. Shift **all** bounded coordinates by $-Ct$, including upper and interval readings correlated with minima. Include the exponential factor in proposal weights. Generate completed readings from the shifted and bounded joint law using the standard EP proposal and importance correction. Then condition the original, unshifted field on these full readings. At fixed readings the fraction likelihood is constant with respect to the latent field. This last step prevents applying the tilt twice.

## Outcomes and falsification checks

* For each of the twelve full fits record the three integrated pointwise quartiles, vent median, distribution of fitted medians divided by minima, number of medians below minima, diagnostic status and sensitivity to integration refinement. Report primary and preserved-bed predictions separately. Compare ratios of each alternative's median-map integral to the point result. No pointwise band is a joint volume interval.
* Use the released buffered **geographic**, **quadrant** and **distal** partitions generated once per survey before changing likelihoods. Compare held-out measured bed log scores and absolute log median errors over exactly the same observations, excluding original minima and all other bounds from those summaries. Separately report penalties for predicting below a known minimum using the negative log exceedance probability in **every** arm. Report other one-sided and interval log events separately. Average sites within each fold and folds equally within each design and survey. Geographic is primary. Report the other two as stress tests. Show empty or unusable folds, numerically qualified pairs and all finite paired differences. Do not pool surveys or choose a model on the basis of these three cases.
* Keep the existing numerical flags, including screen share, EP residual, correction effective sample size, independent scramble disagreement and map refinement. Screening can exclude correlated high-likelihood components even when the retained *screen* share is close to one. Distinguish stability conditional on the selected posterior from evidence that screening is adequate. Keep failed runs in the record. Check poor effective samples or disagreeing corrections with larger independent correction budgets wherever practicable, separated from the original results.
* Test the one-dimensional fraction likelihood and the correlated lower plus upper case by independent quadrature. Verify exact λ=0 correspondence to the standard bounded solver on the same event input, consistency of prediction with an independent Gaussian conditioning formula, convergence toward a point at large λ in the analytic example, and agreement with the registered point releases. For the latter compare discrete memberships and require absolute differences under $10^{-7}$ on log-scale predictions and scores and relative differences under $10^{-6}$ on integrated maps. Check all training identities and test qualifiers. Withhold interpretation for an unverified arm.
* This is a diagnostic of reconstruction sensitivity and comparable held-out quantities. It cannot identify the true volumes or the missing parts of a deposit. Revisions to the reporting convention would require separate evidence on the reporting processes and generalization.
