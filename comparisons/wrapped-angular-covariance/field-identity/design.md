# Which spatial variation belongs on a fallout map?

This is a development study of [the archived model](../../../docs/methods/wrapped-angular-covariance.md). It follows a large change on reinspection of Mount St. Helens and spatial discrepancies at La Palma. Do not choose a reading or a model by its agreement with a published volume.

## Evidence frozen before the influence and covariance tests

Use the [original edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4) of the 1980 Mount St. Helens survey and three new fitting tables. Each digest is SHA-256 over the complete CSV. Use the all-site likelihood in [8d94fc05](https://github.com/siyulai21/tephra-fallout-isopachs/commit/8d94fc05). Keep the effective angular support, geometry parameters, priors, kernel lengths, treatment of lower-only reports and thresholds for bounded rows fixed as in that revision. Recalculate survey-dependent quantities from each scenario.

| Case | Rows | Input digest |
|---|---:|---|
| Mount St. Helens, first edition | 180 | 1ef2870a1110a0263d50587f681fba3b5b056bec16fd182a613bf0fbd6a0d445 |
| Mount St. Helens, PP 1250 revision | 206 | abb47e6ee40811288e1a4537c7fdde727841125d92344cb4aac39d83bc4e28ca |
| Tajogaite | 282 | 8a8cecf35cfec06baba2ceb60fc9f4d50d2214a2974dbc24b6c8d74705c48cfe |
| Calbuco | 205 | 2ff3db38a8990ee30e47d4ffaf07261c30d164395f04deae9857fc4d2f75217b |

The following results are already known. In the change from 180 to 206 sites, the integral of the pointwise median fell from 3.820 to 0.580 km³ by Earth quadrature. Retaining only the six graphical intervals among the additions gave 0.654 km³. Replacing the graphical brackets and conservative minima by the corresponding central readings gave 0.585 km³. At the two endpoints of the revision, the posterior weight on a 12 km core changes from about 98% to 3% and on a 48 km core from below 1% to about 83%. The revised primary field misses high proximal accumulations and an eastern secondary maximum. The preserved bed prediction can be much closer at the same places. The new La Palma primary map also underpredicts high proximal readings. Calbuco is a comparison with many intervals and relatively high posterior weight on a small core. All four are development examples.

## Do specific profiles cause the change?

For Mount St. Helens, keep the 180 first-edition points as the common base. Cross inclusion of the 20 minimum readings at their thresholds with all 64 subsets of the six new intervals. Compare each allowed combination of the source scale, noise, local correlation length, harmonic law and transport shape. Include all 225,792 proposals without screening or posterior draws. The effective continuation should be polar for every subset. Check this. Recompute the directional prior from the retained coordinates.

Condition jointly on the base points. For an interval subset the remaining log observations have Gaussian mean $\mu$ and covariance $S$. At the midpoint $a$ of the **log** box of full widths $w_j$ let $g=S^{-1}(\mu-a)$, $V=\prod_j w_j$ and let $f$ be the conditional density. By Jensen on the uniform box and the tangent inequality for the concave log density,

$$
Vf(a)\exp[-\tfrac1{24}\sum_j w_j^2(S^{-1})_{jj}]
\ \le\ P(\text{box})\ \le\
Vf(a)\prod_j\frac{\sinh(g_j w_j/2)}{g_j w_j/2}.
$$

Use the continuous limit at zero and cap the upper bound at one. Retain log likelihoods through aggregation. Test against independent positive quadrature and direct multivariate point likelihoods. Calculate probability bounds for each core scale and local length by bounding the odds against the complement. Attribute the change in log odds of 48 km versus 12 km to the six intervals by the Shapley average over all insertion orders, with and without the minima. Repeating with the full survey's bearing prior held fixed distinguishes changes in the prior from the reading itself. These are influential observations in a model. They do not establish which thickness is correct. Refit the four corners of the two-group comparison plus the original 180 with A1 only and all 206 except A1. A1 is the new innermost observation. Include all six individual interval omissions in the 186-site comparison and check the median map at the vent and at the common readings. Retain numerical failures and changes in extrapolation.

## Can held-out thicknesses distinguish the primary field?

For each mixture component write the centred log field at sites as $F+G+\epsilon$. The wrapped part $F$ has covariance $K$. The local part $G$ has the archived Matérn covariance $J$. The independent measurement and preservation scatter has covariance $D$. Split $G$ into two independent, centred terms with covariances $\lambda J$ and $(1-\lambda)J$, assigning the first to deposited thickness and the rest to local bed effects. For all $\lambda\in[0,1]$ the observed covariance remains $K+J+D$. Thus all observation likelihoods, including bounded events, all posterior weights and all held-out **bed** scores are invariant.

Study $\lambda=0,1/2,1$. Evaluate the latent primary distribution from cross-covariance $K_*+\lambda J_*$ and prior variance $K_{**}+\lambda J_{**}$. Reuse the same posterior and the same latent bounded-event draws at every value of $\lambda$. Check the endpoints against the public regional law and the bed law with independent variance removed component by component. Also check the general identity against a direct joint Gaussian calculation. For every fitted point, give the three primary medians and a paired preserved-bed median. Keep observed full sections, reported minima and intervals separate. Stratify by radius in km with edges 0, 1, 3, 10, 30, 100, 300 and infinity. Summarize paired ratios without pretending in-sample agreement tests deposition physics. Compare the integrated pointwise median on the published whole-Earth quadrature, inspect refinement and report the share beyond the farthest site. A failure to resolve a local peak spatially requires more integration or a qualification. Do not use this experiment as a coherent-draw volume interval.

The experiment deliberately leaves the model's local covariance physically unidentified. A different allocation is a sensitivity, not a new estimate to promote. Independent constraints on the original fall, transport scales, preservation or repeat measurements would be needed to interpret a preference. Keep separate any subsequent model change that *does* alter the observation likelihood.
