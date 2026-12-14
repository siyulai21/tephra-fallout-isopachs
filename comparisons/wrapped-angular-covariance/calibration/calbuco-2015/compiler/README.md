# How Calbuco validation depends on the withheld thickness

At the 50% split **21 of the 102 validation stations** provide a direct example. Changing just that station's reported thickness by a factor of two leaves it in validation and forces the training set to change for at least one of the two directions. This follows from the selection rule in the [v2.0 archive](https://doi.org/10.5281/zenodo.7877915) for [Mingari et al. (2023)](https://doi.org/10.5194/gmd-16-3459-2023). All coordinates stay fixed. The claim survives every ordering of ties and both numerical tolerances in our [registered design](PLAN.md).

The study's supplement describes a split intended to reduce correlation and acknowledges correlation can persist. We find a particular dependence on the outcome used to evaluate the forecast. A withheld thickness can affect which other observations are assimilated, even though the assimilation step excludes that station. The authors also use full-survey clusters to estimate observation errors. These facts limit interpretation as a test at a new site of unknown thickness. They do not establish how much the forecasts changed, the sign of any accuracy effect, or a different ranking of methods.

[Source and replay notes](REPLAY.md) · [All 22 primary examples](primary.csv) · [All split summaries](summary.csv) · [Numerical checks](checks.json)

## Registered comparison

We used the two original feeds in [v1.0](https://doi.org/10.5281/zenodo.7259531), checked byte for byte against v2.0, and followed **v2.0's four exclusions and midpoint rule**. These 204 records differ from the repository's [205-observation edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/479240bc6a9e87ee67720184470edac6363d5cc6/data/audits/calbuco-2015). No new interpretation of a measurement entered this test.

For station $i$ the initial score is its largest affinity to another record. Affinity increases with both proximity and agreement in thickness. The algorithm moves the most isolated remaining station into assimilation, then recalculates the remaining scores. Symmetry makes the initial scores decisive across strict gaps. Any edge attaining a high score connects two high-scoring stations, so it persists until the lower group is exhausted. Tied ranks can be ambiguous. We only count changes that are forced across those ambiguities, with an additional $10^{-9}$ allowance on each affinity.

### At 50% assimilation

All 204 original memberships are determined. Each of the 204 records was changed alone, once to half and once to twice its midpoint. The 102 original validation stations therefore provide 204 comparisons in the first two columns below.

| Change | Stays in validation | Moves to training | Stays in validation **and** changes training |
| --- | ---: | ---: | ---: |
| Half | 51 | 51 | 8 |
| Double | 55 | 47 | 14 |
| Both directions counted separately | 106 | 98 | 22 |

Of those 22 examples, 19 replace one training observation and three replace two. `V-630` contributes in both directions. In seven examples the number changing is known although two individual assignments remain open. Among the other 84 changes retaining a validation target, 83 leave the entire assignment fixed. Doubling `V-Chile_n.a.3` leaves zero or two changed memberships possible under the bounds. Of the 204 comparisons starting from a training station, 29 force it into validation. Removing thickness from the affinity altogether changes exactly **52 memberships**, or 26 replacements.

### Other percentages and fixed values

* At 60% assimilation, the example split in the paper's Figures 6–7, the code assigns 122 observations to training and 82 to validation. Halving or doubling gives 21 examples across 20 validation stations. The position-only assignment differs at 38 stations.
* From 5% to 95% in 5-point increments, the 408 half/double scenarios give 7,752 comparisons. There are 361 examples across 86 distinct validation stations and 109 station-direction pairs. The criterion is met at 18 of 19 percentages. At 95% these perturbations do not resolve a positive example. In 1,354 comparisons the target moves from validation to training.
* Replacing one midpoint with 0.1 or 58 cm gives another 7,752 comparisons. There are 179 examples at 60 stations across 11 percentages. At 50% seven examples involve seven stations. The target moves from validation to training in 2,586 comparisons across all percentages, including 164 at 50%. The broad substitutions test the selection rule without assigning a distribution of field errors.
* The position-only rule differs at every percentage. The strongest separation by count is exactly 58 changed memberships at 45%. Six percentages leave two original assignments open. All membership and count summaries agree at $10^{-12}$ and $10^{-9}$. Repeated cutoffs are nested and the sensitivity cases reuse stations. None of these counts estimates a frequency for a new eruption.

## What the 50% split selects

The following illustration was chosen after inspection of the registered results. Initial scores at ranks 102 and 103 are 0.99252578947 and 0.99268831289. The gap is much larger than the numerical allowance. Every original validation station has another validation station attaining an affinity of at least $0.99268831289-10^{-9}$ to displayed precision. Indeed a partner above the gap must itself be above the gap. Substitution in the [affinity formula](PLAN.md) bounds **both** the spherical separation by 9.09 km and the larger-to-smaller ratio of the two floored midpoints by 1.322. The rule favours redundant observations within the validation subset. A very close pair with different thicknesses can still straddle the split.

The two feeds report `V-Cz.7` and `R-C30` about 13 m apart on this sphere. Their midpoints are 2.5 and 1.3 cm. The table gives initial rank intervals, with ranks through 102 assigned to training. Each change doubles one validation reading and leaves it in validation.

| Perturbation | V-Cz.7 | V-CAL059 | R-C30 |
| --- | ---: | ---: | ---: |
| None | 44–45 | 119–120 | 119–120 |
| V-CAL059 from 1.5 to 3 cm | 112–113 | 112–113 | 59 |
| R-C30 from 1.3 to 2.6 cm | 189–190 | 80 | 189–190 |

In both examples `V-Cz.7` leaves training. Which observation enters depends on the changed value. Proximity alone cannot establish whether the nearby records sample the same bed.

## A second path through error estimates

The [cluster argument](PLAN.md) needs one fixed clustering with at most nine nonempty groups. Of 19 nonempty proper nested training sets generated by preprocessing, at least 11 must split a cluster. The downstream analysis drivers begin at 10%, so the corresponding lower bound across **their 18** nonempty validation sets is ten. The same cluster can be split many times. No particular percentage is guaranteed by this argument.

For example, keep one cluster of three readings at 1, 1 and 1 cm, one of which is held out. Doubling that held-out value raises the mean from 1 to 4/3 cm. The absolute error changes from the 0.3 cm fallback to $1/\sqrt{3}$ cm, and the relative error from 0.3 to $\sqrt{3}/4$. Both become available to the methods using that cluster's training records. This is a synthetic calculation holding cluster membership fixed. In actual reruns the clustering itself can change. Sharing a cluster alone does not imply that either the forecast or its score must change.

For a test of prediction at unsampled sites, choose exclusions, blocks and buffers before seeing the target responses, learn the uncertainty model on the training data, and specify a held-out scoring rule independently of any full-survey cluster estimates. Preserve a separate evaluation of interpolation within the sampled network when that is the scientific aim.
