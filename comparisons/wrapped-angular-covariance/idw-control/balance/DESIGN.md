# Sensitivity to the choice of forecast population

This is a retrospective analysis of the [local-control comparison](../README.md). Its equal-fold results and individual fold failures, including the three-site Calbuco training set and the two extreme Cordón Caulle quadrants, are known. At Calbuco the paired fold scores imply different arithmetic and geometric rankings between the two weighting rules below. The other catalogue-wide contrasts have yet to be computed. Keep this design and its input signatures fixed before calculating them. None of these tests changes a fit or replaces the original score.

**Question.** How often does the conclusion about a method depend on the decision to forecast a typical survey region, a typical observed bed within each survey, or a typical bed across a pooled collection? Does grouping repeated source systems change the sign? The sampled sites reflect access and preservation. No weighting here approximates uniform geographic area or a future deployment distribution.

## Fixed evidence

Use all successful, paired, measured outcomes in the original 29-survey control study. Retain three signed additional releases as individual case studies. Do not put them into the catalogue mean. Keep the two Mount St. Helens editions distinct. Verify the SHA-256 of each receipt below and the decompressed measured-pair and fold-table hashes in each receipt. Check all archived test counts and the original equal-fold losses before interpreting a new result. Preserve any incomplete design and state its reason.

| Population | Receipt SHA-256 |
|---|---|
| [Historical](../receipt.json) | `bc6ffb6d0543515cd95c0b04bcdcbcfd1fca328be345283523474681fd35e355` |
| [Calbuco](../additional/calbuco-2015-082379dba0d4/receipt.json) | `dcfb239bb73c9d9d7d04e06d0843f6342b81ee6dae0e7dcf358acc86caf7670c` |
| [Revised St. Helens](../additional/mount-st-helens-1980-220e8829c503/receipt.json) | `b17e8af748eef881add3926e3da83063481a051d509639e98e6a44db507145ef` |
| [Tajogaite](../additional/tajogaite-2021-e6b56d96e9bb/receipt.json) | `c8e001a1be7e2038b76a6df3c637c07eae825171c647253115677bfd28d698e0` |

Repeat the [control protocol](../PROTOCOL.md) on its published pairs only. The primary comparison uses absolute natural-log error of predicted bed divided by measurement for wrapped bed and arithmetic inverse-distance predictions with all fitting-policy points. Also show geometric and constant controls. Repeat both neighbour schemes and the constant under the measured-only control training policy. The bed forecast remains the released one. Positive differences mean greater error for the wrapped forecast. Keep geographic, quadrant and distal designs separate. Cases without measured forecasts have no vote, never a zero loss. Retain all numerical flags. Report unscored slots separately from numerically failed slots.

## Weighting and influence

* For each case with $F$ populated folds, each scored fold $j$ with $n_j$ measured targets gets either $1/F$ (region) or $n_j/\sum n_i$ (bed). Within a fold use equal weights. Report both paired differences, changes of sign and the largest ratio of site weights under the region rule. Report the reciprocal sum of squared site weights for this rule. This is a weight concentration diagnostic, **not** a count of independent sites. Equal fold sizes or a single scored fold must give identical scores.
* The primary aggregate gives equal weight to each eligible survey. As sensitivity checks, collapse all Mocho-Choshuenco cases to one equally weighted source system and all Sakurajima cases to one, averaging cases within system first. Keep every other eruption separate. A third, pooled calculation gives all measured forecasts across cases equal weight. Repeat every aggregation after removing each source system in turn. Report the range, systems at both extremes and every sign change. A leave-one-system comparison is an influence measure and supplies no sampling distribution.
* Under the equal-survey rule, also bound the overall difference when each survey can use **any convex mixture** of the two rules. The sharp limits average the smaller endpoint in each case and the larger endpoint in each case. A sign that holds under both common choices can still depend on which surveys favour each target. Where a single common mixture reverses the sign, report the first mixture weight on the bed rule that reaches zero. It has no interpretation as an estimated population preference.
* Recompute all losses directly from the measured pairs and compare an independent aggregation of fold summaries within $10^{-8}$ absolute log units. Treat differences of magnitude at most $10^{-8}$ as numerical ties. Verify the mixture bounds against enumeration on a toy example and the pooled result against a direct average across rows. Keep failures visible. Save case results and all sensitivity contrasts, including comparisons adverse to a method.

These calculations do not identify the right forecast target and cannot resolve primary volume or predict performance on an unseen eruption.
