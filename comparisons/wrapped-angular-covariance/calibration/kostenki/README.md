# Averaging at one location cannot explain the Kostenki 14 discrepancy

[Study design](PLAN.md) · [Bound derivation](AVERAGES.md) · [Source check](SOURCES.md) · [Reproduce](REPLAY.md) · [Campanian report types](../campanian/) · [Different section locations](spacing/) · [Before screening](unscreened/) · [A different training fraction](../component-fraction/)

The historical catalogue gives **1.4 cm** for an excavation mean at Kostenki 14 in western Russia. This value exceeded the model's 97.5th percentile for one preserved bed. Could the difference between a single section and a mean explain that miss?

**No, under the same fitted model and a common location.** The chance of reaching or exceeding 1.4 cm is at most **2.3010%** for a weighted arithmetic mean of any finite number of co-located sections under the assumptions below. The limit stays below 2.5% even at 1.35 cm. The result leaves open how the sections were measured, how far apart they were and whether the ash was reworked.

![The upper ends of three averaging ranges all lie below the 2.5 percent cutoff. At 1.4 cm only the Jensen upper bound resolves the high miss.](averages.png)

## Why the number of sections is insufficient

Nearby beds share the same uncertain regional field. At a common location they also share the model's spatially correlated local variation. Even an infinite number of independent residuals would leave uncertainty about both. We kept those effects and the same posterior component common across sections. We allowed any dependence between their residuals, subject to the individual conditional lognormal bed laws and fixed averaging weights. The two marker series in the chart compare one bed with the limit under conditional independence and equal weights. They are examples within a wider class.

| Threshold | One bed | Many independent residuals, limiting mean | All allowed arithmetic means |
|---|---:|---:|---:|
| 1.35 cm | 1.2293% | 1.1701% | 0.4798%–2.4069% |
| **1.40 cm** | **1.1712%** | **1.1109%** | **0.4533%–2.3010%** |
| 1.45 cm | 1.1174% | 1.0563% | 0.4290%–2.2025% |

The first two probabilities concern exceeding the threshold. For the final column the lower endpoint bounds the probability of strictly exceeding it and the upper endpoint bounds the probability of reaching it, **including ties**. Values there are rounded outward. The endpoints describe mathematical limits over mechanisms and numerical allowances. They are not confidence limits for the excavation. [Probability table](survival.csv)

The readings at 1.35 and 1.45 cm test a hypothetical rounding convention. If the printed value had been rounded to the nearest tenth, the unrounded mean would lie between them. Any forecast that rounded to at least 1.4 cm would have to reach at least 1.35 cm. The same high-miss conclusion would therefore hold under that convention, even without knowing how ties were rounded.

## What makes the upper bound informative?

At 1.4 cm a single Markov bound from the expected thickness gives **7.734%**. Applying it within each fitted component gives **7.697%**. Conditioning additionally on the common field gives **6.181%**. These upper limits alone leave the 2.5% question open.

Jensen's inequality bounds the expected amount by which the average exceeds a chosen lower cutoff in terms of the individual sections. Choosing that cutoff conditionally on the shared field gives a much smaller probability bound. The analogous argument for shortfalls gives the lower limit. The upper limit is less than one third of the global Markov bound at all three thresholds. At 1.4 cm the decrease is at least 5.43 percentage points. These limits can be approached in the mathematical model by varying count and dependence. There is no evidence that the excavation attained either limiting mechanism.

The calculation integrates over [8,192 fitted components](sections.npz), including repeated labels. Two ordered sums on 8,192 cells enclosed the upper extreme at 1.4 cm between 2.2888% and 2.3010% after allowances. [All 12 independent quadrature checks](controls.csv) fell within their component brackets. The largest discrepancy in log means between separate covariance calculations was below $4\times10^{-13}$ and in shared variances below $4.1\times10^{-14}$. The chosen $10^{-9}$ probability sensitivity covers the observed numerical differences. Other floating-point error, the fitted mixture approximation and model error remain distinct. [Grid results](grids.csv) · [Fit checks](fit.json)

## Which reports belong in a single-bed check?

This site was selected **after seeing its miss**. The earlier Campanian audit already classified it as a mean. We kept the original scores for predictions of recorded catalogue values. A check specifically about individual beds should exclude this known aggregate and separate reports whose support is unknown. An exact predictive score for a section mean needs a recording mechanism or a specified model for it. It cannot be obtained by choosing one favorable probability from the interval above.

| Distal Campanian reports | Reports | Above interval | Below interval | Covered |
|---|---:|---:|---:|---:|
| All historical point reports | 21 | 20 | 0 | 1 |
| Omitting only Kostenki 14 | 20 | 19 | 0 | 1 |
| Named land reports | 2 | 2 | 0 | 0 |
| Named land reports omitting Kostenki 14 | 1 | 1 | 0 | 0 |
| Individual beds under the earlier audit, land and marine | 2 | 1 | 0 | 1 |

Eighteen of the 20 remaining reports after omitting the mean are anonymous compiler entries. Their recording methods are unverified. The one individually logged land bed is the [Borshchevo 5 wall](../borshchevo/), which shares a fold and a publication with Kostenki 14. The covered individual bed is from a Black Sea core. [All eight population checks](populations.csv)

The [source review](SOURCES.md) identified a published warning about possible redeposition in the Kostenki 14 sequence. The specific sections contributing to the reported mean remain unidentified. Describing this measurement as a high miss does not establish a miss for primary fallout, identify transport as its cause or demonstrate an error in erupted volume.
