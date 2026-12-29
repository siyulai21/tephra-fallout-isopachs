# Does exponential thinning improve forecasts at distant sites?

**Exponential thinning usually made the forecasts worse.** We hid the farthest quarter of each survey and rebuilt the maps. Among the 33 surveys where we could fit both curves, the direct map predicted measured beds better in **22**, the exponential in **three** and the difference was small in **eight**. The exponential often thinned a deposit that was already too thin at the withheld stations.

That distinction matters at [Novarupta](#novarupta-at-the-same-17-beds). On the [complete survey](../novarupta-1912/EXPONENTIAL.md), exponential extrapolation reduces the volume in beds thinner than 1 cm from 6.62 to 2.73 km³, closer to published layer estimates. The withheld sites give little information about the area covered by beds that thin. Both results can be true.

[Survey results](surveys.csv) · [All 1,123 test sites](sites.csv) · [Design](PLAN.md) · [Checks by separate readers](READINGS.md) · [Reproduce the comparison or look up a station](REPLAY.md)

A later [dispersed transport experiment](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) refits the spatial model on these same splits. See the [results by survey](transport.csv) for direct and dispersed forecasts and full-survey volume intervals.

## Changing the curve while keeping the geography

A volume calculation by itself cannot tell us how much ash fell at a village. We kept the shapes of the direct map’s contours and changed the thickness assigned to each. For a site with mapped thickness $t$, measure the entire area $A(t)$ in km² with at least that much fallout. Keep the map down to the thinnest eligible contour $t_*$. For thinner sites, follow the last fitted exponential slope $k$ on the log-thickness plot against square root of area.

$$
T_{\rm exp}=t_*\exp\left[-k\left(\sqrt{A(t)}-\sqrt{A(t_*)}\right)\right].
$$

This preserves the ordering of sites, including separate lobes. It gives the [intended integral under a condition on tied ranks](CHECKS.md). Other spatial arrangements could give the same volume. This tests one spatial interpretation of the repository’s [multi-segment exponential](../../docs/methods/wrapped-volume.md).

We used the [35 named targets](https://github.com/siyulai21/tephra-fallout-isopachs/blob/24e9d95317c3ce30685e9559d4566783a4ee9435/comparisons/principal-volumes.csv) and existing distance splits at `24e9d953`. Some targets cover a single unit. All fitting, contour selection and area calculations used only training data. We scored **map medians** against field records. The [released predictive scores](../field-validation.csv) include local observation variation and serve a different purpose.

## Results across surveys

![Direct and exponential errors in 35 surveys. The largest increase is for An-ei. Toba, Mount St. Helens and Kikai–Akahoya A improve by more than 0.05.](surveys.png)

Error is $|\ln(\text{prediction}/\text{measurement})|$. A change above zero favours the direct map. We specified 0.05 as a practical margin, about 5% in the geometric mean error factor.

| Weighting or selection | Measurements | Direct error | Exponential error | Change |
|---|---:|---:|---:|---:|
| Each survey equally | 823 | 1.128 | 2.450 | +1.322 |
| Each measurement equally | 823 | 1.182 | 2.401 | +1.220 |
| Each measurement below the training anchor | 690 | 1.277 | 2.732 | +1.455 |
| Both forecasts below 1 cm, exploratory, each measurement | 310 | 1.962 | 5.002 | +3.041 |

Differences use unrounded errors. The first row corresponds to geometric mean error factors of **3.09 and 11.59**. The median survey change is much smaller at **+0.206**. Ignoring the margin, 27 surveys favour the direct map and six the exponential. Dropping any single survey gives a mean change between +0.675 and +1.369. The [four far-reaching An-ei accounts](ANEI.md) explain much of the size of the difference. Omitting those four alone from scoring gives +0.666.

* The direct map undershot 568 measurements and the exponential 601. Mean signed log errors were −0.774 and −2.052. Of the 690 predictions below the anchor, 459 got worse and 231 better. The other 133 stayed fixed. Weighting the 33 surveys equally below their anchors gives +1.509.
* **Three exceptions matter.** At [Mount St. Helens](../../eruptions/mount-st-helens-1980/README.md) the exponential raised all 52 predictions and improved 50. Errors remained large at 3.629 and 3.461. The reduced map gives 0.3950 km³ direct and 0.3974 exponential, reversing the full survey’s volume ordering. At Kikai–Akahoya A, 30 of 34 changed predictions improved. At Youngest Toba Tuff, three improved and three worsened, with one unchanged.
* At [B-Tm](../../eruptions/b-tm/README.md), the lone reversal for thin volume on complete surveys, only four of 22 predictions changed. The mean change of −0.000192 can [reverse with one deletion](READINGS.md#two-reconstructed-surveys). At [Aniakchak T1](../../eruptions/aniakchak-1931-t1/README.md) just one station accounts for the increase of 1.367.

## What do the field records resolve?

The [archived splits](READINGS.md#membership-and-observation-type) divide 4,442 accepted records into 3,294 for training, 25 exclusions and 1,123 tests. Among the latter, 848 are classified as measurements. These include conversions and seven Tambora records awaiting a source audit. The training contours passed the majority-perimeter screen in 26 surveys. Their equal-survey change alone is +1.612. Seven used site brackets alone. Hunga and Sakurajima Satsuma supported no eligible training curve. We retain their direct results and omit their 14 and 11 measurements respectively from paired scores.

We evaluated the [remaining constraints](CHECKS.md#additional-descriptive-check-at-1-cm) separately. Of those with both estimates, the direct and exponential point predictions met respectively **10 and 8 of 50 minima**, **26 and 21 of 114 ranges**, and **93 and 94 of 106 upper limits**. A point prediction meeting a bound gives no exceedance probability.

**Exploratory 1 cm check.** The predicted footprints disagreed at 45 measured sites across 13 surveys. In every case the direct map predicted at least 1 cm and the exponential less. **39 reached 1 cm**, including 11 at Shikotsu. Six fell short. A further four minima and four ranges established inclusion and five upper limits left it unresolved. Both forecasts put 310 measured sites below 1 cm, yet **129 actually reached it**. Even agreement on the side of a contour can miss substantial fallout.

## Novarupta at the same 17 beds

When all 18 distant records were withheld, the direct map underestimated 16 of the 17 measurements. The exponential increased error at **all 17**. The last slope started at 6.73 cm and decayed at 0.01290 per km of square root of area. In the complete survey it starts at 2 cm and decays at 0.00524 per km.

![Ratios of predicted to measured thickness at the 17 Novarupta stations. The two estimates diverge most at distant sites when all outer neighbours are withheld.](novarupta.png)

We then [asked what happens](GEOGRAPHY.md) if we withhold one geographic block at a time, keeping other distant stations available. The same 17 beds receive one forecast each per method. Final rates range from 0.00568 to 0.00685 per km. Five predictions worsened under the exponential, four improved and eight stayed fixed.

| Training design | Direct error | Exponential error | Change | Seldovia predictions in cm, direct and exponential |
|---|---:|---:|---:|---:|
| All distant stations withheld | 1.151 | 2.099 | +0.947 | 1.309 and 0.627 |
| One geographic block withheld | 0.811 | 0.906 | +0.095 | 2.127 and 2.015 |

[Block results](geographic.csv) · [Matched sites](geographic-sites.csv) · [Field reports and sources](../../data/audits/novarupta-1912/localities.csv)

The first pair misses Seldovia’s 1.905 cm minimum for June 9. Both geographic predictions clear it. Across blocks 0–3 the measured error changes are −0.029, +0.058, +0.049 and +0.256 for groups of 1, 3, 9 and 4 beds. **Only Katalla** has a measurement below 1 cm, an approximate eyewitness estimate of 0.635 cm at 644 km (Martin 1913, p. 158). Excluding it from scoring after inspection reduces the geographic change to +0.031 and the distal one to +0.753. Both the distance and direction of available neighbours change between designs.

## Decision and limits

**Adopt the field diagnostic. Retain both volume calculations.** These are development results on previously examined surveys. The geographic and 1 cm comparisons followed early results. All 39 training fits passed their numerical diagnostics. Native log medians matched the archive within $10^{-10}$. Using native site predictions changed any survey contrast by less than 0.0037 and doubling angular quadrature by less than 0.000062. Neither reversed a sign. We found no thin constant cells or unresolved site ranks. [Numerical agreement has limits](READINGS.md#informed-critique-of-the-computation).

The sampled places miss offshore and crosswind areas. A [counterexample](CHECKS.md#a-survey-can-favour-the-worse-volume) shows how every visited site can favour the worse volume. Defer changing the estimator, published maps or intervals. Seek a new survey with planned transects across and along the plume, documented absences and detection limits, and complete sections across the thin transition. Test its cumulative beds and spatial coverage separately before choosing a continuation.
