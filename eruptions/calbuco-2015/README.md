# Calbuco 2015 eruption

**Eruption age** 22–23 April 2015 · **Mapped fallout** Combined airfall from the first two pulses. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2016.02.027)

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 205 | 145 | 0 | 0 | 60 |

The [335 source records](../../data/audits/calbuco-2015/localities.csv) cover field surveys, urban reports, lakes and the volcanic flanks. The vent lies at 72.618° W, 41.330° S. Accepted sites reach from 6.13 to 509.10 km geodesically. All lie within about 121° of bearing. A southwestern occurrence lacks a reliable depth. **A 239° gap leaves the crosswind extent poorly constrained.**

The two field feeds reverse the order of the endpoint columns. Both endpoints of each range enter the likelihood. A separate printed station table swaps latitude and longitude headings. After reconciliation, 22 of its 24 rows repeat stations in the later archive. We keep the 0.2 cm entry at lowercase c1 separately from the 18 cm at uppercase C1. Nine nominal 0.01 cm readings in the Reckziegel series remain trace candidates. In the Van Eaton survey, Cz.19 and Cz.n.a.1 are each **less than 0.01 cm**.

**Source correction pending in the fit.** The counts and scores here describe the released input. [Van Eaton et al., Table S3](https://doi.org/10.1002/2016GL068076) gives limits for eight of its 145 points. The [station comparison](../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/ledger/README.md) also identifies two fitted deposits described as non-primary and a tenfold disagreement at CAL093. [BGS accession 114389](../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources/README.md). Contains data supplied by UKRI.

[Reported and fitting CSV](../../data/inputs/calbuco-2015-two-pulses-observations.csv) · [Field audit](../../data/audits/calbuco-2015/README.md) · [Sources](../../data/sources/calbuco-2015/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Measured geographic score ↓ | [Mean 95% coverage across blocks (measured beds)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **0.593** | 0.372–1.03 | 0.373–3.22 | 1.574 | 93.7% |

Pointwise quantile maps and whole-deposit draws give different summaries. About **57.5%** of the median-map volume lies outside the site hull, including **40.8%** beyond the farthest fitted radius. The [spatial calculation](../../comparisons/survey-extent.md) uses equal-area radii. The model draws condition on the chosen continuation and source decisions.

In [development refits](../../comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/README.md) the median field integrates to 0.59282 km³ by quadrature. Respecting the four upper limits while fitting the four minima at face value reduces it to 0.58575 km³. Adding the two excluded upper limits gives 0.58562 km³. At seven of the eight sites, the middle 50% of the smooth field remains entirely on the wrong side of the reported limit. A small volume change can conceal local disagreement.

Across sites treated as measured, 137 of 145 geographic forecasts cover the recorded value in their nominal 95% intervals. The table weights the four folds equally. The packet's combined geographic score of 1.824 includes the 60 interval events.

[Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median Calbuco thickness at three scales, with the main lobe running northeast](results/wrapped-angular-covariance/deposit.png)

The 1 cm plotting floor encloses just **63 of 205** accepted observations. The 64 cm innermost contour encloses the vent and two sites in one footprint. The map integrates thinner fallout over Earth. See the [observation overview](observations/overview.png) for the more distant Argentine transects. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/calbuco-2015/coverage.csv)

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Calbuco](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.593 |
| Multi-segment exponential | 0.454 |
| Power law | 1.97 |
| Weibull, scale unidentified | 1.97 |

The survey-majority screen retains 32 ranks. The shared mapped core contributes 0.315 km³. **The Weibull fit reaches its power-law limit.** Both tails diverge on an infinite plane. The finite Earth cutoff gives the same result twice, so their agreement supplies no independent check. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

## What happens without the main lobe?

The northeast quadrant contains 141 measurements and all 60 ranges. Holding it out and applying the buffer leaves three points for training, V-627 at 1 cm, R-C6 at 0.20 cm and V-Chile_n.a.9 at 0.08 cm. All 141 median bed forecasts fall below the observed depths, 137 by more than a factor of two. Sixty readings exceed the upper end of the nominal 95% intervals. The other two occupied quadrants test just two measurements apiece. Across the three quadrants together the intervals cover 85 of 145 measurements.

Mean absolute log error in the large fold is **5.17** for the wrapped bed and **1.88** for geometric inverse-distance weighting. Each smaller quadrant favours the wrapped field. The equal-fold comparison and performance at a typical measured location therefore give different rankings. This tests prediction when the main plume is entirely missing from training. It cannot identify the true thickness to the southwest.

[Training and test rows](results/wrapped-angular-covariance/partitions.json) · [Fold comparisons](../../comparisons/wrapped-angular-covariance/idw-control/additional/calbuco-2015-082379dba0d4/fold-scores.csv) · [Control method](../../comparisons/wrapped-angular-covariance/idw-control/README.md) · [Search and remaining gaps](../../data/audits/calbuco-2015/SEARCH_AND_GAPS.md)
