# Aniakchak, 1931 T1

**Eruption age** May 1931 · **Mapped fallout** Opening magmatic fall, unit T1. [Dating reference](https://scholarworks.alaska.edu/uaf_grad_geosci/91)

The median map gives **0.0460 km³ of bulk T1**. Treat this reconstruction as provisional. The model puts a thick bed on a crater wall where the field geologist found no T1. Omitting five uncertain ash correlations more than doubles the integral and rotates the main bearing by 43°. Later fallout, including T2, lies outside this estimate.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 37 | 24 | 6 | 0 | 7 |

Nicholson (2003), Figure 10 and Appendix A, supplies the opening unit. Distances from the reconstructed Main Crater vent span 1.22–15.53 km. Six incomplete beds enter the fit at their reported minima. At station 62 the mapped 1 cm represents a local 0–2 cm range. Even within that locality it cannot bound every thickness. The [field audit](../../data/audits/aniakchak-1931/README.md) explains the three repaired positions.

[Observation atlas and site index](observations/README.md) · [Reported CSV](../../data/inputs/aniakchak-1931-t1-nicholson-2003-reported.csv) · [Fitting CSV](../../data/inputs/aniakchak-1931-t1-nicholson-2003-fitting.csv) · [Evidence checks](../../data/audits/aniakchak-1931/reconstruction/READINGS.md)

## Volumes and geographic prediction

The pointwise quartile maps integrate to 0.0261 and 0.0906 km³. The conditional 95% interval for coherent volume draws is much wider, **0.0255–1.88 km³**. All 820 draws in the upper 2.5% put most of their volume beyond 30 km, nearly twice the farthest station radius. The field evidence cannot establish this tail. Even the median map places 38% of its volume beyond the farthest station.

In geographic holdouts the mean negative log score is 2.289. Equal-block 95% coverage is 94.4% for fitted points, including minima. For the 24 measured beds alone the score is 1.889 and coverage is 92.9%. The six minimum events score 1.172. With the outer ten stations withheld together the model severely underpredicts the eastern cluster at 51–53. The two incomplete sections there each preserve at least 1 cm. The probability of reaching that threshold is under 0.4% at either site.

[Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Field comparisons and tail analysis](../../data/audits/aniakchak-1931/reconstruction/README.md)

In a [separate test on distant sites](../../comparisons/distal-tails/README.md), the exponential changed just one of four predictions for measured beds. At [station 51](../../data/audits/aniakchak-1931/T1.csv) the direct map predicted 0.00175 cm against 2.8 cm in T1. The exponential gave still less. Both methods missed this eastern deposit when the outer sites were withheld.

## Isopachs at three scales

![Median T1 isopachs and sites on the Alaska Peninsula](results/wrapped-angular-covariance/deposit.png)

The 1 cm contour encloses 33 of 37 sites (89.2%), one short of the 90% target at the plotting floor. The 16 cm contour encloses the vent and eight fitted sites in a single footprint. At station 38 the median is 28.5 cm. The wall non-detection challenges extrapolation within the caldera. Its detection limit and preservation history are unknown. [Contour support](results/wrapped-angular-covariance/support.json.gz)

**Geological review. Defer interpreting the affected feature.** The clipped 1–16 cm arcs enclose wall station 38, where no T1 was identified despite a 28.5 cm prediction. Check preservation before inferring absence. The 1–8 cm lines exit north, while the 16 cm loop misses 41–49 cm beds at northeastern stations 42–44. Northern beds support the 1–16 cm trend, but the 1 cm line reaches 27 km north while missing eastern 1 cm minima at 52 and 53. Check preservation and detection limits at station 38 and compare northern reach under the five-site ash omission.

### Direction and field support

The largest gap between station bearings spans 53.1° clockwise from 164.2°. It accounts for **0.00104 km³ (2.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 27.1 km | 0.0° | 1/23 | 2/6 | 1 | 0 |
| 2 | 21.1 km | 0.0° | 1/22 | 0/2 | 0 | 1 |
| 4 | 16.1 km | 358.5° | 0/17 | 0/2 | 3 | 2 |
| 8 | 12 km | 358.5° | 0/13 | — | 7 | 2 |
| 16 | 8.33 km | 357.0° | 5/10 | — | 1 | 1 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk T1 estimates across thinning models](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.0460 |
| Multi-segment exponential | 0.0319 |
| Power law | 0.465 |
| Weibull | 0.0320 |

Only seven ranks from 16 to 5.66 cm pass the survey-majority rule. The power-law tail diverges on an infinite plane. The Earth cutoff makes the calculation finite, with 0.445 km³ beyond the outer fitted rank. Nicholson's estimate of 0.060 ± 0.020 km³ for T1 draws on the same field work. Agreement would provide no independent validation. [Selected contours](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)
