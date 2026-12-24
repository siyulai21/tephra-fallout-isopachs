# Aniakchak, 1931 T1

**Eruption age** May 1931 · **Mapped fallout** Opening magmatic fall, unit T1. [Dating reference](https://scholarworks.alaska.edu/uaf_grad_geosci/91)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 37 observations · **0.0487 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/aniakchak-1931-t1-nicholson-2003-reported.csv) · [Fitting CSV](../../data/inputs/aniakchak-1931-t1-nicholson-2003-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/aniakchak-1931/provenance.json)

[Phase observations](../../data/inputs/aniakchak-1931-t1-phases.csv) · [58 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 0 complete, 56 partial, 2 unknown

**Expanded field survey** · [Reported CSV](../../data/inputs/aniakchak-1931-t1-expanded-reported.csv) · [Fitting CSV](../../data/inputs/aniakchak-1931-t1-expanded-fitting.csv) · [Transport-trend isopachs](results/expanded-transport-trend.png) · [Phase assignments and holdout results](../../data/audits/aniakchak-1931/PHASES.md)

The northern 1 cm contour extends beyond the surveyed T1 sections. A crater wall where the geologist found no T1 challenges the inferred thick cover inside the caldera. Five uncertain ash correlations make the footprint provisional. The separate T1–T3 survey includes preserved minima and omits the mixed 40 m crater wall. **The 1 cm line encloses only 33/37 records.**

![Aniakchak, 1931 T1 at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 33 of 37 accepted records. The largest gap between station bearings spans 53.1° clockwise from 164.2°. It accounts for **0.00127 km³ (2.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 30.6 cm 3.54 km from the vent at 358.5° clockwise from north. The nearest accepted site is 0.512 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 24 | 1.917 | 92.9% | 6 | 1.122 |
| Quadrants | 24 | 2.660 | 75.0% | 6 | 2.121 |
| Outer distance band | 4 | 1.750 | 75.0% | 5 | 2.388 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.0487 | 0.03169 | 0.4386 | 0.03142 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.0274 and 0.0978 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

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

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aniakchak-1931-t1/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aniakchak-1931-t1/results/wrapped-angular-covariance/heldout.csv.gz) · [Field comparisons and tail analysis](../../data/audits/aniakchak-1931/reconstruction/README.md)

In a [separate test on distant sites](../../comparisons/distal-tails/README.md), the exponential changed just one of four predictions for measured beds. At [station 51](../../data/audits/aniakchak-1931/T1.csv) the direct map predicted 0.00175 cm against 2.8 cm in T1. The exponential gave still less. Both methods missed this eastern deposit when the outer sites were withheld.

## Isopachs at three scales

![Median T1 isopachs and sites on the Alaska Peninsula](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aniakchak-1931-t1/results/wrapped-angular-covariance/deposit.png)

The 1 cm contour encloses 33 of 37 sites (89.2%), one short of the 90% target at the plotting floor. The 16 cm contour encloses the vent and eight fitted sites in a single footprint. At station 38 the median is 28.5 cm. The wall non-detection challenges extrapolation within the caldera. Its detection limit and preservation history are unknown. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aniakchak-1931-t1/results/wrapped-angular-covariance/support.json.gz)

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

![Bulk T1 estimates across thinning models](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aniakchak-1931-t1/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.0460 |
| Multi-segment exponential | 0.0319 |
| Power law | 0.465 |
| Weibull | 0.0320 |

Only seven ranks from 16 to 5.66 cm pass the survey-majority rule. The power-law tail diverges on an infinite plane. The Earth cutoff makes the calculation finite, with 0.445 km³ beyond the outer fitted rank. Nicholson's estimate of 0.060 ± 0.020 km³ for T1 draws on the same field work. Agreement would provide no independent validation. [Selected contours](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aniakchak-1931-t1/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aniakchak-1931-t1/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)
