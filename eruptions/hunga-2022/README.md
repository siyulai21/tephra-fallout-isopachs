# Hunga Tonga–Hunga Haʻapai

**Eruption age** 15 January 2022 · **Mapped fallout** Airfall · 63 positions including the late Nomuka-iki ash and a provisional western cap. [Dating reference](https://doi.org/10.1007/s00445-024-01744-6)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#hunga-2022/Single) · **3.628 km³** · 63 sections, including 56 complete logs and 7 lower bounds. The segmented exponential beyond 1.41 cm contributes 84.1%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

2 sections supply no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 38 / 51 | 0.145 | 0.145 |
| Spatial blocks · minimum | 4 / 7 | 0.000 | 0.000 |
| Spatial blocks · range | 3 / 4 | 1.130 | 1.065 |
| Spatial blocks · upper | 1 / 1 | 0.431 | 0.431 |
| Outer quarter · measured | 0 / 14 | — | — |
| Outer quarter · range | 0 / 1 | — | — |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#hunga-2022/Survey) · Airfall · 63 positions including the late Nomuka-iki ash and a provisional western cap

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 63 observations · **3.532 km³ of bulk fallout** includes 0.4904 km³ inside the 1.41 cm isopach and 3.042 km³ (86.1%) in the segmented exponential tail. The short-brackets screen retains 3 ranks. The outermost 3 set the initial slope. A single exponential fitted over one doubling gives 2.409 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 3.532 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/hunga-2022-expanded-reported.csv) · [Fitting CSV](../../data/inputs/hunga-2022-expanded-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hunga-2022) · [Field provenance](../../data/audits/hunga-2022/nomuka-provenance.json) · [Field audit and sensitivity](../../data/audits/hunga-2022/PHASES.md)

[Phase observations](../../data/inputs/hunga-2022-phases.csv) · [65 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 56 complete, 9 partial

Provisional. The 2 cm line hugs the main island cluster. The extrapolated 1 cm line encloses 62 of 63 sites and covers a wide ocean area. HT118 measures a late remnant. Its leverage on the short supported band warrants caution. **Limited contour support (short-brackets). More than half of the estimate depends on extrapolation.**

![Hunga Tonga–Hunga Haʻapai at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 62 of 63 accepted records. The largest gap between station bearings spans 147.3° clockwise from 260.1°. It accounts for **0.171 km³ (4.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 3.31 cm at the vent. The nearest accepted site is 57 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 51 | 0.921 | 100.0% | 7 | 0.930 | 1.802 |
| Quadrants | 51 | 2.706 | 100.0% | 7 | 1.479 | 4.493 |
| Outer distance band | 15 | 0.621 | 100.0% | 0 | — | 0.468 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 4.814 | 2.412 | 446.4 | 1.72 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 1.45 and 28.9 km³. The model supplies no joint volume interval. The three alternatives use the **short-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

The median thickness map gives **2.06 km³ of bulk airfall**. Treat this as a provisional reconstruction. All 59 sites lie 57–100 km from the vent and **68% of the volume lies beyond the outermost site**. Counting a patchy dusting on distant roofs as an exact 0.01 cm reading reduces the estimate to 1.12 km³. The [comparison](../../data/audits/hunga-2022/RESULTS.md) shows where the volume changes.

## Principal thickness dataset

| Accepted sites | Measurements | Minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 59 | 51 | 3 | 1 | 4 |

The target combines primary fallout from the 15 January plume across its successive stages. Rain, wind, tsunami scour and uneven shelter may have removed or concentrated ash. The observations cannot resolve all stages separately. We use 58 island locations from [Kelly et al. (2024)](https://doi.org/10.1007/s00445-024-01744-6) and one western seabed location, the surface layer of [Tahi Moana core TM-6](https://doi.org/10.1029/2024GC011629). The western interpretation is uncertain. Using land alone gives 2.14 km³. We exclude precursor activity, tsunami sands and submarine current deposits. The estimate concerns the bulk fall deposit and excludes the rest of the erupted material.

[Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hunga-2022) · [Reported CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/hunga-2022-airfall-reported.csv) · [Fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/hunga-2022-airfall-fitting.csv) · [Field audit and omitted stations](../../data/audits/hunga-2022/README.md)

## Volumes and geographic prediction

The pointwise quartile maps integrate to 1.15 and 4.04 km³. Integrating coherent draws instead gives a median of 2.92 km³ and a **conditional 95% interval of 1.01–15.8 km³**. These assume the adopted evidence and model. Kelly and colleagues inferred 1.8 km³ from ocean colour on 17 January. They describe this as a minimum because coarse particles sink rapidly. Their calibration shares island observations with this fit. They inferred substantial deposition near the vent, where our survey has no depth measurements.

With equal weight per populated geographic block, the mean negative log score is 0.336. For 51 measurements the score is 0.131 and all fall inside nominal 95% preserved-bed intervals. All three minima also fall within the point intervals. Scoring minima separately as exceedances gives 2.086. In particular, the held-out median preserved depth at HT117 on Nomuka-iki is just 0.93 cm against a provisional minimum of 4 cm. Good coverage on the islands offers little assurance offshore.

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hunga-2022/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hunga-2022/results/wrapped-angular-covariance/heldout.csv.gz) · [Evidence challenges](../../data/audits/hunga-2022/RESULTS.md)

![Bulk volume by distance under alternative field interpretations](../../data/audits/hunga-2022/distance.png)

## Isopachs at three scales

![Hunga airfall with two resolved principal contours around the Tonga islands](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hunga-2022/results/wrapped-angular-covariance/deposit.png)

The 1 cm contour encloses about 49,310 km² and all stations. The 2 cm footprint includes 52 stations. The regional maps use generalized shorelines. Use the [interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hunga-2022) to locate the field sections. The three views share the same stations because the entire survey occupies a narrow distance band. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hunga-2022/results/wrapped-angular-covariance/support.json.gz)

**Geological review. Defer interpreting the affected feature.** Only fragments of 1 cm show, and 2 cm clips east while enclosing the conditional 1.5 cm ceiling on Tongatapu. The 2 cm loop passes between Tongatapu and thinner beds on ʻEua, while 1 cm clips east and south with only provisional core TM-6 to the west. The 1–2 cm ovals span a 147° northern sampling gap and 1 cm reaches 164 km east despite a 100 km survey radius. Check seabed records along the eastern and southern 1 cm rim and verify how the Neiafu roof dusting was measured.

### Direction and field support

The largest gap between station bearings spans 147.3° clockwise from 260.1°. It accounts for **0.487 km³ (23.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 170 km | 115.5° | 0/51 | 0/3 | 0 | 0 |
| 2 | 102 km | 114.0° | 0/39 | 0/3 | 6 | 1 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Area curves showing too few consecutive supported contours for the three thinning laws](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hunga-2022/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

The multi-segment exponential, power law and Weibull calculations all lack enough consecutive supported contours. We publish the whole-Earth integral alone and leave those estimates blank. [Contour tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hunga-2022/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Calculation record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hunga-2022/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)
