# Mocho-Choshuenco, Pirehueico eruption

**Eruption age** 11,549–8,828 cal yr BP · **Mapped fallout** Plinian fallout sequence, MC5. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2015.04.003)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#mocho-pirehueico/Single) · **1.52 km³** · 31 sections, including 29 complete logs and 2 lower bounds. The segmented exponential beyond 16 cm contributes 25.0%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 27 / 27 | 0.760 | 0.769 |
| Spatial blocks · minimum | 2 / 2 | 0.495 | 0.495 |
| Spatial blocks · range | 2 / 2 | 1.076 | 1.341 |
| Outer quarter · measured | 7 / 7 | 1.215 | 1.299 |
| Outer quarter · range | 1 / 1 | 0.885 | 2.223 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#mocho-pirehueico/Survey) · Plinian fallout sequence, MC5

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 31 observations · **1.365 km³ of bulk fallout** includes 1.04 km³ inside the 16 cm isopach and 0.3259 km³ (23.9%) in the segmented exponential tail. The quarter-perimeter screen retains 14 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 1.285 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1.365 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/mocho-pirehueico-field-sections-reported.csv) · [Fitting CSV](../../data/inputs/mocho-pirehueico-field-sections-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#mocho-pirehueico) · [Field provenance](../../data/audits/mocho-pirehueico/provenance.json)

[Phase observations](../../data/inputs/mocho-pirehueico-phases.csv) · [31 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 29 complete, 2 partial

The slender eastward plume opens smoothly from the vent without a broad western skirt. The far tip of the 8 cm outline has little support.

![Mocho-Choshuenco, Pirehueico eruption at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 8 cm outer contour encloses 29 of 31 accepted records. The largest gap between station bearings spans 279.2° clockwise from 132.7°. It accounts for **0.0777 km³ (5.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 261 cm at the vent. The nearest accepted site is 10.6 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 27 | 1.336 | 90.6% | 1 | 0.153 | 0.774 |
| Quadrants | 27 | 1.259 | 100.0% | 1 | 0.227 | 0.646 |
| Outer distance band | 7 | 2.006 | 71.4% | 0 | — | 1.315 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 2.634 | 1.294 | 17 | 1.222 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 1.22 and 9.04 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 30 | 26 | 1 | 0 | 3 |

The MC5 audit reconciles 31 workbook entries and 14 further section checks. At type column E the four pumice beds sum to 220 cm. Two possible fall interbeds bring the upper endpoint to 239 cm.

[Reported CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/mocho-pirehueico-pre-column-f-reported.csv) · [Fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/mocho-pirehueico-pre-column-f-fitting.csv) · [Field audit](../../data/audits/mocho-pirehueico/README.md) · [Sources](../../data/sources/mocho-choshuenco/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#mocho-pirehueico)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-pirehueico/results/wrapped-angular-covariance/README.md) | **2.91** | 1.65–6.25 | 1.71–142 | 2.382 | 67.3% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 17 of 26 fall inside their 95% predictive intervals. Reported minima count as points in the fit. The single held-out minimum has a one-sided negative log score of 0.108. The measured-bed score is 2.157.

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-pirehueico/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-pirehueico/results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

**The model has a severe upper-tail problem.** Before screening and sampling, its expected integrated volume exceeds 268,800 km³. Components removed during screening account for at least 175,900 km³ of that expectation. The [joint likelihood audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-tilt/pirehueico.md) traces the failure to model extrapolations in remote, poorly constrained directions. These figures diagnose the model. They cannot be read as estimates of this deposit, or used to infer the error in the median map or the 95% interval above.

## Isopachs at three scales

![Median thickness isopachs of Mocho-Choshuenco, Pirehueico eruption at three scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-pirehueico/results/wrapped-angular-covariance/deposit.png)

The 16 cm outer contour encloses 27 of 30 sites (90.0%). The 128 cm innermost contour encloses the vent and 7 sites in one footprint. All fitted sites lie east of the complex reference point, which approximates the prehistoric vent. The western field depends on extrapolation. The broad volume interval reflects a long upper tail in the conditional draws. Argentine outcrops and the Carirriñe core extend the survey across the Andes. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-pirehueico/results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/mocho-pirehueico-pre-column-f/coverage.csv)

**Geological review. Defer interpreting the affected feature.** The 128 cm loop reaches the eastern pumice sections, but all western turns are extrapolated and the 16–64 cm arcs exit east. The 64 cm loop closes in a gap 35 km east, while the clipped 16–32 cm band contains 6–9 cm readings on its northern side. The 64 cm line misses 75–80 cm beds 50–56 km east, the 16 cm tip reaches 97 km east, and thin LT-1A0 lies off-panel to the north. Recheck the eastern beds at 130207-12 and Cu15-1 against the northern sections before interpreting the smooth eastward taper.

### Direction and field support

The largest gap between station bearings spans 279.2° clockwise from 132.7°. It accounts for **0.331 km³ (11.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 97.4 km | 93.0° | 1/22 | 0/1 | 3 | 1 |
| 32 | 63.8 km | 93.0° | 2/16 | 0/1 | 0 | 0 |
| 64 | 35.2 km | 93.0° | 2/11 | — | 2 | 0 |
| 128 | 18.1 km | 93.0° | 1/6 | — | 1 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Mocho-Choshuenco, Pirehueico eruption](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-pirehueico/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 2.91 |
| Multi-segment exponential | 2.09 |
| Power law | 49 |
| Weibull | 4.06 |

The site-brackets-only screen retains 12 contour ranks. The power law assigns 47.6 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-pirehueico/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-pirehueico/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Rawson et al. (2015), Table 6, estimate 2.0 km³. The logged thicknesses at E conflict with the 145 cm workbook entry. At SD6-107 the longitude repeats the latitude. The appendix suggests a location for the 14 m report far downrange of the published 3 m maximum. That unconfirmed reading appears only in the last sensitivity test.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 4 cm crossing sampled every 5 km on bearing 94.1°.

| Survey choice | Sites | Median integral (km³) | Median at SD6-109 (cm) | 4 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 30 | 2.91 | 160 | 180 |
| Omit type column E | 29 | 2.89 | 149 | 180 |
| Use 145 cm from SD6 | 30 | 2.91 | 146 | 180 |
| Use only the 220 cm minimum | 30 | 2.91 | 159 | 180 |
| Omit both repaired coordinates | 28 | 2.86 | 164 | 175 |
| Omit the Cottet sections | 22 | 1.95 | 172 | 140 |
| Omit the LT-1A0 section | 29 | 2.35 | 157 | 170 |
| Use only a 1.5 cm ceiling at LT-1A0 | 30 | 2.35 | 160 | 165 |
| Add the disputed 14 m reading | 31 | 3.3 | 130 | 190 |

[All sensitivity refits](../../data/audits/mocho-pirehueico/wrapped-sensitivity.csv) · [Locality-by-locality decisions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/mocho-pirehueico-pre-column-f/localities.csv) · [Omitted site inventory](../../data/audits/mocho-pirehueico/archive-sites.json)
