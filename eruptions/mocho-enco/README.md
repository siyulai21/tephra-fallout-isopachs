# Mocho-Choshuenco, Enco eruption

**Eruption age** 1,695–1,465 cal yr BP · **Mapped fallout** Sub-Plinian scoria fall, MC15C. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2015.04.003)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 42 observations · **0.8257 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/mocho-enco-field-sections-reported.csv) · [Fitting CSV](../../data/inputs/mocho-enco-field-sections-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/mocho-enco/provenance.json)

[Phase observations](../../data/inputs/mocho-enco-phases.csv) · [43 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 1 complete, 42 partial

The 8 cm line reaches 53 km at 123° clockwise from north. The western return tightens. The MC15C sections constrain the east-southeast better than the western flank. The vent position is approximate. The archived Wrapped fit produced physically impossible draws and had an unstable volume interval. **The 262.9° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Mocho-Choshuenco, Enco eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 8 cm outer contour encloses 40 of 42 accepted records. The largest gap between station bearings spans 262.9° clockwise from 130.4°. It accounts for **0.338 km³ (40.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 115 cm 0.717 km from the vent at 141.0° clockwise from north. The nearest accepted site is 5.91 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 41 | 1.351 | 86.9% | 1 | 7.180 |
| Quadrants | 41 | 2.165 | 85.0% | 1 | 1.463 |
| Outer distance band | 11 | 1.173 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.8257 | 0.6813 | 9.57 | 0.6489 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.44 and 1.88 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 42 | 41 | 1 | 0 | 0 |

The VEI 5 rating applies to the Enco sequence. This reconstruction isolates MC15C scoria fall. The audit distinguishes later valley fills, erosive contacts, bomb sizes and chemically identified samples.

[Reported CSV](../../data/inputs/mocho-enco-field-sections-reported.csv) · [Fitting CSV](../../data/inputs/mocho-enco-field-sections-fitting.csv) · [Field audit](../../data/audits/mocho-enco/README.md) · [Sources](../../data/sources/mocho-choshuenco/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-enco/results/wrapped-angular-covariance/README.md) | **1.07** | 0.539–2.53 | 0.524–3,095 | 1.366 | 90.0% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 38 of 41 fall inside their 95% predictive intervals. Reported minima count as points in the fit. The single held-out minimum has a one-sided negative log score of 6.856. The measured-bed score is 1.255.

**The conditional volume interval failed the stability checks. Treat its endpoints as unreliable.** The upper endpoint moved 26.2% on the final draw refinement (limit 12%). The largest difference between integration rules was 1.84% (limit 1%). The separate pointwise map integrals passed their checks.

**The model predicts physically impossible fallout far beyond the survey.** Of 131,072 [simulated volumes](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-enco/results/wrapped-angular-covariance/earth-integrals.json), 431 exceed the volume of a sphere with Earth’s surface area. Even giving all 431 the smallest simulated value leaves the 97.5th percentile at about **1,775 km³**. This [sensitivity check](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-tail/README.md#can-the-largest-simulations-explain-the-upper-limit) leaves the published draws intact. The model can fit nearby beds while predicting impossible growth far from the volcano. More draws cannot resolve this extrapolation problem. Most of the median map volume also lies outside the [survey hull](../../comparisons/survey-extent.md). See the [transport comparison plan](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/transport-normalization/design.md) for two experimental alternatives.

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-enco/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-enco/results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Mocho-Choshuenco, Enco eruption at three scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-enco/results/wrapped-angular-covariance/deposit.png)

The 8 cm outer contour encloses 40 of 42 sites (95.2%). The 64 cm innermost contour encloses the vent and 5 sites in one footprint. Twenty-eight of 42 sections lie northeast of the complex reference point. The western sector lacks fitted stations. The exact source within the complex and the thickness removed by currents are uncertain. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-enco/results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/mocho-enco/coverage.csv)

**Geological review. Defer interpreting the affected feature.** The 8–32 cm lines cross the east and south edges and 64 cm excludes two northeast sites reporting 80 cm and a 150 cm minimum. The 32–64 cm loops point toward thick eastern sections, but the clipped 8–16 cm lines extend southeast beyond all 42 stations. All 8–64 cm ovals cross the unsampled west flank and 8 cm reaches 42 km south, 30 km past the southernmost station. Check for MC15C sections 20–45 km southeast and verify the adjacent northeast sections SD6-228 and SD6-230.

### Direction and field support

The largest gap between station bearings spans 262.9° clockwise from 130.4°. It accounts for **0.588 km³ (55.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 56.4 km | 126.0° | 0/36 | 0/1 | 3 | 0 |
| 16 | 42.5 km | 126.0° | 0/23 | 0/1 | 10 | 0 |
| 32 | 30.5 km | 124.5° | 1/12 | 1/1 | 3 | 0 |
| 64 | 19.1 km | 124.5° | 4/8 | 1/1 | 1 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Mocho-Choshuenco, Enco eruption](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-enco/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 1.07 |
| Multi-segment exponential | 0.876 |
| Power law | 11.1 |
| Weibull | 0.846 |

The site-brackets-only screen retains 12 contour ranks. The power law assigns 10.4 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-enco/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-enco/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Rawson et al. (2015), Table 6, separate 0.7 km³ of fall and 1.0 km³ of current deposits. The latter cannot be counted toward the mapped fall. The 19.5 cm total at Carirriñe does not isolate MC15C. The test that uses this total assumes complete local preservation of the target.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 4 cm crossing sampled every 5 km on bearing 113.1°.

| Survey choice | Sites | Median integral (km³) | Median at SD6-215 (cm) | 4 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 42 | 1.07 | 81.9 | 65 |
| Omit the position disputed by a photo | 41 | 1.02 | 81 | 70 |
| Omit the 2.1 m maximum | 41 | 1.11 | 77.5 | 70 |
| Remove rows flagged as lacking chemistry | 9 | 0.913 | 159 | 65 |
| Assume a complete 19.5 cm host | 43 | 1.06 | 82.1 | 65 |

[All sensitivity refits](../../data/audits/mocho-enco/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/mocho-enco/localities.csv) · [Omitted site inventory](../../data/audits/mocho-enco/archive-sites.json)
