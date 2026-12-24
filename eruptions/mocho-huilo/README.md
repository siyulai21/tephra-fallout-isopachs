# Mocho-Choshuenco, Huilo eruption

**Eruption age** 8,422–7,982 cal yr BP · **Mapped fallout** Main pumice fall, MC9A. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2015.04.003)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 37 observations · **2.296 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/mocho-huilo-field-sections-reported.csv) · [Fitting CSV](../../data/inputs/mocho-huilo-field-sections-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/mocho-huilo/provenance.json)

[Phase observations](../../data/inputs/mocho-huilo-phases.csv) · [39 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 2 complete, 37 partial

Two eastern MC9A sections record 20 and 25 cm near the end of the survey. A 330 cm bed to the southeast falls outside the 256 cm contour. Sparse southern observations leave the thin margin poorly constrained. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Mocho-Choshuenco, Huilo eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 16 cm outer contour encloses 35 of 37 accepted records. The largest gap between station bearings spans 128.9° clockwise from 132.7°. It accounts for **0.365 km³ (15.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 1.33e+03 cm at the vent. The nearest accepted site is 3.02 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 35 | 0.929 | 94.4% | 0 | — |
| Quadrants | 35 | 1.442 | 100.0% | 0 | — |
| Outer distance band | 10 | 0.639 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 2.296 | 1.622 | 37.29 | 1.704 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 1.49 and 3.77 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 37 | 35 | 0 | 1 | 1 |

The MC9A target is the principal pumice bed. The site audit separates the later scoria and retains the original 5–10 m interval and the <40 cm ceiling. The Liquiñe terrace supplies a 10 cm pumice observation.

[Reported CSV](../../data/inputs/mocho-huilo-field-sections-reported.csv) · [Fitting CSV](../../data/inputs/mocho-huilo-field-sections-fitting.csv) · [Field audit](../../data/audits/mocho-huilo/README.md) · [Sources](../../data/sources/mocho-choshuenco/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-huilo/results/wrapped-angular-covariance/README.md) | **2.19** | 1.45–3.55 | 1.13–13 | 0.978 | 94.4% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 33 of 35 fall inside their 95% predictive intervals.

**Do not interpret the posterior mean as the size of this eruption.** Under the [full model](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-convex-events/README.md), fields exceeding a million km³ account for over 99% of that mean. The [mean](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-huilo/README.md) exceeds 26,121 km³ for the full model and falls below 11.292 km³ for the stored approximation. These extreme extrapolations make the mean unreliable. The table reports the integral of median thickness and a conditional interval from the stored fit. The mean comparison cannot establish the accuracy of either.

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-huilo/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-huilo/results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Mocho-Choshuenco, Huilo eruption at three scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-huilo/results/wrapped-angular-covariance/deposit.png)

The 16 cm outer contour encloses 35 of 37 sites (94.6%). The 512 cm innermost contour encloses the vent and 2 sites in one footprint. Section 130106-05 records 13 cm about 6.7 km west. The 40 cm upper limit at 090406-2 lies about 9 km north, just west of the reference meridian. The shared complex reference point approximates the vent. The volume depends on how the fit connects the high flank to more distant eastern and northern sites. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-huilo/results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/mocho-huilo/coverage.csv)

**Geological review. Use this feature with caution.** The unlabeled 512 cm loop encloses both thick eastern flank sections, but the 256 cm line misses three 300–330 cm beds farther southeast. The 64–128 cm loops follow eastern outcrops, while the 16–32 cm arcs exit east and pass near a measured 13 cm bed west of the vent. All six loops close smoothly, but the southeast tip of the 16 cm contour lies about 29 km from the nearest station. Check the southeast thinning beyond the 90 cm section. Keep the western 13 cm measurement distinct from the northern 40 cm ceiling.

### Direction and field support

The largest gap between station bearings spans 128.9° clockwise from 132.7°. It accounts for **0.356 km³ (16.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 54.7 km | 102.0° | 0/33 | — | 0 | 0 |
| 32 | 40.9 km | 102.0° | 2/22 | — | 1 | 0 |
| 64 | 29.5 km | 103.5° | 0/18 | — | 1 | 0 |
| 128 | 19.8 km | 103.5° | 0/14 | — | 4 | 0 |
| 256 | 11.1 km | 103.5° | 3/4 | — | 0 | 0 |
| 512 | 5.11 km | 102.0° | 0/1 | — | 0 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Mocho-Choshuenco, Huilo eruption](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-huilo/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 2.19 |
| Multi-segment exponential | 1.57 |
| Power law | 33.8 |
| Weibull | 1.7 |

The survey-majority screen retains 6 contour ranks. The power law assigns 32.9 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-huilo/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mocho-huilo/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Rawson et al. (2015), Table 6, estimate 2.2 km³. The two thick high-flank sections appear in both field registers. A mixed Carirriñe horizon has conflicting thicknesses and no phase boundary. Counting it as a ceiling assumes the full target is preserved within the mixed host.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 4 cm crossing sampled every 5 km on bearing 71.7°.

| Survey choice | Sites | Median integral (km³) | Median at SD6-140 (cm) | 4 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 37 | 2.19 | 717 | 70 |
| Omit the high-flank pair | 35 | 1.84 | 154 | 65 |
| Omit type column E | 36 | 2.24 | 715 | 70 |
| Omit Liquiñe | 36 | 2.23 | 716 | 70 |
| Omit the 40 cm ceiling at 090406-2 | 36 | 2.2 | 725 | 70 |
| Assume a complete 3.1 cm host | 38 | 1.88 | 694 | 55 |

[All sensitivity refits](../../data/audits/mocho-huilo/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/mocho-huilo/localities.csv) · [Omitted site inventory](../../data/audits/mocho-huilo/archive-sites.json)
