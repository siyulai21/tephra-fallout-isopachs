# Mount Fuji Hōei eruption

**Eruption age** 16 December 1707 · **Mapped fallout** Opening Plinian fall, Unit A. [Dating reference](https://doi.org/10.1007/s00445-015-0967-2)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 69 observations · **0.2434 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/fuji-1707-unit-a-speedway-reported.csv) · [Fitting CSV](../../data/inputs/fuji-1707-unit-a-speedway-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/fuji-1707/speedway/provenance.json)

[Phase observations](../../data/inputs/fuji-1707-phases.csv) · [140 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 8 complete, 40 partial, 92 unknown

**Expanded field survey** · [Reported CSV](../../data/inputs/fuji-1707-expanded-reported.csv) · [Fitting CSV](../../data/inputs/fuji-1707-expanded-fitting.csv) · [Phase assignments](../../data/audits/fuji-1707/speedway/README.md)

[Angular Reach + gap and flank thinning](results/expanded/angular-reach+regional-flanks/README.md) · 140 observations · **0.3818 km³** on the [expanded map](results/expanded/angular-reach+regional-flanks/deposit.png) · [Holdouts](results/expanded/angular-reach+regional-flanks/README.md#withheld-field-observations) · [Thickness–area estimates](results/expanded/angular-reach+regional-flanks/volume-methods/volume-methods.csv)

The expanded survey combines eight whole sections and 132 minima for Hōei fallout. The map and scores below use the 69 observations of Unit A alone.

The narrow eastern tip is sensitive to grid spacing. The unsampled vent peak is about 211 m, far above any measured Unit A thickness. Treat that peak as unsupported extrapolation. The 50 and 60 cm readings may belong to the later Ho-Ib fall. The phase register flags both. Its Lake Yamanaka cores give no separate A thickness. **The 277.7° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Mount Fuji Hōei eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 65 of 69 accepted records. The largest gap between station bearings spans 277.7° clockwise from 114.7°. It accounts for **0.0761 km³ (31.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 2.11e+04 cm at the vent. The nearest accepted site is 1.87 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 4 (4) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 4 (3) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 69 | 1.131 | 91.2% | 0 | — |
| Quadrants | 69 | 2.117 | 77.5% | 0 | — |
| Outer distance band | 18 | 1.256 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.2434 | 0.1554 | 1.698 | 0.3019 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.148 and 0.425 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 69 | 69 | 0 | 0 | 0 |

Miyaji et al. provide 96 locations in a multilayer survey. The thickness audit checks 1,536 map labels. Only the first pale pumice fall is mapped. The field record at Tokyo-Hongo supports 0.2 cm after unit conversion.

[Reported CSV](../../data/inputs/fuji-1707-unit-a-speedway-reported.csv) · [Fitting CSV](../../data/inputs/fuji-1707-unit-a-speedway-fitting.csv) · [Field audit](../../data/audits/fuji-1707/speedway/README.md) · [Sources](../../data/sources/fuji-1707/README.md) · [Observation atlas and site index](observations/README.md)

**Speedway correction.** At Fuji Speedway (SPEED, HO-A-028), [Miyaji et al. (2011), Table 2, p. 232](../../data/audits/fuji-hoei-revision/nihon-review/README.md) give **3.5 cm** for Unit A. Replacing the rounded 4 cm map label with this measurement raises the median-map integral from 0.24326 to 0.24358 km³ (+0.13%). [Paired refits and source checks](../../data/audits/fuji-1707/speedway/README.md#what-changed-in-the-reconstruction)

Two larger uncertainties remain. The two thickest readings, 60 cm at MK-4 and 50 cm at MK-2, may belong to [later Ho-Ib](../../data/audits/fuji-hoei-revision/opening-candidate/README.md). In [development fits](../../data/audits/fuji-hoei-revision/opening-profiles/README.md#the-same-93-stations-at-five-origins), moving the assumed vent 818 m with the earlier 69-site edition (4 cm at Speedway) raised the median integral from 0.244 to 0.545 km³. Almost all of the increase lay inside the nearest site. With 93 sites the change reversed direction.

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/fuji-1707/results/wrapped-angular-covariance/README.md) | **0.244** | 0.159–0.400 | 0.13–1.21 | 1.255 | 89.8% |

The median and quartile thickness maps integrate over Earth. The conditional interval comes from coherent whole-deposit draws. Geographic folds have equal weight in the table. Across individual held-out measurements, 62 of 69 fall inside their 95% predictive intervals. The 18 distal tests repeat one geographic block, where [inverse-distance controls](../../comparisons/wrapped-angular-covariance/idw-control/README.md) predict better.

The upper endpoint of the standard interval is sensitive to simulation depth. The two editions originally stopped at different draw counts. At [16,384 draws per population](../../data/audits/fuji-1707/speedway/README.md#how-stable-is-the-upper-limit) the upper limits are within 0.001 km³ of one another, much closer than the spread between populations.

[Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/fuji-1707/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/fuji-1707/results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Mount Fuji Hōei eruption at three scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/fuji-1707/results/wrapped-angular-covariance/deposit.png)

The 1 cm outer contour encloses 66 of 69 sites (95.7%). Only MK-4 (row 38), whose layer assignment is disputed, lies inside the vent-connected 64 cm contour. All accepted sites lie east of the source. Most are clustered along the eastern flank and the distal footprint depends on a small number of sections. Westward continuation is unconstrained. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/fuji-1707/results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/fuji-1707/coverage.csv)

**Geological review. Use this feature with caution.** The 1–16 cm arcs leave the east frame and the nested 32–64 cm core has just one site inside 64 cm, disputed MK-4 at 60 cm. The 1–4 cm lines cross the east edge through dense sampling while the 8–64 cm loops crowd together on the unsampled west side. The 8–64 cm core blurs and the 1–4 cm tips look angular, with 1 cm reaching 41 km past Fujisawa and two thinner sites off frame. Check the MK-4 and MK-2 unit assignments and trace the 1 cm crossing between Fujisawa and Ichihara on the saved field.

### Direction and field support

The largest gap between station bearings spans 277.7° clockwise from 114.7°. It accounts for **0.0776 km³ (31.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 104 km | 87.0° | 1/67 | — | 0 | 0 |
| 2 | 62.4 km | 87.0° | 2/59 | — | 1 | 0 |
| 4 | 34.2 km | 87.0° | 4/48 | — | 2 | 0 |
| 8 | 18.4 km | 85.5° | 10/36 | — | 2 | 0 |
| 16 | 8.26 km | 79.5° | 5/14 | — | 0 | 0 |
| 32 | 3.73 km | 73.5° | 5/7 | — | 0 | 0 |
| 64 | 2.4 km | 76.5° | — | — | 1 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Mount Fuji Hōei eruption](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/fuji-1707/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.244 |
| Multi-segment exponential | 0.155 |
| Power law | 2.33 |
| Weibull | 0.230 |

The survey-majority screen retains 14 contour ranks. The power law assigns 2.19 km³ beyond the outer fitted rank. **The power-law tail diverges on an infinite plane.** The finite Earth sets the cutoff. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/fuji-1707/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/fuji-1707/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Unit A is the basal part of Ho-I. Magill et al. (2015), Table 4, give 5.0–8.5 × 10¹⁰ kg for this unit, equivalent to 0.050–0.085 km³ at their assumed 1,000 kg/m³. This reconstruction is larger. Its geographic coverage and extrapolation contribute uncertainty beyond the conditional interval.

## Sensitivity to field decisions

Each refit uses the same wrapped model. The table integrates the median field by independent quadrature. Small differences from the mapped grid integral reflect the two numerical rules. The last column gives the farthest 1 cm crossing sampled every 5 km on bearing 81.7°.

| Survey choice | Sites | Median integral (km³) | Median at HO-A-040 (cm) | 1 cm reach (km) |
|---|---:|---:|---:|---:|
| Accepted sites | 69 | 0.244 | 94.3 | 80 |
| Omit Tokyo-Hongo | 68 | 0.201 | 97.8 | 70 |
| Omit Ichihara | 68 | 0.259 | 94.4 | 85 |
| Omit the thickest exposure | 68 | 0.287 | 118 | 80 |
| Omit SPEED | 68 | 0.243 | 93.7 | 80 |
| Use the 4 cm map label at SPEED | 69 | 0.244 | 94.2 | 80 |

[All sensitivity refits](../../data/audits/fuji-1707/speedway/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/fuji-1707/speedway/localities.csv) · [Omitted site inventory](../../data/audits/fuji-1707/archive-sites.json)
