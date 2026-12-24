# Cordón Caulle 2011 eruption

**Eruption age** 4–5 June 2011 · **Mapped fallout** Unit I pumice and ash fallout (layers A–F). [Dating reference](https://doi.org/10.1007/s00445-014-0898-3)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 76 observations · **0.5242 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/cordon-caulle-2011-unit-i-reported.csv) · [Fitting CSV](../../data/inputs/cordon-caulle-2011-unit-i-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/cordon-caulle-2011/provenance.json)

[Phase observations](../../data/inputs/cordon-caulle-2011-phases.csv) · [86 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 4 complete, 2 partial, 80 unknown

**Expanded field survey** · [Reported CSV](../../data/inputs/cordon-caulle-2011-expanded-reported.csv) · [Fitting CSV](../../data/inputs/cordon-caulle-2011-expanded-fitting.csv) · [Transport-trend isopachs](results/expanded-transport-trend.png) · [Phase assignments and holdout results](../../data/audits/cordon-caulle-2011/README.md)

Unit I thins southeastward to 0.6 cm at Ingeniero Jacobacci. The 95% prediction intervals covered 10 of 18 withheld distal measurements. Nineteen reported zeros lack detection limits and cannot locate the edge of the deposit. The northern return tightens near the vent. The narrow distal tip remains sensitive to the thin beds. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 59/76 records.**

![Cordón Caulle 2011 eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 59 of 76 accepted records. The largest gap between station bearings spans 167.7° clockwise from 158.3°. It accounts for **0.00996 km³ (1.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 137 cm at the vent. The nearest accepted site is 3.29 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 3 (3) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 75 | 1.562 | 83.6% | 1 | 7.263 |
| Quadrants | 75 | 4.872 | 50.0% | 1 | 3.107 |
| Outer distance band | 18 | 3.168 | 55.6% | 1 | 7.398 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.5242 | 0.2947 | 0.6963 | 0.6963 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.336 and 0.937 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 76 | 75 | 1 | 0 | 0 |

The 96 surveyed sections include 75 positive whole-unit thicknesses and a 3 cm minimum from a partial section. Nineteen zeros and one blank total have no quantified local detection threshold. [Reported CSV](../../data/inputs/cordon-caulle-2011-unit-i-reported.csv) · [Fitting CSV](../../data/inputs/cordon-caulle-2011-unit-i-fitting.csv) · [Field audit](../../data/audits/cordon-caulle-2011/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/README.md) | **0.632** | 0.391–1.17 | 0.355–4.88 | 1.672 | 84.2% |

The median and quartile thickness maps integrate over Earth. The conditional volume interval comes from coherent whole-deposit draws. Geographic holdouts are spatial blocks. Across individual held-out measurements, 64 of 75 fall inside their 95% predictive intervals. The 1 reported minimum has a geographic one-sided negative log score of 9.189. [Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/heldout.csv.gz) · [Field-validation scores](../../comparisons/field-validation.csv)

## Isopachs at three scales

![Median thickness isopachs of Cordón Caulle 2011 eruption at three scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/deposit.png)

The 1 cm outer contour encloses 59 of 76 sites (77.6%). The 32 cm innermost contour encloses the vent and 2 sites in the same footprint. Seventy of 76 sections lie east or southeast of the source. The 1 cm display floor leaves some sub-centimetre sites outside the outer contour. The upwind outline has little field support. The full-deposit contour view contains 74 sites. The observation atlas locates all 76. [Contour support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/cordon-caulle-2011/coverage.csv)

**Geological review. Use this feature with caution.** The 1–16 cm arcs turn tightly around northwestern stations, while the southeastern 32 cm loop encloses 55 and 86 cm beds but misses a 38 cm bed. The 1–2 cm lines exit southeast, and the closed 4–32 cm loops place several 20–28 cm beds between 8 and 16 cm. The 1–32 cm plume follows southeastern stations, but the 1 cm tip lies about 33 km beyond them and the 2 cm loop misses PC-038’s 3 cm minimum. Check the 16–32 cm crossings along the southeastern transect and the unresolved zero entries near PC-GPS157.

### Direction and field support

The largest gap between station bearings spans 167.7° clockwise from 158.3°. It accounts for **0.0107 km³ (1.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 143 km | 124.5° | 7/62 | 0/1 | 3 | 0 |
| 2 | 88.3 km | 126.0° | 2/41 | 1/1 | 6 | 0 |
| 4 | 61 km | 127.5° | 0/34 | — | 5 | 0 |
| 8 | 43.7 km | 129.0° | 1/19 | — | 2 | 0 |
| 16 | 31.3 km | 130.5° | 9/17 | — | 0 | 0 |
| 32 | 21.6 km | 130.5° | 3/5 | — | 0 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

![Bulk airfall volume alternatives for Cordón Caulle 2011 eruption](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 0.632 |
| Multi-segment exponential | 0.29 |
| Power law | 0.711 |
| Weibull | 0.711 |

The principal survey-majority screen retains 17 contour ranks. The power law assigns 0.49 km³ beyond the outer fitted rank. Its fitted infinite-plane tail is finite. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/cordon-caulle-2011/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Pistolesi et al. obtained 0.44–0.88 km³ for A–F using alternative thinning fits and reported a mean of 0.75 km³. Later eruptive units have separate volumes. [Field study](https://doi.org/10.1007/s00445-014-0898-3)

## Sensitivity to field decisions

Removing the 6 mm Ingeniero Jacobacci deposit lowers the median to 0.479 km³. Removing the 86 cm Río Gol Gol section gives 0.584 km³. Removing the two stations with negative subtotals in the original Word table gives 0.642 km³. The survey’s individual UTM zones and the 2011 vent position are essential to the map. [All sensitivity refits](../../data/audits/cordon-caulle-2011/wrapped-sensitivity.csv) · [Locality-by-locality decisions](../../data/audits/cordon-caulle-2011/localities.csv)
