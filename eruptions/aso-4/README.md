# Aso-4 caldera-forming eruption

**Eruption age** 86.4 ± 1.1 ka · **Mapped fallout** Primary Aso-4 tephra fallout. [Dating reference](https://doi.org/10.1016/j.jquageo.2019.01.005)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 116 observations · **570.4 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/aso-4-occurrence-review-reported.csv) · [Fitting CSV](../../data/inputs/aso-4-occurrence-review-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/Aso-4/occurrence-review/provenance.json)

[Phase observations](../../data/inputs/aso-4-phases.csv) · [118 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 17 complete, 2 partial, 99 unknown

**Expanded field survey** · [Reported CSV](../../data/inputs/aso-4-expanded-reported.csv) · [Fitting CSV](../../data/inputs/aso-4-expanded-fitting.csv) · [Phase assignments](../../data/audits/Aso-4/occurrence-review/PHASES.md)

[Angular Reach + gap and flank thinning](results/expanded/angular-reach+regional-flanks/README.md) · 118 observations · **570.1 km³** on the [expanded map](results/expanded/angular-reach+regional-flanks/deposit.png) · [Holdouts](results/expanded/angular-reach+regional-flanks/README.md#withheld-field-observations) · [Thickness–area estimates](results/expanded/angular-reach+regional-flanks/volume-methods/volume-methods.csv)

The 118-site survey adds two Jōetsu ceilings and corrects four positions, including Hole 1150A. The 116-site map uses the earlier positions.

The northeastern lobe reaches the Pacific core east of Shatsky Rise, but its 2.5 cm bed lies outside the 2 cm contour. The 1 cm contour contracts from 1,379 to 836 km due south while its northeastern tip remains 3,615 km away. The southern flank still extends far beyond field control. The 95% prediction intervals covered 18 of 25 withheld distal measurements. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Aso-4 caldera-forming eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 116 of 116 accepted records. The largest gap between station bearings spans 104.4° clockwise from 235.2°. It accounts for **36.3 km³ (6.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 96.9 cm 57.9 km from the vent at 186.0° clockwise from north. The nearest accepted site is 47.2 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 89 | 1.405 | 93.8% | 3 | 1.267 |
| Quadrants | 89 | 1.852 | 93.6% | 3 | 1.843 |
| Outer distance band | 25 | 2.466 | 72.0% | 1 | 4.254 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 570.4 | 499.5 | 1012 | 865.6 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 343 and 984 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

ODP Hole 797B in the Yamato Basin contains a 3 cm Aso-4 bed. At Yasuda on the Oga Peninsula, the sea cliff preserves 15 cm of primary, silt-admixed ash, and a nearby bioturbated section supplies a 7 cm upper bound. Marine cores now constrain the measured field from the northern Okinawa Trough to 164.4463° E in the northwest Pacific. Hole 795A supplies a conditional ≤5 cm ceiling at its corrected position, 43.987° N, 138.967° E. [Field audit](../../data/audits/Aso-4/occurrence-review/README.md#hole-795a-position)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 116 | 89 | 3 | 9 | 15 |

[Reported CSV](../../data/inputs/aso-4-occurrence-review-reported.csv) · [Fitting CSV](../../data/inputs/aso-4-occurrence-review-fitting.csv) · [Field audit](../../data/audits/Aso-4/occurrence-review/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aso-4/results/wrapped-angular-covariance/README.md) | **605** | 357–1,094 | 380–3,482 | 1.345 | 92.9% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aso-4/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aso-4/results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Aso-4 caldera-forming eruption. Solid median isopachs for 86.4 ± 1.1 ka at full-deposit, proximal and intermediate scales.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aso-4/results/wrapped-angular-covariance/deposit.png)

The 1 cm outer isopach encloses 116 of 116 modeled records. The 64 cm innermost level encloses the vent and 2 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aso-4/results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aso-4/results/wrapped-angular-covariance/deposit.json)

**Geological review. Defer interpreting the affected feature.** The clipped 32 and 64 cm arcs rely on one northern and two southeastern beds, with no station within 80 km of the vent. The cropped 1–8 cm lines turn east, while the 16–64 cm loops bulge south between isolated southwestern and southeastern cores. Pacific cores support the 1–8 cm extension east of the 16–64 cm loops, but the southernmost 1 cm point lies 1,160 km from the nearest station. Check the southern Pacific margin against independent cores and compare the 1–8 cm arcs after omitting CSH1.

### Direction and field support

The largest gap between station bearings spans 104.4° clockwise from 235.2°. It accounts for **47 km³ (7.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.37e+03 km | 69.0° | 0/85 | 0/3 | 4 | 0 |
| 2 | 2.44e+03 km | 70.5° | 5/74 | 0/3 | 7 | 3 |
| 4 | 1.59e+03 km | 76.5° | 19/47 | 1/1 | 14 | 2 |
| 8 | 911 km | 94.5° | 14/27 | — | 4 | 3 |
| 16 | 542 km | 126.0° | 0/10 | — | 2 | 0 |
| 32 | 346 km | 145.5° | 1/4 | — | 3 | 0 |
| 64 | 195 km | 166.5° | 0/1 | — | 1 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 605 |
| Multi-segment exponential | 545 |
| Power law | 1,169 |
| Weibull | 860 |

The three continuations use 18 shared contour ranks selected using the site-bracket screen. The finite-Earth power law assigns 769 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aso-4/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aso-4/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Aso-4 caldera-forming eruption. Thickness versus square root of area with extrapolations and bulk volumes.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aso-4/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The 2.5 cm Shatsky bed and 32 cm CSH1 bed influence opposite margins of the observed field. Removing either lowers the whole-Earth median integral to 578 or 574 km³, respectively. Yasuda Loc. 1 has 15 cm of preserved ash where the regional field predicts 3.60 cm. At the corrected Hole 795A position the fitted median is 1.61 cm. In the preceding 117-site edition, moving this bound north by 333 km changed the whole-Earth median-map integral from 604.59 to 605.04 km³. The outer contour crosses unsampled sectors, and the near-source thickness remains unresolved. [Field interpretation refits](../../comparisons/wrapped-angular-covariance/aso-occurrences/README.md)

At Wakasa Bay WB6, glassy ash patches occupy part of a sample spanning 6 cm. Retaining WB6 as an occurrence changes the regional median there from 6.61 to 6.50 cm. The 8 cm contour moves 7.4 km toward the vent along that bearing. [Wakasa Bay source audit](../../data/audits/Aso-4/occurrence-review/README.md#wakasa-bay-wb6) · [Matched contour comparisons](../../comparisons/wrapped-angular-covariance/core-reinspection/README.md)

[Site predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aso-4/results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aso-4/results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/aso-4/results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/fce3d34f8b41bc1d48ac0fcd7ed1f74971797b8c/eruptions/aso-4)
