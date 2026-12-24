# Changbaishan (Paektu) Millennium Eruption

**Eruption age** 946 CE · **Mapped fallout** Combined airfall from both phases (B-Tm). [Dating reference](https://doi.org/10.1016/j.quascirev.2016.12.024)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 150 observations · **38.77 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/b-tm-two-phase-reported.csv) · [Fitting CSV](../../data/inputs/b-tm-two-phase-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/B-Tm/two-phase/provenance.json)

[Phase observations](../../data/inputs/b-tm-phases.csv) · [152 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 39 complete, 34 partial, 79 unknown

**Expanded field survey** · [Reported CSV](../../data/inputs/b-tm-expanded-reported.csv) · [Fitting CSV](../../data/inputs/b-tm-expanded-fitting.csv) · [Phase assignments](../../data/audits/B-Tm/two-phase/README.md)

[Angular Reach + gap and flank thinning](results/expanded/angular-reach+regional-flanks/README.md) · 152 observations · **41.6 km³** on the [expanded map](results/expanded/angular-reach+regional-flanks/deposit.png) · [Holdouts](results/expanded/angular-reach+regional-flanks/README.md#withheld-field-observations) · [Thickness–area estimates](results/expanded/angular-reach+regional-flanks/volume-methods/volume-methods.csv)

The 152-site survey adds Morikawa 3 and 4 and the Atosanupuri borehole. It corrects section V and five Japanese positions, identifies the Nakanogawa hand core and counts Tashirotai once. The map and scores below use the original 150 sites.

The 1 cm lobe extends east well beyond the farthest station at Pashikurunuma, where only 0.5 cm survives. Flank thinning narrows the western return of the contours. Both phases contribute to the mapped fall. The two rim minima of 12 and 15 m exceed the mapped peak. This map retains the schematic position of section V. The phase table uses stop 102, 1.79 km east-northeast, and adds two Morikawa excavations. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Changbaishan (Paektu) Millennium Eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 139 of 150 accepted records. The largest gap between station bearings spans 113.4° clockwise from 171.5°. It accounts for **0.178 km³ (0.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 937 cm 0.0763 km from the vent at 88.5° clockwise from north. The nearest accepted site is 1.28 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 10/10 | 10 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 75 | 1.304 | 95.8% | 34 | 1.382 |
| Quadrants | 75 | 1.587 | 88.7% | 34 | 1.698 |
| Outer distance band | 22 | 1.035 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 38.77 | 40.87 | 292.8 | 262.5 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 24.5 and 61.1 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

The principal dataset combines fallout from both phases, including the regional upper fallout that Sun et al. (2017) originally assigned to later eruptions. Two rim readings are lower bounds of 1,500 and 1,200 cm. Separate Tianwen exposures record about 150 cm and 385–475 cm. The southern Miy-X roadcut records 80–90 cm.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 150 | 75 | 34 | 13 | 28 |

[Reported CSV](../../data/inputs/b-tm-two-phase-reported.csv) · [Fitting CSV](../../data/inputs/b-tm-two-phase-fitting.csv) · [Field audit](../../data/audits/B-Tm/two-phase/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/b-tm/results/wrapped-angular-covariance/README.md) | **31.3** | 22.1–44.2 | 23.4–67.7 | 1.420 | 95.0% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/b-tm/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/b-tm/results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Changbaishan (Paektu) Millennium Eruption. Solid median isopachs for 946 CE at full-deposit, proximal and intermediate scales.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/b-tm/results/wrapped-angular-covariance/deposit.png)

The 1 cm outer isopach encloses 137 of 150 modeled records. The 512 cm innermost level encloses the vent and 4 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/b-tm/results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/b-tm/results/wrapped-angular-covariance/deposit.json)

**Geological review. Defer interpreting the affected feature.** The clipped 16–256 cm arcs surround a 512 cm loop enclosing the 150 cm Tianwen bed and rim minima of 1,200 and 1,500 cm. Northwestern limits constrain the clipped 1–16 cm arcs, but the 32–512 cm loops stretch southeast while 134–135 cm beds due east fall outside 64 cm. The 16–512 cm loops crowd near the vent, and beyond the sampled 2–8 cm plume the eastern 1 cm tip lies 445 km from fitted sites. Check the southeastward bend against separate phase records and the offshore reach against cores reporting only ash spots.

### Direction and field support

The largest gap between station bearings spans 113.4° clockwise from 171.5°. It accounts for **0.207 km³ (0.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.65e+03 km | 93.0° | 3/71 | 1/34 | 3 | 1 |
| 2 | 1.23e+03 km | 94.5° | 7/52 | 0/33 | 7 | 3 |
| 4 | 751 km | 96.0° | 18/36 | 1/33 | 2 | 1 |
| 8 | 342 km | 102.0° | 8/20 | 0/27 | 1 | 1 |
| 16 | 157 km | 108.0° | 1/10 | 1/24 | 0 | 3 |
| 32 | 86.1 km | 112.5° | 1/9 | 0/16 | 0 | 1 |
| 64 | 50.5 km | 115.5° | 5/6 | 7/13 | 1 | 1 |
| 128 | 28.8 km | 118.5° | 2/3 | 1/4 | 0 | 2 |
| 256 | 13.4 km | 120.0° | — | 0/3 | 1 | 0 |
| 512 | 3.55 km | 120.0° | — | 0/2 | 1 | 1 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 31.3 |
| Multi-segment exponential | 31.8 |
| Power law | 207 |
| Weibull | 61.7 |

The three continuations use 38 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 182 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/b-tm/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/b-tm/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Changbaishan (Paektu) Millennium Eruption. Thickness versus square root of area with extrapolations and bulk volumes.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/b-tm/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

This is the only case in the [December comparison](../../comparisons/novarupta-1912/EXPONENTIAL.md#is-the-effect-general) where the main exponential gives more volume in beds below 1 cm. On the [reduced training survey](../../comparisons/distal-tails/README.md) the exponential changed only four of 22 distant measurement predictions. The mean error difference was below 0.001 in natural log units.

## Evidence and checks

The west flank thins rapidly away from the source. In the earlier northwestern omission study, the fit predicted a preserved bed of 7.07 cm at Quanyang against its conditional 0.64 cm ceiling. The archive evidence matters to the position of that flank. [Archived northwestern holdout](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7708ecae30f743a011a2cf5d2050f4c16df753eb/comparisons/wrapped-angular-covariance/crosswind/btm-northwest.csv)

[Site predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/b-tm/results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/b-tm/results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/b-tm/results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/b-tm)
