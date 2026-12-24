# Mount Mazama climactic eruption

**Eruption age** 7,682–7,584 cal yr BP · **Mapped fallout** Primary climactic airfall. [Dating reference](https://doi.org/10.1177/0959683615576230)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 304 observations · **101.9 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/mazama-young-sections-reported.csv) · [Fitting CSV](../../data/inputs/mazama-young-sections-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/Mazama/young-marker-review/provenance.json)

[Phase observations](../../data/inputs/mazama-phases.csv) · [321 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 21 complete, 135 partial, 165 unknown

**Expanded field survey** · [Reported CSV](../../data/inputs/mazama-expanded-reported.csv) · [Fitting CSV](../../data/inputs/mazama-expanded-fitting.csv) · [Phase assignments](../../data/audits/Mazama/PHASES.md)

[Angular Reach + gap and flank thinning](results/expanded/angular-reach+regional-flanks/README.md) · 312 observations · **99.58 km³** on the [expanded map](results/expanded/angular-reach+regional-flanks/deposit.png) · [Holdouts](results/expanded/angular-reach+regional-flanks/README.md#withheld-field-observations) · [Thickness–area estimates](results/expanded/angular-reach+regional-flanks/volume-methods/volume-methods.csv)

The 312-site survey adds two Saanich drill sites, one Twin Lakes trench and five conditional upper limits in Montana. The map and scores below use the original 304 sites.

The northeastern lobe gives about 1.8 cm where Cypress Hills preserves 8 and 12 cm beds. Near the vent, 106 sections from Young supply only upper pumice minima for the climactic fall. Some lower pumice may predate the climax. The separate phase table includes both pumices, the basal and divider ashes, the Saanich Inlet cores and the Twin Lakes trench. Its wider sequence cannot be interpreted as one climactic fall. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Mount Mazama climactic eruption at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 277 of 304 accepted records. The largest gap between station bearings spans 63.2° clockwise from 164.6°. It accounts for **2.03 km³ (2.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 1.27e+03 cm at the vent. The nearest accepted site is 3.27 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 11/11 | 11 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 47 | 1.936 | 86.2% | 132 | 0.691 |
| Quadrants | 47 | 2.334 | 78.3% | 132 | 1.484 |
| Outer distance band | 20 | 1.574 | 95.0% | 2 | 0.477 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 101.9 | 91.17 | 380.2 | 321.9 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 69.2 and 154 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

The accepted edition includes the 5 mm bed at Bolan Lake. The review of Young’s site positions registers 358 cm at section 95, 75 cm at 134 and a minimum of 2,000 cm at 150. Sections 97 and 116 retain their own readings at the reviewed positions. [Bolan Lake audit](../../data/audits/Mazama/principal-ranges/README.md#bolan-lake-addition)

**Which pumice counts?** All 106 sites retained directly from [Young’s Appendix 1](../../comparisons/phase-fields/sources/README.md#mazama) use the upper pumice alone as a minimum. Parts of the lower pumice may predate the climax. In a [sensitivity test](../../comparisons/phase-fields/mazama/README.md#how-far-does-changing-the-inputs-reach), adding the lower pumice at 97 paired sections shifted the fitted median by at least 10% at 35 of the other 207 sites. At [Mount Bachelor](../../comparisons/phase-fields/mazama/CONTACTS.md#mount-bachelor) the accepted minimum is 44 cm. Counting the overlying ash would give 51.6 cm if the contact and attribution hold.

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 304 | 47 | 132 | 96 | 29 |

[Reported CSV](../../data/inputs/mazama-young-sections-reported.csv) · [Fitting CSV](../../data/inputs/mazama-young-sections-fitting.csv) · [Field audit](../../data/audits/Mazama/young-marker-review/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mazama/results/wrapped-angular-covariance/README.md) | **105** | 77.2–148 | 84–213 | 1.211 | 93.1% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional volume interval comes from coherent whole-deposit draws. Geographic coverage uses held-out point events, including fitted minima. [Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mazama/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mazama/results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Mount Mazama climactic eruption. Solid median isopachs for 7,682–7,584 cal yr BP at full-deposit, proximal and intermediate scales.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mazama/results/wrapped-angular-covariance/deposit.png)

The 1 cm outer isopach encloses 278 of 304 modeled records. The 1024 cm innermost level encloses the vent and 2 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mazama/results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mazama/results/wrapped-angular-covariance/deposit.json)

**Geological review. Defer interpreting the affected feature.** The frame clips 32–256 cm and the 512–1,024 cm loops lean northeast, leaving the west rim’s 1,500 cm minimum outside 1,024 cm. The clipped 1–16 cm lines bend near Bolan Lake and the 32–1,024 cm loops crowd the vent, leaving 223 cm at Antelope Unit outside 128 cm. The 16–1,024 cm core blurs and the 1–8 cm northeast fan puts Cypress Hills’ 8 and 12 cm beds near 2 cm while enclosing thinner Yellowstone beds. Compare the two distal clusters as separate regions and check the west rim minimum at Young section 118.

### Direction and field support

The largest gap between station bearings spans 63.2° clockwise from 164.6°. It accounts for **2.11 km³ (2.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.53e+03 km | 42.0° | 4/38 | 0/132 | 6 | 4 |
| 2 | 1.19e+03 km | 40.5° | 11/31 | 0/130 | 1 | 8 |
| 4 | 878 km | 39.0° | 10/22 | 1/124 | 3 | 8 |
| 8 | 589 km | 39.0° | 9/17 | 0/123 | 1 | 6 |
| 16 | 338 km | 37.5° | 5/10 | 1/120 | 1 | 7 |
| 32 | 133 km | 39.0° | 1/4 | 10/114 | 0 | 2 |
| 64 | 74.1 km | 40.5° | 2/3 | 25/80 | 0 | 0 |
| 128 | 47.4 km | 40.5° | 2/2 | 21/35 | 0 | 0 |
| 256 | 30.4 km | 42.0° | — | 7/14 | 0 | 0 |
| 512 | 17.8 km | 42.0° | — | 0/4 | 0 | 0 |
| 1024 | 4.13 km | 28.5° | — | 1/3 | 0 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 105 |
| Multi-segment exponential | 94.8 |
| Power law | 395 |
| Weibull | 372 |

The three continuations use 37 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 321 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mazama/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mazama/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Mount Mazama climactic eruption. Thickness versus square root of area with extrapolations and bulk volumes.](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mazama/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

The Crater Lake rim readings constrain the near-source field. The broader isopachs open north and east. Bolan Lake is a southwestern control. Sparse observations on the opposite flank limit how tightly the model can locate its outer boundary.

[Site predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mazama/results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mazama/results/wrapped-angular-covariance/support.json.gz) · [Archive predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/mazama/results/wrapped-angular-covariance/archive-probes.json) · [Preceding publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/ebd5dd13128f67dbec5b852d226a8e69efb05461/eruptions/mazama)
