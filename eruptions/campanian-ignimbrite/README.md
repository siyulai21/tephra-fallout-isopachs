# Campanian Ignimbrite eruption (Campi Flegrei)

**Eruption age** 39.85 ± 0.14 ka · **Mapped fallout** Plinian and co-ignimbrite airfall (Y-5). [Dating reference](https://doi.org/10.1038/srep45940)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 220 observations · **344.9 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/campanian-ignimbrite-occurrence-review-reported.csv) · [Fitting CSV](../../data/inputs/campanian-ignimbrite-occurrence-review-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/Campanian-Ignimbrite/occurrence-review/marine-provenance.json) · [Field audit and sensitivity](../../data/audits/Campanian-Ignimbrite/occurrence-review/README.md)

[Phase observations](../../data/inputs/campanian-ignimbrite-phases.csv) · [220 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 161 complete, 59 partial

The 2 cm line encloses 198 of 220 observations. Near the vent the tight loops open into a northeast fan with three inward bends of at least 20°. The median gives only 3.0 cm for the 10 cm V10-49 bed and 2.1 cm for the 12 cm Borshchevo bed. Correcting station positions leaves 49 of 51 outer measurements covered. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Campanian Ignimbrite eruption (Campi Flegrei) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 2 cm outer contour encloses 198 of 220 accepted records. The largest gap between station bearings spans 56.4° clockwise from 263.1°. It accounts for **5.18 km³ (1.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 1.41e+03 cm at the vent. The nearest accepted site is 6.92 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 9/9 | 9 | 3 (3) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 142 | 2.195 | 79.2% | 55 | 1.100 |
| Quadrants | 142 | 2.455 | 89.5% | 55 | 2.133 |
| Outer distance band | 51 | 1.445 | 96.1% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 344.9 | 308.1 | 2405 | 2405 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 238 and 516 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)

## Wrapped angular covariance archive

The following field notes, figures and estimates accompany the earlier wrapped model. Its volume interval applies only to that fit.

Nineteen observations added in the worldwide review constrain the fit, including three measured Marmara beds, two Edremit Bay cores, the Ionian Y-5 type core and a field-logged exposure on the Don. Local mismatches persist even where independent studies identify primary ash. The 12 cm Borshchevo 5 wall has a fitted latent median of 2.17 cm. [Worldwide occurrence review](../../data/audits/Campanian-Ignimbrite/occurrence-review/README.md) · [Interpretation tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-occurrences/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 220 | 142 | 55 | 12 | 11 |

The 220 observations occupy 218 positions. The reported minima enter the likelihood at the measured minimum. Upper limits and ranges retain their one- or two-sided likelihood. The ledger also preserves ash occurrences in disturbed deposits and observations without a quantitative thickness. The separate Black Sea review documents the 1 mm bed at BSC_721 and the ≤44 cm shell bracket at 24-GC3. [Reported CSV](../../data/eruptions/Campanian_Ignimbrite_occurrence_review.csv) · [Fitting CSV](../../data/eruptions/Campanian_Ignimbrite_occurrence_review_fit.csv) · [280 locality decisions](../../data/audits/Campanian-Ignimbrite/occurrence-review/localities.csv) · [Black Sea cores](../../data/audits/Campanian-Ignimbrite/black-sea/README.md) · [Current observation atlas](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/README.md) | **386** | 276–574 | 319–1,080 | 2.237 | 72.5% |

In the weakest geographic holdout, the nominal 95% preserved-bed intervals cover 45.5% of point readings. Across the current field-interpretation fits the median integral spans 382–388 km³. The preceding 201-record source-separated study scored 2.191 with 73.1% point coverage on its own geographic folds. [Volume and validation table](results/wrapped-volumes.csv) · [Fit diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/report.json) · [Held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/heldout.csv.gz) · [Prior 201-observation packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-black-sea-201/README.md)

## Isopachs at three scales

![Principal Campanian Ignimbrite isopachs at full-deposit, proximal and intermediate scales](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/deposit.png)

The 2 cm outer isopach encloses 201 of 220 modeled records. The 512 cm innermost level encloses the vent and 2 modeled records in one connected footprint. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/deposit.json)

**Geological review. Defer interpreting the affected feature.** The cropped 32 cm arc and 64–512 cm loops extend west over water, while Trecase to the east lies outside 128 cm despite a 500 cm minimum. Between cropped 2–8 cm arcs and crowded 32–512 cm loops, the southwestern 16 cm bulge encloses both 30–35 cm beds and CET1’s conditional 4 cm ceiling. The 2–8 cm loops sweep northeast across the Balkans, while 16–512 cm lines cluster near Italy and 21–24 cm Mediterranean beds lie outside 4 cm. Compare the eastern pumice sections and southern ash cores separately to test how combining the two fallout phases affects direction.

### Direction and field support

The largest gap between station bearings spans 56.4° clockwise from 263.1°. It accounts for **8.19 km³ (2.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

Inspect each contour at proximal, intermediate and full extent. Misses count readings at least as thick as the line where the mapped median is thinner. The longest radius uses the outermost crossing on each ray. A tied direction is left blank.

| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | Thinner measurements inside | Limit or range conflicts |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2.41e+03 km | 61.5° | 8/119 | 0/55 | 12 | 0 |
| 4 | 1.81e+03 km | 64.5° | 24/83 | 1/54 | 7 | 0 |
| 8 | 1.2e+03 km | 67.5° | 20/63 | 1/51 | 7 | 2 |
| 16 | 471 km | 76.5° | 12/36 | 1/44 | 5 | 3 |
| 32 | 80.7 km | 238.5° | 5/22 | 4/36 | 4 | 0 |
| 64 | 39.7 km | 249.0° | 14/14 | 13/19 | 0 | 0 |
| 128 | 24.3 km | 78.0° | 1/1 | 3/7 | 0 | 0 |
| 256 | 16.1 km | 76.5° | — | 1/5 | 0 | 0 |
| 512 | 10.2 km | 73.5° | — | 2/4 | 0 | 0 |

<!-- end of generated contour table -->

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 386 |
| Multi-segment exponential | 334 |
| Power law | 2,786 |
| Weibull | 2,786 |

The three continuations use 29 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 2,590 km³ beyond the outer anchor. Its infinite-plane tail diverges. The data leave the Weibull scale unidentified. [Contour selection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Thickness versus square root of area and the four volume calculations](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/volume-methods/thickness-area.png)

[Site predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/measured-sites.csv.gz) · [Archive predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/archive-probes.json) · [Previous Black Sea interpretation study](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-black-sea/README.md) · [Northern field bounds and tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-northern-bounds/README.md) · [Earlier northern preservation study](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-northern-evidence/README.md) · [Eruption catalogue](../README.md)
