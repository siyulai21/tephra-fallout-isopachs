# Cape Tripiti (Santorini, Greece)

**Eruption age** ca. 27.5 ka BP · **Mapped fallout** Cape Tripiti pumice and undivided marine fallout (CA5 and tentative Y-4). [Dating reference](https://doi.org/10.1016/j.earscirev.2019.102964)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 8 observations · **1.664 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/cape-tripiti-reported.csv) · [Fitting CSV](../../data/inputs/cape-tripiti-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/cape-tripiti/provenance.json) · [Field audit and sensitivity](../../data/audits/cape-tripiti/README.md)

[Phase observations](../../data/inputs/cape-tripiti-phases.csv) · [8 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 6 complete, 2 partial

At all three scales the 16 cm loop contains only the cliff, close to the vent symbol. The mapped median there is 28.6 cm against 100 cm. The 8 cm line also encloses 7 cm at KL49. The 4 cm line misses P31 and includes P20. The 2 cm line just misses P40 and includes P28. The 1 cm line encloses all eight sections and reaches 148 km eastward. About 79% of volume lies outside the station hull and 40% beyond the farthest core. Omitting the two farthest beds cuts coarse volume by 41%. Both distal holdouts exceed the upper quartile. Marine focusing, tentative Y-4 attribution and the lack of western cores limit interpretation. Too few consecutive contours support the three thinning laws. **The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank.**

![Cape Tripiti (Santorini, Greece) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 8 of 8 accepted records. The largest gap between station bearings spans 131.3° clockwise from 152.1°. It accounts for **0.484 km³ (29.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 39.9 cm at the vent. The nearest accepted site is 4.8 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 8 | 1.902 | 100.0% | 0 | — |
| Quadrants | 1 | 4.021 | 0.0% | 0 | — |
| Outer distance band | 2 | 2.284 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 1.664 | — | — | — |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.698 and 4.92 km³. The model supplies no joint volume interval. There are too few consecutive supported contours for the three extrapolations.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
