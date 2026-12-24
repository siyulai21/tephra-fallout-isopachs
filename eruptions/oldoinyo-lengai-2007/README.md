# Oldoinyo Lengai (Tanzania)

**Eruption age** 2007–08 CE · **Mapped fallout** Cumulative ash and lapilli fall across all explosive phases. [Dating reference](https://doi.org/10.1186/s13617-015-0032-z)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 146 observations · **0.08778 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/oldoinyo-lengai-2007-sequence-reported.csv) · [Fitting CSV](../../data/inputs/oldoinyo-lengai-2007-sequence-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/oldoinyo-lengai-2007/provenance.json) · [Field audit and sensitivity](../../data/audits/oldoinyo-lengai-2007/README.md)

[Phase observations](../../data/inputs/oldoinyo-lengai-2007-phases.csv) · [146 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 132 complete, 14 partial, 0 unknown

The 16 cm contour encloses both thick profiles, but the map gives 18.1 cm at South Crater (84–85 cm) and 16.8 cm on the west slope (≥51 cm). The 8 cm line misses eight of nine measured beds at least that thick. The 4 cm lobe points toward the northern pair. The 2 and 1 cm lines reach 19 and 37 km west, far beyond the western traverse. The northeast lacks stations over 66.6°. Fully 80.6% of the median volume lies beyond the farthest station radius. Quadrant coverage is 66.2%. Omitting the Engare Sero area minimum increases median volume by 56% on a coarser grid. Treat the whole-Earth estimate as provisional. The power-law tail diverges on an infinite plane.

![Oldoinyo Lengai (Tanzania) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 146 of 146 accepted records. The largest gap between station bearings spans 66.6° clockwise from 6.5°. It accounts for **0.0114 km³ (12.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 20.6 cm 0.0845 km from the vent at 232.5° clockwise from north. The nearest accepted site is 0.652 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 1 (1) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 104 | 0.617 | 98.4% | 14 | 1.422 |
| Quadrants | 104 | 2.427 | 66.2% | 14 | 0.639 |
| Outer distance band | 14 | 0.446 | 100.0% | 5 | 0.803 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.08778 | 0.01062 | 5.006 | 0.04255 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.0322 and 0.289 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
