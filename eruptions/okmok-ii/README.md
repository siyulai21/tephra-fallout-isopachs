# Okmok II (Alaska, USA)

**Eruption age** 43 BCE · **Mapped fallout** Primary fallout from all seven mapped units A1–A2, B1–B2 and C1–C3. [Dating reference](https://doi.org/10.1073/pnas.2002722117)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 34 observations · **0.7708 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/okmok-ii-reported.csv) · [Fitting CSV](../../data/inputs/okmok-ii-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/okmok-ii/provenance.json) · [Field audit and sensitivity](../../data/audits/okmok-ii/README.md)

[Phase observations](../../data/inputs/okmok-ii-phases.csv) · [41 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 11 complete, 30 partial

Treat the volume as provisional. Only three sections give measured totals. Geographic 95% coverage is 2/3 and the distal test has one measurement. The 2 cm line encloses all sites but reaches 60 km into the unsurveyed NNW sector. About 87% of volume lies outside the station hull and 61% beyond the farthest site. The three nested loops blend the early northerly and later easterly falls. The median gives about 9.8 and 9.7 cm at the north and east type sections against 114–116 and 44.5–44.9 cm. The 4 cm line misses A14 and B20. The 8 cm line misses four of eleven lower endpoints, including the 8.7 cm bed at B20 across Umnak Pass. Dropping all four conditional ceilings raises coarse volume by 55%. No thickness–area law has sufficient support.

![Okmok II (Alaska, USA) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 2 cm outer contour encloses 34 of 34 accepted records. The largest gap between station bearings spans 60.9° clockwise from 295.7°. It accounts for **0.17 km³ (22.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 14.9 cm at the vent. The nearest accepted site is 7.95 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 3 | 2.356 | 66.7% | 23 | 1.006 |
| Quadrants | 3 | 3.048 | 100.0% | 23 | 1.114 |
| Outer distance band | 1 | 1.975 | 100.0% | 4 | 1.150 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.7708 | — | — | — |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.274 and 2.87 km³. The model supplies no joint volume interval. There are too few consecutive supported contours for the three extrapolations.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
