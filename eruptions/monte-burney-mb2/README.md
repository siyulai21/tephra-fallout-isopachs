# Monte Burney MB2 (southern Patagonia, Chile)

**Eruption age** ~4.2 cal ka BP · **Mapped fallout** MB2 fallout · 31 sites including two 2004 fjord cores. [Dating reference](https://doi.org/10.1038/s43247-022-00358-0)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 31 observations · **16.18 km³ of bulk fallout** includes 2.84 km³ inside the 3.36 cm isopach and 13.34 km³ (82.5%) in the segmented exponential tail. The limited-perimeter screen retains 5 ranks. The outermost 5 set the initial slope. A single exponential fitted over one doubling gives 11.41 km³.

[Reported CSV](../../data/inputs/monte-burney-mb2-reported.csv) · [Fitting CSV](../../data/inputs/monte-burney-mb2-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/3038e6a49dad58a0f3684924defe307c31225f22/eruptions/monte-burney-mb2/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/monte-burney-mb2/steinke-provenance.json) · [Field audit and sensitivity](../../data/audits/monte-burney-mb2/README.md)

[Phase observations](../../data/inputs/monte-burney-mb2-phases.csv) · [31 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 30 complete, 1 partial

The two displayed levels spread southeast across the fjords. The southern and offshore arcs are far from most observations. Both area and terminal slope are uncertain. **Sparse training data required radial predictions in 1 held-out fold. Limited contour support (limited-perimeter). More than half of the estimate depends on extrapolation.**

![Monte Burney MB2 (southern Patagonia, Chile) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 30 of 31 accepted records. The largest gap between station bearings spans 265.4° clockwise from 199.6°. It accounts for **1.21 km³ (13.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 9.52 cm at the vent. The nearest accepted site is 40.4 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 27 | 1.034 | 100.0% | 1 | 0.741 | 0.525 |
| Quadrants | 27 | 1.567 | 100.0% | 1 | 0.417 | 0.851 |
| Outer distance band | 8 | 0.982 | 100.0% | 0 | — | 0.504 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 9.312 | 11.36 | 2063 | 8.131 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 4.74 and 24.6 km³. The model supplies no joint volume interval. The three alternatives use the **limited-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
