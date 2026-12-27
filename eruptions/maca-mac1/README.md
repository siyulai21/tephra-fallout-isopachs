# Macá MAC1 (Chile)

**Eruption age** 1,440 ± 60 cal yr BP · **Mapped fallout** Entire MAC1 fall from basal dark ash through light pumice, including distal D3. [Dating reference](https://doi.org/10.1007/s00445-015-0991-2)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 13 observations · **2.078 km³ of bulk fallout** includes 1 km³ inside the 4 cm isopach and 1.078 km³ (51.9%) in the exponential tail. The sparse-brackets screen retains 5 ranks. The outermost 5 determine the slope. Limiting that fit to one doubling gives 2.078 km³.

[Reported CSV](../../data/inputs/maca-mac1-reported.csv) · [Fitting CSV](../../data/inputs/maca-mac1-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/maca-mac1/provenance.json) · [Field audit and sensitivity](../../data/audits/maca-mac1/README.md)

[Phase observations](../../data/inputs/maca-mac1-phases.csv) · [13 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 12 complete, 1 partial

The inner arcs open into a broad southeast fan. The distal cluster constrains one sector much better than the long northeast and southwest flanks. **Limited contour support (sparse-brackets). More than half of the estimate depends on extrapolation.**

![Macá MAC1 (Chile) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 13 of 13 accepted records. The largest gap between station bearings spans 300.9° clockwise from 154.6°. It accounts for **1.17 km³ (39.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 14 cm at the vent. The nearest accepted site is 41.3 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 9 | 1.889 | 77.8% | 1 | 2.011 | 1.034 |
| Quadrants | No eligible split | — | — | — | — | — |
| Outer distance band | 4 | 3.167 | 50.0% | 0 | — | 1.526 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 2.972 | 2.09 | 71.64 | 1.766 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 1.39 and 8.13 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
