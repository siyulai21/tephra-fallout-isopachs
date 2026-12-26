# Mentolat MEN1 (Patagonia, Chile)

**Eruption age** 7.69 cal ka BP · **Mapped fallout** Whole MEN1 primary fall, including the graded pumice and scoria where preserved. [Dating reference](https://doi.org/10.5027/andgeoV43n1-a01)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 17 observations · **6.064 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/mentolat-men1-reported.csv) · [Fitting CSV](../../data/inputs/mentolat-men1-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/mentolat-men1/provenance.json) · [Field audit and sensitivity](../../data/audits/mentolat-men1/README.md)

[Phase observations](../../data/inputs/mentolat-men1-phases.csv) · [17 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 16 complete, 1 partial

The 1 cm outer curve reaches 559 km from the vent. The model places 38.3% of its median volume beyond the farthest accepted station. **Steered Phase Shapes has insufficient training support in 1 held-out fold. The 1 cm line encloses only 14/17 records.**

![Mentolat MEN1 (Patagonia, Chile) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 14 of 17 accepted records. The largest gap between station bearings spans 267.0° clockwise from 172.8°. It accounts for **0.949 km³ (15.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 13.2 cm at the vent. The nearest accepted site is 54 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 15 | 1.473 | 85.4% | 0 | — | 0.720 |
| Quadrants | 3 | 2.767 | 33.3% | 0 | — | 1.797 |
| Outer distance band | 5 | 0.829 | 100.0% | 0 | — | 0.353 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 6.064 | 5.743 | 46.25 | 5.219 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 5.08 and 7.14 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
