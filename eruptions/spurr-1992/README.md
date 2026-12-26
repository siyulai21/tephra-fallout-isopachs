# Mount Spurr, Crater Peak (Alaska)

**Eruption age** 1992 CE · **Mapped fallout** June, August and September primary fallout, partial-section minima. [Dating reference](https://doi.org/10.3133/ofr01370)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 61 observations · **1.811 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/spurr-1992-sequence-reported.csv) · [Fitting CSV](../../data/inputs/spurr-1992-sequence-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/spurr-1992/provenance.json) · [Field audit and sensitivity](../../data/audits/spurr-1992/README.md)

[Phase observations](../../data/inputs/spurr-1992-phases.csv) · [69 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 0 complete, 69 partial

Provisional western extent. The 1 cm contour extends west into the unsampled sector. All accepted depths are reported minima. The model places 79.0% of its median volume beyond the farthest accepted station. **Reported minima establish spatial support for this fit. Their full bed thicknesses are unknown. The 1 cm line encloses only 25/61 records.**

![Mount Spurr, Crater Peak (Alaska) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 25 of 61 accepted records. The largest gap between station bearings spans 235.1° clockwise from 114.2°. It accounts for **0.089 km³ (4.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 27.1 cm at the vent. The nearest accepted site is 0.663 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 0 | — | — | 61 | 4.045 | — |
| Quadrants | 0 | — | — | 61 | 3.479 | — |
| Outer distance band | 0 | — | — | 16 | 3.228 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 1.811 | 1.249 | 7.555 | 7.555 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 1.56 and 1.98 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
