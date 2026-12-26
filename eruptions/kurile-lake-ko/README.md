# Kurile Lake KO (Kamchatka, Russia)

**Eruption age** 8.40 ± 0.02 cal ka BP · **Mapped fallout** Kurile Lake airfall · 57 sites including eight on Paramushir. [Dating reference](https://doi.org/10.1594/PANGAEA.995594)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 57 observations · **120.4 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/kurile-lake-ko-reported.csv) · [Fitting CSV](../../data/inputs/kurile-lake-ko-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/kurile-lake-ko/paramushir-provenance.json) · [Field audit and sensitivity](../../data/audits/kurile-lake-ko/README.md)

[Phase observations](../../data/inputs/kurile-lake-ko-phases.csv) · [75 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 68 complete, 7 partial

The 1 cm outer curve reaches 1.38e+03 km from the vent. The model places 48.7% of its median volume beyond the farthest accepted station. **The 1 cm line encloses only 51/57 records.**

![Kurile Lake KO (Kamchatka, Russia) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 1 cm outer contour encloses 51 of 57 accepted records. The largest gap between station bearings spans 68.4° clockwise from 20.5°. It accounts for **9.79 km³ (8.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 83.5 cm at the vent. The nearest accepted site is 6.17 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 48 | 2.530 | 78.0% | 5 | 2.812 | 1.630 |
| Quadrants | 48 | 4.998 | 57.3% | 5 | 3.886 | 2.551 |
| Outer distance band | 13 | 1.842 | 100.0% | 0 | — | 1.015 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 120.4 | 32.21 | 1726 | 26.71 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 97.9 and 140 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
