# Middle Pumice (Santorini, Greece)

**Eruption age** 141.0 ± 2.6 ka · **Mapped fallout** MP-A (including basal Aspronisi fall) and MP-C, with undifferentiated marine ash. [Dating reference](https://doi.org/10.1016/j.earscirev.2019.102964)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 34 observations · **2.611 km³ of bulk fallout** includes 1.465 km³ inside the 16 cm isopach and 1.145 km³ (43.9%) in the exponential tail. The quarter-perimeter screen retains 19 ranks. The outermost 9 determine the slope. Limiting that fit to one doubling gives 2.971 km³.

[Reported CSV](../../data/inputs/middle-pumice-reported.csv) · [Fitting CSV](../../data/inputs/middle-pumice-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/middle-pumice/provenance.json) · [Field audit and sensitivity](../../data/audits/middle-pumice/README.md)

[Phase observations](../../data/inputs/middle-pumice-phases.csv) · [34 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 4 complete, 30 partial

The 8 cm line encloses 31 of 34 sites and extends 111 km SSW into unsampled water. It misses the 13–14 cm bed east at POS513-37. The intermediate 16 cm line misses U1593B to the north. The close view smooths the Phira extremes, with no observation inside 512 cm. Six minima fall outside 256 cm. Only two exact beds test coverage. Four offshore sites strongly affect reach and 96.5% of the direct integral lies outside the site hull. Compare the omission tests and the mapped MP-A and MP-C sections in the audit.

![Middle Pumice (Santorini, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 8 cm outer contour encloses 31 of 34 accepted records. The largest gap between station bearings spans 69.7° clockwise from 288.8°. It accounts for **0.603 km³ (2.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 1.58e+03 cm at the vent. The nearest accepted site is 0.961 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 2 | 2.062 | 100.0% | 30 | 0.893 | 1.174 |
| Quadrants | 2 | 2.291 | 100.0% | 30 | 1.155 | 1.727 |
| Outer distance band | 2 | 2.643 | 100.0% | 5 | 0.900 | 3.225 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 28.97 | 3.021 | 150 | 150 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 9.66 and 117 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
