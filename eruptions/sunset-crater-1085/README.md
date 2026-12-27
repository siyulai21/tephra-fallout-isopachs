# Sunset Crater (Arizona, USA)

**Eruption age** c. 1085 CE · **Mapped fallout** Preserved fallout at 101 sites including two surveyed soil profiles. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2019.08.001)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 101 observations · **0.3933 km³ of bulk fallout** includes 0.2918 km³ inside the 13.5 cm isopach and 0.1016 km³ (25.8%) in the exponential tail. The quarter-perimeter screen retains 12 ranks. The outermost 9 determine the slope. Limiting that fit to one doubling gives 0.4067 km³.

[Reported CSV](../../data/inputs/sunset-crater-1085-reported.csv) · [Fitting CSV](../../data/inputs/sunset-crater-1085-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/e80092141134641d874957f472ab85b236bd8137/eruptions/sunset-crater-1085/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/sunset-crater-1085/soil-provenance.json) · [Field audit and sensitivity](../../data/audits/sunset-crater-1085/README.md)

[Phase observations](../../data/inputs/sunset-crater-1085-phases.csv) · [101 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 8 complete, 93 partial

The near-circular vent loops broaden eastward. The northern traverse gives some control on the reach, but the southern and eastern flanks have few outer observations.

![Sunset Crater (Arizona, USA) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 8 cm outer contour encloses 98 of 101 accepted records. The largest gap between station bearings spans 35.4° clockwise from 308.4°. It accounts for **0.0404 km³ (4.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 397 cm at the vent. The nearest accepted site is 2.48 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 8 | 1.053 | 100.0% | 93 | 0.914 | 0.327 |
| Quadrants | 8 | 1.145 | 100.0% | 93 | 0.929 | 0.224 |
| Outer distance band | 5 | 0.783 | 100.0% | 21 | 0.865 | 0.156 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 1.006 | 0.4083 | 3.856 | 0.4475 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.47 and 3.27 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
