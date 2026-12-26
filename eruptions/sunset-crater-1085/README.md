# Sunset Crater (Arizona, USA)

**Eruption age** c. 1085 CE · **Mapped fallout** Preserved fallout at 101 sites including two surveyed soil profiles. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2019.08.001)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 101 observations · **0.6978 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/sunset-crater-1085-reported.csv) · [Fitting CSV](../../data/inputs/sunset-crater-1085-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/e80092141134641d874957f472ab85b236bd8137/eruptions/sunset-crater-1085/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/sunset-crater-1085/soil-provenance.json) · [Field audit and sensitivity](../../data/audits/sunset-crater-1085/README.md)

[Phase observations](../../data/inputs/sunset-crater-1085-phases.csv) · [101 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 8 complete, 93 partial

The 8 cm outline encloses 98 of 101 sites. The two western soil profiles lie within the thick proximal deposit. The map gives 54 and 65 cm against minima of 46 and 30 cm. Northeastern support remains stronger than western support and only eight measurements test the full thickness.

![Sunset Crater (Arizona, USA) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 8 cm outer contour encloses 98 of 101 accepted records. The largest gap between station bearings spans 35.4° clockwise from 308.4°. It accounts for **0.052 km³ (7.4%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 167 cm 1.76 km from the vent at 105.0° clockwise from north. The nearest accepted site is 1.37 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 8 | 0.909 | 100.0% | 93 | 0.939 |
| Quadrants | 8 | 1.058 | 100.0% | 93 | 0.887 |
| Outer distance band | 5 | 0.626 | 100.0% | 21 | 0.891 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.6978 | 0.3963 | 18.39 | 0.4138 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.472 and 1.25 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
