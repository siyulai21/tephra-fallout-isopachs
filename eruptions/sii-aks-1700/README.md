# Sii Aks (Tseax, Canada)

**Eruption age** c. 1700 CE · **Mapped fallout** Satellite and main-cone primary tephra fall. [Dating reference](https://doi.org/10.1007/s00445-026-01941-5)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 118 observations · **0.003443 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/sii-aks-1700-reported.csv) · [Fitting CSV](../../data/inputs/sii-aks-1700-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Transport-trend reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/tree/bf17a2612fb86ca97bd216467b97aa5837ef44ea/eruptions/sii-aks-1700/results/angular-reach+transport-trend) · [Field provenance](../../data/audits/sii-aks-1700/provenance.json) · [Field audit and sensitivity](../../data/audits/sii-aks-1700/README.md)

[Phase observations](../../data/inputs/sii-aks-1700-phases.csv) · [118 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 93 complete, 25 partial, 0 unknown

Both periods contribute to the whole-sequence target. The pits do not resolve their separate depths. The northeast trend follows the valley, but the 1 cm contour reaches 18.9 km while the last pit is at 2.72 km. About 75% of the integral lies beyond that radius. Omitting the two outer 3 mm pits more than quadruples the diagnostic volume. The median undershoots 19 of 25 minima and three of four ranges. T92 records at least 150 cm where the map gives 20 cm. T55 has no visible bed. Outer-band coverage is 85.2%. The thin extrapolation makes the volume particularly uncertain.

![Sii Aks (Tseax, Canada) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 113 of 118 accepted records. The largest gap between station bearings spans 26.7° clockwise from 206.8°. It accounts for **2.6e-05 km³ (0.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 124 cm 0.0757 km from the vent at 37.5° clockwise from north. The nearest accepted site is 0.169 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 89 | 1.548 | 97.6% | 25 | 0.879 |
| Quadrants | 89 | 1.609 | 94.5% | 25 | 0.892 |
| Outer distance band | 27 | 2.016 | 85.2% | 1 | 1.685 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 0.003443 | 0.0009221 | 0.001248 | 0.0009028 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 0.000981 and 0.015 km³. The model supplies no joint volume interval. The three extrapolations use the **survey-majority** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
