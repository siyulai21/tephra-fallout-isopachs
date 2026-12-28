# Cerro Blanco (Catamarca, Argentina)

**Eruption age** ~4.2 ka cal BP · **Mapped fallout** Caldera-forming CB2 fallout, including basal CB21 and sustained CB22. [Dating reference](https://doi.org/10.3989/egeol.43438.515)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#cerro-blanco/Single) · **107.8 km³** · 18 sections, including 15 complete logs and 3 lower bounds. The segmented exponential beyond 22.6 cm contributes 86.2%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 15 / 15 | 0.749 | 0.664 |
| Spatial blocks · minimum | 3 / 3 | 0.000 | 0.000 |
| Outer quarter · measured | 5 / 5 | 1.435 | 1.179 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#cerro-blanco/Survey) · Caldera-forming CB2 fallout, including basal CB21 and sustained CB22

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 18 observations · **98.21 km³ of bulk fallout** includes 11.45 km³ inside the 22.6 cm isopach and 86.76 km³ (88.3%) in the segmented exponential tail. The sparse-brackets screen retains 5 ranks. The outermost 5 set the initial slope. A single exponential fitted over one doubling gives 65.59 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 98.21 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/cerro-blanco-reported.csv) · [Fitting CSV](../../data/inputs/cerro-blanco-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#cerro-blanco) · [Field provenance](../../data/audits/cerro-blanco/provenance.json) · [Field audit and sensitivity](../../data/audits/cerro-blanco/README.md)

[Phase observations](../../data/inputs/cerro-blanco-phases.csv) · [18 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 15 complete, 3 partial

The 16 cm contour extends 371 km east but misses CB54 to the southeast (14.5 cm mapped, 20 cm logged). The 32 cm line stops at 135 km, short of four thick Santa María sections and CB55. The map smooths 18 and 45 cm at adjacent CB38 and CB37 to about 30 cm. Withholding the outer band yields only 1.3 cm at CB54 despite nominal 95% coverage. The estimate relies on the segmented tail (88%) and on primary preservation in the valleys. Omitting the five Santa María pairs lowers the estimate from 98.2 to about 47 km³. Exclude the suspect Tafí accumulations. **Limited contour support (sparse-brackets). More than half of the estimate depends on extrapolation.**

![Cerro Blanco (Catamarca, Argentina) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 16 cm outer contour encloses 17 of 18 accepted records. The largest gap between station bearings spans 159.5° clockwise from 194.0°. It accounts for **1.1 km³ (1.1%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 68.4 cm at the vent. The nearest accepted site is 4.1 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 15 | 1.337 | 100.0% | 3 | 0.253 | 0.720 |
| Quadrants | 15 | 1.407 | 100.0% | 3 | 0.421 | 0.914 |
| Outer distance band | 5 | 1.791 | 100.0% | 0 | — | 1.615 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 44.77 | 65.59 | 3.741e+04 | 34.15 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 22.4 and 154 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
