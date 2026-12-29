# Aso-4 caldera-forming eruption

**Eruption age** 86.4 ± 1.1 ka · **Mapped fallout** Aso-4 fallout including 4X, LM8, the Nojiri host limit and Kamoenai · 128 sites. [Dating reference](https://doi.org/10.1016/j.jquageo.2019.01.005)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#aso-4/Single) · **619.8 km³** · 125 sections, including 119 complete logs and 6 lower bounds. The segmented exponential beyond 2.38 cm contributes 54.3%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

3 sections supply no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 91 / 91 | 1.087 | 1.053 |
| Spatial blocks · minimum | 6 / 6 | 1.021 | 1.021 |
| Spatial blocks · range | 17 / 17 | 0.554 | 0.554 |
| Spatial blocks · upper | 11 / 11 | 0.002 | 0.002 |
| Outer quarter · measured | 24 / 24 | 0.971 | 0.976 |
| Outer quarter · minimum | 1 / 1 | 1.259 | 1.261 |
| Outer quarter · range | 5 / 5 | 0.927 | 0.942 |
| Outer quarter · upper | 2 / 2 | 0.000 | 0.000 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Aso-4 fallout including 4X, LM8, the Nojiri host limit and Kamoenai · 128 sites

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 128 observations · **546.4 km³ of bulk fallout** includes 268.6 km³ inside the 2.38 cm isopach and 277.7 km³ (50.8%) in the segmented exponential tail. The quarter-perimeter screen retains 18 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 525.7 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 546.4 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/aso-4-umagaeshi-reported.csv) · [Fitting CSV](../../data/inputs/aso-4-umagaeshi-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#aso-4) · [Field provenance](../../data/audits/Aso-4/occurrence-review/umagaeshi-provenance.json) · [Field audit and sensitivity](../../data/audits/Aso-4/occurrence-review/kamoenai.md)

[Phase observations](../../data/inputs/aso-4-phases.csv) · [128 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 119 complete, 9 partial

The 2 cm contour encloses 125 of 128 survey locations. A compact Kyushu maximum feeds a long northeast lobe. At the new Kamoenai hole the survey and section estimates of 2.74 and 2.85 cm undershoot the 5 cm primary bed. Sparse offshore support makes the large distal tail uncertain. **Sparse training data required radial predictions in 1 held-out fold. More than half of the estimate depends on extrapolation.**

The 2 cm outer contour encloses 125 of 128 accepted records. The largest gap between station bearings spans 104.4° clockwise from 235.2°. It accounts for **23.3 km³ (4.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 91.1 cm at the vent. The nearest accepted site is 14.2 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 91 | 1.566 | 90.5% | 6 | 1.498 | 1.080 |
| Quadrants | 91 | 1.812 | 100.0% | 6 | 0.867 | 1.671 |
| Outer distance band | 24 | 1.992 | 70.8% | 1 | 3.182 | 0.988 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 439.4 | 478.2 | 1702 | 1702 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 272 and 861 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
