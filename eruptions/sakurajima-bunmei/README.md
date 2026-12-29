# Sakurajima Bunmei eruption

**Eruption age** 1471–1476 CE · **Mapped fallout** P3 fallout including the seven Futamata falls · 120 sites. [Dating reference](https://gbank.gsj.jp/volcano/Act_Vol/sakurajima/text/eng/exp01-3e.html)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-bunmei/Single) · **0.7032 km³** · 121 sections, including 117 complete logs and 4 lower bounds. The segmented exponential beyond 3.36 cm contributes 24.7%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 106 / 106 | 1.346 | 1.498 |
| Spatial blocks · minimum | 4 / 4 | 0.615 | 0.615 |
| Spatial blocks · range | 8 / 8 | 0.259 | 0.251 |
| Spatial blocks · upper | 3 / 3 | 0.062 | 0.024 |
| Outer quarter · measured | 25 / 25 | 0.618 | 0.533 |
| Outer quarter · minimum | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · range | 2 / 2 | 0.285 | 0.256 |
| Outer quarter · upper | 3 / 3 | 0.057 | 0.014 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

P3 fallout including the seven Futamata falls · 120 sites

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 120 observations · **0.7138 km³ of bulk fallout** includes 0.5247 km³ inside the 3.36 cm isopach and 0.189 km³ (26.5%) in the segmented exponential tail. The extended-perimeter screen retains 28 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.6859 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.7138 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/sakurajima-bunmei-futamata-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-bunmei-futamata-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-bunmei) · [Field provenance](../../data/audits/Sakurajima-historical/futamata-provenance.json) · [Field audit and sensitivity](../../data/audits/Sakurajima-historical/futamata.md)

[Phase observations](../../data/inputs/sakurajima-bunmei-phases.csv) · [121 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 117 complete, 4 partial

The 4 cm outline encloses 114 of 120 survey sites. The long eastern lobe has few checks along its flanks. The 32.3 cm prediction at Fukuyamachō falls within the observed 20–40 cm range. The nearby map label could repeat this exposure. Futamata resolves seven local falls. The nearby 800 cm symbol may sample the same outcrop area. **Limited contour support (extended-perimeter).**

The 4 cm outer contour encloses 114 of 120 accepted records. The largest gap between station bearings spans 182.1° clockwise from 117.9°. It accounts for **0.0474 km³ (6.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 851 cm at the vent. The nearest accepted site is 2.41 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 7/7 | 7 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 106 | 1.749 | 86.3% | 3 | 1.186 | 1.284 |
| Quadrants | 106 | 1.964 | 88.5% | 3 | 0.620 | 1.488 |
| Outer distance band | 25 | 1.219 | 100.0% | 0 | — | 0.609 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 1.544 | 0.6889 | 3.143 | 0.8895 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.668 and 4.63 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
