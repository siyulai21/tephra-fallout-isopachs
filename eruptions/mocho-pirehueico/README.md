# Mocho-Choshuenco, Pirehueico eruption

**Eruption age** 11,549–8,828 cal yr BP · **Mapped fallout** Plinian fallout sequence, MC5. [Dating reference](https://doi.org/10.1016/j.jvolgeores.2015.04.003)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#mocho-pirehueico/Single) · **1.52 km³** · 31 sections, including 29 complete logs and 2 lower bounds. The segmented exponential beyond 16 cm contributes 25.0%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 27 / 27 | 0.760 | 0.769 |
| Spatial blocks · minimum | 2 / 2 | 0.495 | 0.495 |
| Spatial blocks · range | 2 / 2 | 1.076 | 1.341 |
| Outer quarter · measured | 7 / 7 | 1.215 | 1.299 |
| Outer quarter · range | 1 / 1 | 0.885 | 2.223 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

Plinian fallout sequence, MC5

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 31 observations · **1.365 km³ of bulk fallout** includes 1.04 km³ inside the 16 cm isopach and 0.3259 km³ (23.9%) in the segmented exponential tail. The quarter-perimeter screen retains 14 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 1.285 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 1.365 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/mocho-pirehueico-field-sections-reported.csv) · [Fitting CSV](../../data/inputs/mocho-pirehueico-field-sections-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#mocho-pirehueico) · [Field provenance](../../data/audits/mocho-pirehueico/provenance.json)

[Phase observations](../../data/inputs/mocho-pirehueico-phases.csv) · [31 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 29 complete, 2 partial

The slender eastward plume opens smoothly from the vent without a broad western skirt. The far tip of the 8 cm outline has little support.

The 8 cm outer contour encloses 29 of 31 accepted records. The largest gap between station bearings spans 279.2° clockwise from 132.7°. It accounts for **0.0777 km³ (5.7%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 261 cm at the vent. The nearest accepted site is 10.6 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 27 | 1.336 | 90.6% | 1 | 0.153 | 0.774 |
| Quadrants | 27 | 1.259 | 100.0% | 1 | 0.227 | 0.646 |
| Outer distance band | 7 | 2.006 | 71.4% | 0 | — | 1.315 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 2.634 | 1.294 | 17 | 1.222 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 1.22 and 9.04 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
