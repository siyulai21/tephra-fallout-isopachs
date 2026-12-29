# Sakurajima, Uwaba (P12), southern Kyushu

**Eruption age** c. 9,000 cal yr BP · **Mapped fallout** P12 (Sz-Ub) pumice fall with free crystals and minor lithics, whole local deposit. [Dating reference](https://doi.org/10.3389/feart.2022.988373)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-p12/Single) · **0.5311 km³** · 22 sections, including 22 complete logs and 0 lower bounds. The segmented exponential beyond 11.3 cm contributes 87.2%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 10 / 22 | 0.469 | 0.469 |
| Outer quarter · measured | 0 / 6 | — | — |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

P12 (Sz-Ub) pumice fall with free crystals and minor lithics, whole local deposit

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 22 observations · **0.5311 km³ of bulk fallout** includes 0.06795 km³ inside the 11.3 cm isopach and 0.4632 km³ (87.2%) in the segmented exponential tail. The short-brackets screen retains 3 ranks. The outermost 3 set the initial slope. A single exponential fitted over one doubling gives 0.3581 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.5311 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/sakurajima-p12-reported.csv) · [Fitting CSV](../../data/inputs/sakurajima-p12-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sakurajima-p12) · [Field provenance](../../data/audits/sakurajima-p12/provenance.json) · [Field audit and sensitivity](../../data/audits/sakurajima-p12/README.md)

[Phase observations](../../data/inputs/sakurajima-p12-phases.csv) · [22 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 22 complete, 0 partial

The 8 and 16 cm loops close west of the vent and extend east-southeast. All 22 sites lie inside 8 cm, including the 6 cm bed at Loc. 37. The 16 cm loop misses five of nine thick beds. The model gives 16.5 cm at Takano (58 cm) and 13.1 cm at mark 46 (42 cm). The west is unsampled and the extrapolated tail supplies 87% of volume. **Limited contour support (short-brackets). More than half of the estimate depends on extrapolation.**

The 8 cm outer contour encloses 22 of 22 accepted records. The largest gap between station bearings spans 304.7° clockwise from 119.1°. It accounts for **0.169 km³ (31.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 24.5 cm at the vent. The nearest accepted site is 6.83 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 2/2 | 2 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 22 | 0.935 | 95.0% | 0 | — | 0.418 |
| Quadrants | 22 | 1.077 | 100.0% | 0 | — | 0.522 |
| Outer distance band | 6 | 0.938 | 100.0% | 0 | — | 0.440 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.2396 | 0.36 | 1267 | 0.2334 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.126 and 0.584 km³. The model supplies no joint volume interval. The three alternatives use the **short-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
