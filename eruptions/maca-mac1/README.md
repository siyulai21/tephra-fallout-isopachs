# Macá MAC1 (Chile)

**Eruption age** 1,440 ± 60 cal yr BP · **Mapped fallout** Entire MAC1 fall from basal dark ash through light pumice, including distal D3. [Dating reference](https://doi.org/10.1007/s00445-015-0991-2)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#maca-mac1/Single) · **2.571 km³** · 14 sections, including 13 complete logs and 1 lower bound. The segmented exponential beyond 4 cm contributes 60.7%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 9 / 9 | 0.958 | 0.958 |
| Spatial blocks · minimum | 1 / 1 | 0.442 | 0.442 |
| Spatial blocks · range | 3 / 3 | 0.319 | 0.319 |
| Spatial blocks · upper | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · measured | 0 / 4 | — | — |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#maca-mac1/Survey) · Entire MAC1 fall from basal dark ash through light pumice, including distal D3

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 14 observations · **2.442 km³ of bulk fallout** includes 0.9683 km³ inside the 4 cm isopach and 1.473 km³ (60.3%) in the segmented exponential tail. The sparse-brackets screen retains 5 ranks. The outermost 5 set the initial slope. A single exponential fitted over one doubling gives 1.984 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 2.442 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/maca-mac1-reported.csv) · [Fitting CSV](../../data/inputs/maca-mac1-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#maca-mac1) · [Field provenance](../../data/audits/maca-mac1/llt-provenance.json) · [Field audit and sensitivity](../../data/audits/maca-mac1/README.md)

[Phase observations](../../data/inputs/maca-mac1-phases.csv) · [14 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 13 complete, 1 partial

Provisional. All 14 sites lie inside the 2 cm loop. The three nested contours extend east across the lakes, with little western control at either closer scale. The median at La Trapananda is 4.44 cm against 3–4 cm. Only 9.3% of the terminal 4 cm perimeter lies within the station hull. Sparse brackets and a conditional fjord ceiling leave the tail, 60% of the volume, poorly constrained. Distal coverage is 2/4. **Limited contour support (sparse-brackets). More than half of the estimate depends on extrapolation.**

![Macá MAC1 (Chile) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 14 of 14 accepted records. The largest gap between station bearings spans 300.9° clockwise from 154.6°. It accounts for **1 km³ (41.0%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 14.1 cm at the vent. The nearest accepted site is 41.3 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 9 | 1.759 | 77.8% | 1 | 1.275 | 0.955 |
| Quadrants | No eligible split | — | — | — | — | — |
| Outer distance band | 4 | 3.047 | 50.0% | 0 | — | 1.436 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 2.799 | 1.998 | 64.26 | 1.676 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 1.34 and 7.4 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
