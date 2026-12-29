# Somma–Vesuvius, 1631 eruption

**Eruption age** 16 December 1631 CE (onset) · **Mapped fallout** Primary fallout including late ash and tentative Monticchio bed. [Dating reference](https://doi.org/10.1016/0377-0273(93)90106-2)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#vesuvius-1631/Single) · **0.2928 km³** · 73 sections, including 22 complete logs and 51 lower bounds. The segmented exponential beyond 8 cm contributes 43.0%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 22 / 22 | 0.434 | 0.513 |
| Spatial blocks · minimum | 51 / 51 | 0.206 | 0.214 |
| Outer quarter · measured | 8 / 8 | 0.555 | 0.749 |
| Outer quarter · minimum | 11 / 11 | 0.093 | 0.093 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.

### Joint SPS by phase

The primary joint SPS fit uses bed constraints as well as section totals and bounds. Add only individual components. Summed maps already include their members.

Mapped phases only. No separate pooled or excess field.

| Interactive layer | Bulk km³ | Beyond the join |
|---|---:|---:|
| [Mapped phases only](https://siyulai21.github.io/tephra-fallout-isopachs/#vesuvius-1631/Joint) | 0.2668 | 42.8% |
| [late_ash](https://siyulai21.github.io/tephra-fallout-isopachs/#vesuvius-1631/late_ash) | 0.05953 | 54.7% |
| [main](https://siyulai21.github.io/tephra-fallout-isopachs/#vesuvius-1631/main) | 0.2073 | 39.4% |

No separate excess map is supported. A subtotal can omit fallout. Two positive sections cannot separate additional ash from the main southeastward fall and later ash. West and southwest coverage remains limited.

The joint section fit adjusted reach and amounts. Select section totals on a phase map to see each contribution.

The soft volume range is 0.1464–0.5856 km³, based on the whole-section single field (0.2928 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 22 / 22 | 0.454 | 0.513 |
| Outer quarter | 8 / 8 | 0.606 | 0.749 |

Mean absolute log errors use matched withheld sections and refitted controls. These development scores cannot validate individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)


## Source survey comparison

Primary fallout including late ash and tentative Monticchio bed

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 73 observations · **0.233 km³ of bulk fallout** includes 0.138 km³ inside the 4 cm isopach and 0.09504 km³ (40.8%) in the segmented exponential tail. The quarter-perimeter screen retains 10 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.2126 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.233 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/vesuvius-1631-airfall-reported.csv) · [Fitting CSV](../../data/inputs/vesuvius-1631-airfall-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#vesuvius-1631) · [Field provenance](../../data/audits/vesuvius-1631/provenance.json)

[Phase observations](../../data/inputs/vesuvius-1631-phases.csv) · [73 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 22 complete, 51 partial

The eastern oval stays close to the vent on the southwest side. The 4 cm tip extends well past the main cluster. Several sites to the north sit beyond that line.

The 4 cm outer contour encloses 67 of 73 accepted records. The largest gap between station bearings spans 213.9° clockwise from 125.6°. It accounts for **0.0237 km³ (10.2%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 103 cm at the vent. The nearest accepted site is 5.6 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 22 | 0.954 | 90.0% | 51 | 1.031 | 0.496 |
| Quadrants | 22 | 1.500 | 100.0% | 51 | 1.148 | 0.857 |
| Outer distance band | 8 | 1.408 | 75.0% | 11 | 0.842 | 0.687 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.4379 | 0.2134 | 6.6 | 0.2305 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.202 and 1.71 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
