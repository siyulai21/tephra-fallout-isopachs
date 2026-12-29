# Cerro Hudson eruption

**Eruption age** 8–15 August 1991 · **Mapped fallout** Both August falls · 29 minima, five ranges and 100 measured beds. [Dating reference](https://volcano.si.edu/volcano.cfm?vn=358057&vtab=Eruptions)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991/Single) · **5.483 km³** · 140 sections, including 100 complete logs and 40 lower bounds. The segmented exponential beyond 4.76 cm contributes 43.3%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

1 section supplies no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 96 / 96 | 0.342 | 0.378 |
| Spatial blocks · minimum | 40 / 40 | 0.654 | 1.372 |
| Spatial blocks · range | 4 / 4 | 1.311 | 1.398 |
| Outer quarter · measured | 22 / 22 | 0.428 | 0.572 |
| Outer quarter · minimum | 11 / 11 | 0.413 | 1.331 |
| Outer quarter · range | 2 / 2 | 1.050 | 2.428 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.

### Joint SPS by phase

The primary joint SPS fit uses bed constraints as well as section totals and bounds. Add only individual components. Summed maps already include their members.

Unassigned excess with sparse beds (I). The same field can carry those beds and other unresolved fallout. Their individual volumes are unknown.

| Interactive layer | Bulk km³ | Beyond the join |
|---|---:|---:|
| [Joint sum with excess and sparse beds](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991/Joint) | 10.26 | 86.7% |
| [Mapped phases subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991/Subtotal) | 1.807 | 41.8% |
| [II-A+II-B+II-C+II-late](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991/II-A%2BII-B%2BII-C%2BII-late) | 1.807 | 41.8% |
| [Unassigned excess with sparse beds](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991/Unassigned) | 8.453 | 96.4% |

All 100 complete sections constrained unassigned fallout. 95 supplied positive differences for the initial shape. The fit adjusted the initial footprint. The sparse constraints left the fitted excess unchanged. The 10 cm northeast bed constrains Phase I alone at an approximate location. The Río Ibáñez interval constrains Phase II alone. Sparse Phase I controls and extrapolated tails make the joint estimate especially uncertain.

[Sparse-bed accounting](../../docs/methods/known-beds.md) · Local reserves do not add a second volume.

The joint section fit adjusted reach and amounts. Select section totals on a phase map to see each contribution.

Only one bracket constrains the extrapolation for Unassigned.

The soft volume range is 2.741–10.97 km³, based on the whole-section single field (5.483 km³). It applies once to the sum.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 96 / 96 | 0.423 | 0.378 |
| Outer quarter | 22 / 22 | 0.478 | 0.572 |

Mean absolute log errors use matched withheld sections and refitted controls. These development scores cannot validate individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)


## Source survey comparison

Both August falls · 29 minima, five ranges and 100 measured beds

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 136 observations · **6.572 km³ of bulk fallout** includes 2.796 km³ inside the 2.38 cm isopach and 3.776 km³ (57.5%) in the segmented exponential tail. The quarter-perimeter screen retains 19 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 6.652 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 6.572 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/hudson-1991-fissure-reported.csv) · [Fitting CSV](../../data/inputs/hudson-1991-fissure-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991) · [Field provenance](../../data/audits/hudson-1991/fissure-provenance.json) · [Field audit and sensitivity](../../data/audits/hudson-1991/PHASES.md)

[Phase observations](../../data/inputs/hudson-1991-phases.csv) · [141 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 100 complete, 41 partial

The 2 cm contour encloses 127 of 136 survey sites. The southeast lobe now reaches Estancia El Volcán but gives only 2.58 cm there against a conditional 11 cm. The outer lobe crosses a 198 km gap. Its area depends on retaining that column as primary fallout. The separate northern fall still has little support. **Sparse training data required radial predictions in 1 held-out fold. More than half of the estimate depends on extrapolation.**

The 2 cm outer contour encloses 127 of 136 accepted records. The largest gap between station bearings spans 192.7° clockwise from 169.1°. It accounts for **0.169 km³ (2.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 547 cm at the vent. The nearest accepted site is 11.6 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 100 | 0.601 | 94.6% | 32 | 1.525 | 0.349 |
| Quadrants | 100 | 2.650 | 97.0% | 32 | 1.912 | 2.621 |
| Outer distance band | 24 | 1.064 | 75.0% | 8 | 1.484 | 0.450 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 12.03 | 6.441 | 46.05 | 46.05 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 4.45 and 56.8 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
