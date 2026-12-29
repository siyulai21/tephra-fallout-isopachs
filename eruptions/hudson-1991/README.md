# Cerro Hudson eruption

**Eruption age** 8–15 August 1991 · **Mapped fallout** Both August falls · 29 minima, five ranges and 100 measured beds. [Dating reference](https://volcano.si.edu/volcano.cfm?vn=358057&vtab=Eruptions)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991/Single) · **3.279 km³** · 138 sections, including 101 complete logs and 37 lower bounds. The segmented exponential beyond 4.76 cm contributes 23.6%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

1 section supplies no usable sequence bound.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 96 / 96 | 0.348 | 0.388 |
| Spatial blocks · minimum | 37 / 37 | 0.732 | 1.150 |
| Spatial blocks · range | 5 / 5 | 1.523 | 1.718 |
| Outer quarter · measured | 23 / 23 | 0.412 | 0.550 |
| Outer quarter · minimum | 8 / 8 | 0.145 | 0.633 |
| Outer quarter · range | 3 / 3 | 0.892 | 2.672 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.

### Joint SPS by phase

The primary joint SPS fit uses bed constraints as well as section totals and bounds. Add only individual components. Summed maps already include their members.

Unassigned excess with sparse beds (I). The same field can carry those beds and other unresolved fallout. Their individual volumes are unknown.

| Interactive layer | Bulk km³ | Beyond the join |
|---|---:|---:|
| [Joint sum with excess and sparse beds](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991/Joint) | 7.632 | 80.6% |
| [Mapped phases subtotal](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991/Subtotal) | 1.231 | 16.4% |
| [II-A+II-B+II-C+II-late](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991/II-A%2BII-B%2BII-C%2BII-late) | 1.231 | 16.4% |
| [Unassigned excess with sparse beds](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991/Unassigned) | 6.402 | 92.9% |

All 101 complete sections constrained unassigned fallout. 99 supplied positive differences for the initial shape. The proposed change did not improve the regularized joint fit. The sparse constraints left the fitted excess unchanged. The 10 cm northeast bed constrains Phase I alone at an approximate location. The Río Ibáñez interval constrains Phase II alone. Sparse Phase I controls and extrapolated tails make the joint estimate especially uncertain.

[Sparse-bed accounting](../../docs/methods/known-beds.md) · Local reserves do not add a second volume.

The joint section fit adjusted reach and amounts. Select section totals on a phase map to see each contribution.

The soft volume range is 1.64–6.559 km³, based on the whole-section single field (3.279 km³). It applies once to the sum.

**Extrapolation warning.** The sum is 2.33 times the reference and falls outside this range.

| Measured sections | Scored / eligible | Joint error | Single-field error |
|---|---:|---:|---:|
| Spatial blocks | 96 / 96 | 0.445 | 0.388 |
| Outer quarter | 23 / 23 | 0.478 | 0.550 |

Mean absolute log errors use matched withheld sections and refitted controls. These development scores cannot validate individual contributions. [Joint method](../../docs/methods/joint-sps.md) · [Volumes](../../comparisons/joint-volumes.csv) · [Prediction and coverage](../../comparisons/joint-scores.csv)


## Source survey comparison

Both August falls · 29 minima, five ranges and 100 measured beds

The uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 134 observations · **4.073 km³ of bulk fallout** includes 2.229 km³ inside the 2 cm isopach and 1.844 km³ (45.3%) in the segmented exponential tail. The quarter-perimeter screen retains 20 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 4.061 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 4.073 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/hudson-1991-fissure-reported.csv) · [Fitting CSV](../../data/inputs/hudson-1991-fissure-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991) · [Field provenance](../../data/audits/hudson-1991/fissure-provenance.json) · [Field audit and sensitivity](../../data/audits/hudson-1991/PHASES.md)

[Phase observations](../../data/inputs/hudson-1991-phases.csv) · [139 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 101 complete, 38 partial

The 2 cm outline encloses 125 of 134 survey sites. The southeastern lobe gives about 7.5 cm across the six CCL3 grass pits. The sharp local variability and possible flooding at two pits limit interpretation. A sector proxy locates the northeast Phase I minimum. Distal support is sparse. **Sparse training data required radial predictions in 1 held-out fold.**

The 2 cm outer contour encloses 125 of 134 accepted records. The largest gap between station bearings spans 192.7° clockwise from 169.1°. It accounts for **0.147 km³ (3.6%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 486 cm at the vent. The nearest accepted site is 11.6 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 100 | 0.589 | 94.7% | 29 | 1.498 | 0.350 |
| Quadrants | 100 | 2.650 | 97.0% | 29 | 1.904 | 2.621 |
| Outer distance band | 26 | 0.925 | 76.9% | 5 | 1.280 | 0.424 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 8.329 | 4.146 | 15 | 15 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 3.4 and 30 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
