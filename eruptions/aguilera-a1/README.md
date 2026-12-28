# Aguilera, A1 eruption (Chile)

**Eruption age** c. 3.2 cal ka BP · **Mapped fallout** Aguilera A1, whole primary fall in southern Patagonia. [Dating reference](https://doi.org/10.1016/j.quascirev.2019.06.001)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#aguilera-a1/Single) · **6.124 km³** · 20 sections, including 20 complete logs and 0 lower bounds. The segmented exponential beyond 0.5 cm contributes 26.9%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

The outer contour encloses 14 of 20 sections.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 15 / 15 | 0.801 | 0.987 |
| Spatial blocks · range | 4 / 4 | 0.535 | 0.621 |
| Spatial blocks · upper | 1 / 1 | 0.000 | 0.000 |
| Outer quarter · measured | 2 / 2 | 1.576 | 1.911 |
| Outer quarter · range | 3 / 3 | 0.184 | 0.749 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#aguilera-a1/Survey) · Aguilera A1, whole primary fall in southern Patagonia

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 20 observations · **6.125 km³ of bulk fallout** includes 4.48 km³ inside the 0.5 cm isopach and 1.645 km³ (26.9%) in the segmented exponential tail. The extended-perimeter screen retains 16 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 5.763 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 6.125 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/aguilera-a1-chiquita-reported.csv) · [Fitting CSV](../../data/inputs/aguilera-a1-chiquita-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#aguilera-a1) · [Field provenance](../../data/audits/aguilera-a1/chiquita-provenance.json) · [Field audit and sensitivity](../../data/audits/aguilera-a1/CHIQUITA.md)

[Phase observations](../../data/inputs/aguilera-a1-phases.csv) · [20 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 20 complete, 0 partial

The 0.5 cm outline encloses 14 of 20 sites. The broad eastern lobe has sparse support near the Atlantic. Laguna Chiquita extends coverage northward as a mixed-bed ceiling. The two outer measured sites have high withheld error. **Limited contour support (extended-perimeter). The 0.5 cm line encloses only 14/20 records.**

![Aguilera, A1 eruption (Chile) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 0.5 cm outer contour encloses 14 of 20 accepted records. The largest gap between station bearings spans 219.6° clockwise from 168.3°. It accounts for **0.264 km³ (4.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 11.3 cm at the vent. The nearest accepted site is 68 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 15 | 1.780 | 95.0% | 0 | — | 1.808 |
| Quadrants | 4 | 1.775 | 100.0% | 0 | — | 1.915 |
| Outer distance band | 2 | 2.902 | 100.0% | 0 | — | 4.384 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 11.6 | 5.863 | 43.77 | 5.439 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 4.48 and 37.4 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
