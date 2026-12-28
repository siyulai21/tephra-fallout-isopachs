# Fuji, Ōmuroyama–Katabutayama eruption (Japan)

**Eruption age** c. 3 ka · **Mapped fallout** Ōmuro scoria and ash, units I–IV and undivided local fallout. [Dating reference](https://doi.org/10.1029/2020GC009544)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-omuro/Single) · **0.2196 km³** · 39 sections, including 34 complete logs and 5 lower bounds. The segmented exponential beyond 16 cm contributes 16.9%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 34 / 34 | 0.385 | 0.418 |
| Spatial blocks · minimum | 5 / 5 | 0.159 | 0.159 |
| Outer quarter · measured | 8 / 8 | 0.352 | 0.353 |
| Outer quarter · minimum | 2 / 2 | 0.000 | 0.000 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-omuro/Survey) · Ōmuro scoria and ash, units I–IV and undivided local fallout

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 39 observations · **0.1814 km³ of bulk fallout** includes 0.1479 km³ inside the 16 cm isopach and 0.03345 km³ (18.4%) in the segmented exponential tail. The extended-perimeter screen retains 17 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.1755 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.1814 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/fuji-omuro-reported.csv) · [Fitting CSV](../../data/inputs/fuji-omuro-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-omuro) · [Field provenance](../../data/audits/fuji-omuro/provenance.json) · [Field audit and sensitivity](../../data/audits/fuji-omuro/README.md)

[Phase observations](../../data/inputs/fuji-omuro-phases.csv) · [39 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 34 complete, 5 partial

The narrow southern transect and eastern trenches support an eastward blanket, but leave 232° of bearings unsampled. Around the cones the 256 cm loop encloses both the 705 cm east section and the 376 cm Tsugaoyama minimum. It also encloses GS-FJ-43′ at just 147 cm. One source point cannot separate the two vents. At intermediate range the southern fringe is too thin at both Narusawa sections (5–6 cm mapped against 14–18 cm). At full extent the 32 cm line falls short of GS-FJ-52 and 54. Dropping the seven northeastern trenches shortens its longest radius from 14.4 to 12.8 km and reduces volume to 0.157 km³. Omitting the five minima raises volume to 0.196 km³. The broad north side and the continuation beyond the 16 cm anchor are poorly constrained. The quadrant test predicts only 59 cm at the 705 cm section despite covering it with a very wide interval. Use the map for regional scale only. **Limited contour support (extended-perimeter).**

![Fuji, Ōmuroyama–Katabutayama eruption (Japan) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 8 cm outer contour encloses 37 of 39 accepted records. The largest gap between station bearings spans 232.4° clockwise from 170.3°. It accounts for **0.0179 km³ (9.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 635 cm at the vent. The nearest accepted site is 1.09 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 34 | 0.985 | 100.0% | 5 | 0.666 | 0.473 |
| Quadrants | 34 | 1.743 | 100.0% | 5 | 1.280 | 1.137 |
| Outer distance band | 8 | 1.025 | 100.0% | 2 | 0.556 | 0.546 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.3117 | 0.1789 | 0.5873 | 0.1707 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.156 and 0.979 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
