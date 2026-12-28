# Aguilera, A1 eruption (Chile)

**Eruption age** c. 3.2 cal ka BP · **Mapped fallout** Aguilera A1, whole primary fall in southern Patagonia. [Dating reference](https://doi.org/10.1016/j.quascirev.2019.06.001)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#aguilera-a1/Single) · **6.425 km³** · 19 sections, including 19 complete logs and 0 lower bounds. The segmented exponential beyond 0.5 cm contributes 27.0%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. Missing beds remain uncertain.

The outer contour encloses 13 of 19 sections.

| Single field · held-out evidence | Scored / eligible | Initial error | Fitted error |
|---|---:|---:|---:|
| Spatial blocks · measured | 15 / 15 | 1.109 | 1.109 |
| Spatial blocks · range | 4 / 4 | 0.241 | 0.241 |
| Outer quarter · measured | 2 / 2 | 1.837 | 1.837 |
| Outer quarter · range | 3 / 3 | 0.685 | 0.685 |

Errors average absolute log distance to the measurement or admissible range. The initial field uses the same sections with minima at their thresholds. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#aguilera-a1/Survey) · Aguilera A1, whole primary fall in southern Patagonia

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 19 observations · **6.427 km³ of bulk fallout** includes 4.689 km³ inside the 0.5 cm isopach and 1.738 km³ (27.0%) in the segmented exponential tail. The extended-perimeter screen retains 16 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 6.04 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 6.427 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/aguilera-a1-reported.csv) · [Fitting CSV](../../data/inputs/aguilera-a1-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#aguilera-a1) · [Field provenance](../../data/audits/aguilera-a1/provenance.json) · [Field audit and sensitivity](../../data/audits/aguilera-a1/README.md)

[Phase observations](../../data/inputs/aguilera-a1-phases.csv) · [19 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 19 complete, 0 partial

All four loops close smoothly. The closest bed lies 68 km from the vent, leaving the inner slopes unconstrained. Around Lago Argentino the map gives 7.0–7.5 cm at the two 10 cm beds and puts 2 cm Vega Ñandú inside the 4 cm line. At intermediate scale both 1 cm Escondida and 0.5 cm eastern Skyring fall outside the 0.5 cm loop. At full scale the loop reaches 698 km east, far into the Atlantic beyond the stations. Removing Cardiel alone shortens the longest 1 cm radius from 524 to 464 km and lowers bulk volume to 5.25 km³. No station samples 229° of bearings. Withholding the outer band predicts under 0.01 cm at both measured beds despite full coverage by very broad intervals. Use the regional eastward pattern cautiously. Neither the offshore reach nor the 27% extrapolated tail has direct field control. **Limited contour support (extended-perimeter). The 0.5 cm line encloses only 13/19 records.**

![Aguilera, A1 eruption (Chile) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 0.5 cm outer contour encloses 13 of 19 accepted records. The largest gap between station bearings spans 228.9° clockwise from 168.3°. It accounts for **0.352 km³ (5.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 11.1 cm at the vent. The nearest accepted site is 68 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 15 | 1.223 | 100.0% | 0 | — | 0.852 |
| Quadrants | 4 | 1.775 | 100.0% | 0 | — | 1.915 |
| Outer distance band | 2 | 2.916 | 100.0% | 0 | — | 4.444 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 10.62 | 6.141 | 47.87 | 5.695 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 4.26 and 32.7 km³. The model supplies no joint volume interval. The three alternatives use the **extended-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
