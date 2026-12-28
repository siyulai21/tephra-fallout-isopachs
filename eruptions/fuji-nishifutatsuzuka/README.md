# Fuji, Nishifutatsuzuka eruption (Japan)

**Eruption age** c. 550 cal CE · **Mapped fallout** Full Nft scoria fall above Akatsuka, excluding Akatsuka-nishi spatter. [Dating reference](https://doi.org/10.9795/bullgsj.71.517)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-nishifutatsuzuka/Single) · **0.01387 km³** · 15 sections, including 15 complete logs and 0 lower bounds. The segmented exponential beyond 4.76 cm contributes 66.2%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 13 / 13 | 0.609 | 0.747 |
| Spatial blocks · range | 2 / 2 | 0.000 | 0.000 |
| Outer quarter · measured | 3 / 3 | 0.444 | 0.861 |
| Outer quarter · range | 1 / 1 | 0.152 | 0.751 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-nishifutatsuzuka/Survey) · Full Nft scoria fall above Akatsuka, excluding Akatsuka-nishi spatter

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 15 observations · **0.01387 km³ of bulk fallout** includes 0.004694 km³ inside the 4.76 cm isopach and 0.009173 km³ (66.2%) in the segmented exponential tail. The sparse-brackets screen retains 10 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 0.01348 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 0.01387 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/fuji-nishifutatsuzuka-reported.csv) · [Fitting CSV](../../data/inputs/fuji-nishifutatsuzuka-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#fuji-nishifutatsuzuka) · [Field provenance](../../data/audits/fuji-nishifutatsuzuka/provenance.json) · [Field audit and sensitivity](../../data/audits/fuji-nishifutatsuzuka/README.md)

[Phase observations](../../data/inputs/fuji-nishifutatsuzuka-phases.csv) · [15 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 15 complete, 0 partial

Four nested contours extend east to southeast, farthest at 99.5°. The proximal map smooths Makuiwa from 40 to 25 cm. Dropping that section more than doubles bulk volume to 0.0286 km³. At intermediate scale the 16 cm line misses the 20 cm section under Akatsuka-nishi, while the 8 cm line encloses the 4 cm beds at GS-FJ-21 and GS-FJ-23. At full extent the 4 cm line just misses the 4 cm Umagaeshi bed and the 2 cm line encloses both historical ranges. Sparse western coverage leaves the width uncertain. The 66% extrapolated share and unstable power and Weibull tails limit the volume estimate. Only the northeastern quadrant supports independent testing. **Limited contour support (sparse-brackets). More than half of the estimate depends on extrapolation.**

![Fuji, Nishifutatsuzuka eruption (Japan) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 2 cm outer contour encloses 15 of 15 accepted records. The largest gap between station bearings spans 251.7° clockwise from 159.7°. It accounts for **0.0022 km³ (15.8%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 38.5 cm at the vent. The nearest accepted site is 0.971 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 4/4 | 4 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 13 | 1.221 | 100.0% | 0 | — | 0.640 |
| Quadrants | 5 | 1.306 | 100.0% | 0 | — | 0.796 |
| Outer distance band | 3 | 1.033 | 100.0% | 0 | — | 0.443 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 0.01138 | 0.01391 | 34.33 | 34.33 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 0.00635 and 0.0285 km³. The model supplies no joint volume interval. The three alternatives use the **sparse-brackets** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
