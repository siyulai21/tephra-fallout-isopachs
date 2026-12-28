# Lower Pumice 2 (Santorini, Greece)

**Eruption age** 176.7 ± 0.6 ka · **Mapped fallout** LP2-A precursor and Plinian falls, with marine V-1 ash. [Dating reference](https://doi.org/10.1016/j.earscirev.2019.102964)

The heading describes the source survey. The primary reconstruction uses the full section register.

## Primary reconstruction

[Whole-section single field](https://siyulai21.github.io/tephra-fallout-isopachs/#lower-pumice-2/Single) · **3.179 km³** · 21 sections, including 20 complete logs and 1 lower bound. The segmented exponential beyond 45.3 cm contributes 47.6%.

The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.

| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |
|---|---:|---:|---:|
| Spatial blocks · measured | 19 / 19 | 0.604 | 0.956 |
| Spatial blocks · minimum | 1 / 1 | 0.539 | 0.539 |
| Spatial blocks · range | 1 / 1 | 0.495 | 0.495 |
| Outer quarter · measured | 5 / 5 | 1.993 | 4.613 |
| Outer quarter · range | 1 / 1 | 1.832 | 3.492 |

Errors average absolute log distance to the measurement or admissible range. The two columns compare the same fitted shape before and after area extrapolation. These are development comparisons.


## Source survey comparison

[Open the survey map](https://siyulai21.github.io/tephra-fallout-isopachs/#lower-pumice-2/Survey) · LP2-A precursor and Plinian falls, with marine V-1 ash

The figure, uncertainty, geological review and sensitivity tests below apply to this survey target.

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 21 observations · **3.054 km³ of bulk fallout** includes 1.618 km³ inside the 45.3 cm isopach and 1.436 km³ (47.0%) in the segmented exponential tail. The quarter-perimeter screen retains 19 ranks. The outermost 9 set the initial slope. A single exponential fitted over one doubling gives 2.947 km³. Outside that anchor each line follows the native SPS contour enclosing the area required by the segmented law. Integrating the mapped field gives 3.054 km³. The station table separates the native fit from this continuation. Withheld scores evaluate the native fit.

[Reported CSV](../../data/inputs/lower-pumice-2-anafi-reported.csv) · [Fitting CSV](../../data/inputs/lower-pumice-2-anafi-fitting.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#lower-pumice-2) · [Field provenance](../../data/audits/lower-pumice-2/anafi-provenance.json) · [Field audit and sensitivity](../../data/audits/lower-pumice-2/anafi.md)

[Phase observations](../../data/inputs/lower-pumice-2-phases.csv) · [21 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 20 complete, 1 partial

The 32 cm outline encloses 19 of 21 sites. The eastern lobe reaches Anafi. Prassa has strong leverage and omitting KL51 reduces the survey volume by about a fifth. The much thinner distal ash has little direct support.

![Lower Pumice 2 (Santorini, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 32 cm outer contour encloses 19 of 21 accepted records. The largest gap between station bearings spans 140.8° clockwise from 206.3°. It accounts for **0.0382 km³ (1.3%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 2.81e+03 cm at the vent. The nearest accepted site is 2.91 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 6/6 | 6 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 19 | 1.611 | 95.0% | 1 | 3.108 | 0.989 |
| Quadrants | 19 | 1.919 | 87.5% | 1 | 3.065 | 0.998 |
| Outer distance band | 5 | 2.028 | 100.0% | 0 | — | 2.039 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Native SPS integral | Fitted segments (comparison) | Power law | Weibull |
|---:|---:|---:|---:|
| 32.41 | 3.176 | 183.6 | 3.827 |

All volumes are bulk km³ for the named target. The native pointwise quartile maps integrate to 11 and 159 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Native median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
