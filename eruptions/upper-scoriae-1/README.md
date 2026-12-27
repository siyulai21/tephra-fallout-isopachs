# Upper Scoriae 1 (Santorini, Greece)

**Eruption age** 80.8 ± 2.9 ka · **Mapped fallout** Both US1-A pumice falls and undifferentiated marine ash. [Dating reference](https://doi.org/10.1016/j.earscirev.2019.102964)

## Primary reconstruction

**[Steered Phase Shapes](../../docs/methods/steered-single-field.md)** · 42 observations · **5.219 km³ of bulk fallout** includes 1.647 km³ inside the 16 cm isopach and 3.572 km³ (68.4%) in the exponential tail. The quarter-perimeter screen retains 15 ranks. The outermost 9 determine the slope. Limiting that fit to one doubling gives 7.88 km³.

[Reported CSV](../../data/inputs/upper-scoriae-1-reported.csv) · [Fitting CSV](../../data/inputs/upper-scoriae-1-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/upper-scoriae-1/provenance.json) · [Field audit and sensitivity](../../data/audits/upper-scoriae-1/README.md)

[Phase observations](../../data/inputs/upper-scoriae-1-phases.csv) · [42 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 6 complete, 36 partial

The 8 cm outline contains 41 sites, including KL49 with a 5 cm ceiling. Its 322 km reach SSW beyond Crete is untested. At 16 cm the map misses both thicker eastern beds. The intermediate view misses the northern U1593A minimum at 32 and 64 cm. Close to the vent the 128 cm contour misses the Phira quarry minimum. Only five measured beds test coverage. Removing the lone western core lowers bulk volume from 5.22 to 1.57 km³. Treat the long tail and 98.8% of the direct integral outside the survey hull as extrapolation. **More than half of the estimate depends on extrapolation.**

![Upper Scoriae 1 (Santorini, Greece) at full, proximal and intermediate scales](results/steered-phase-shapes/deposit.png)

The 8 cm outer contour encloses 41 of 42 accepted records. The largest gap between station bearings spans 87.6° clockwise from 274.2°. It accounts for **7.43 km³ (5.9%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 1.58e+03 cm at the vent. The nearest accepted site is 1.91 km from this peak. Check the [station predictions](results/steered-phase-shapes/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/steered-phase-shapes/support.json) · [Each contour and its field support](results/steered-phase-shapes/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ | Mean absolute log error ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Geographic blocks | 5 | 2.393 | 100.0% | 36 | 0.834 | 2.606 |
| Quadrants | 5 | 1.901 | 100.0% | 36 | 1.163 | 1.548 |
| Outer distance band | 5 | 3.851 | 100.0% | 5 | 1.244 | 8.144 |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/steered-phase-shapes/folds.csv) · [Fit diagnostics](results/steered-phase-shapes/report.json) · [Map checks](results/steered-phase-shapes/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 125 | 10.43 | 1319 | 1319 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 37.8 and 595 km³. The model supplies no joint volume interval. The three alternatives use the **quarter-perimeter** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/steered-phase-shapes/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/steered-phase-shapes/volume-methods/volume-methods.csv) · [Median grid](results/steered-phase-shapes/median-grid.npz) · [Reconstruction files](results/steered-phase-shapes/README.md)
