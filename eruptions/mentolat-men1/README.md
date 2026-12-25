# Mentolat MEN1 (Patagonia, Chile)

**Eruption age** 7.69 cal ka BP · **Mapped fallout** Whole MEN1 primary fall, including the graded pumice and scoria where preserved. [Dating reference](https://doi.org/10.5027/andgeoV43n1-a01)

## Primary reconstruction

**[Angular Reach + gap and flank thinning](../../docs/methods/regional-flanks.md)** · 17 observations · **8.728 km³** of bulk fallout on the median map.

[Reported CSV](../../data/inputs/mentolat-men1-reported.csv) · [Fitting CSV](../../data/inputs/mentolat-men1-fitting.csv) · [Observation atlas and site index](observations/README.md) · [Field provenance](../../data/audits/mentolat-men1/provenance.json) · [Field audit and sensitivity](../../data/audits/mentolat-men1/README.md)

[Phase observations](../../data/inputs/mentolat-men1-phases.csv) · [17 sections](../../docs/NEW_ERUPTION.md#section-completeness) · 16 complete, 1 partial

The estimated bulk volume depends strongly on two road cuts. The 16 cm loop misses T-03 (18 cm of graded pumice and scoria) and encloses the 15 cm Simpson bed. Removing the tentative T-03 correlation lowers volume by 39% on a common coarse grid. The Aysén core fits its 7–9 cm interval. The 2 cm line misses four southern beds and the 1 cm line extends southeast to 556 km, far beyond the last record at 315 km. About 74% of volume lies outside the station hull and 44% beyond the farthest site. Lake focusing and uncertain correlations add uncertainty. All three measured beds in the northeastern quadrant fall outside their withheld 95% intervals. The power-law tail diverges on an infinite plane. **The 267.0° survey gap activates an upwind-thinning prior. Wind direction remains uncertain. The fitted axis has forward observations where flank thinning begins. A survey boundary could also explain the empty flank. The 1 cm line encloses only 14/17 records.**

![Mentolat MEN1 (Patagonia, Chile) at full, proximal and intermediate scales](results/angular-reach+regional-flanks/deposit.png)

The 1 cm outer contour encloses 14 of 17 accepted records. The largest gap between station bearings spans 267.0° clockwise from 172.8°. It accounts for **0.74 km³ (8.5%)** of the median map. This is extrapolation. A survey gap gives no evidence of zero deposition or wind direction.

### Geometry and prediction

The median grid peaks at 40.8 cm 4.2 km from the vent at 142.5° clockwise from north. The nearest accepted site is 51.9 km from this peak. Check the [station predictions](results/angular-reach+regional-flanks/sites.csv) before interpreting a maximum between sites.

| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|---:|
| Displayed | 5/5 | 5 | 0 (0) | 0 (0) | 0 (0) |
| 0.1, 0.25, 0.5 cm | 3/3 | 3 | 0 (0) | 0 (0) | 0 (0) |

Bends at the [2% contour scale](../../docs/ADDING_METHOD.md#quantifying-contour-shape) count once per continuous turn, with affected levels in parentheses. Deep inward bends also count toward ≥20°. [All scales and station conflicts](results/angular-reach+regional-flanks/support.json) · [Each contour and its field support](results/angular-reach+regional-flanks/README.md#shape-and-field-support)

| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 15 | 1.250 | 100.0% | 0 | — |
| Quadrants | 15 | 4.316 | 50.0% | 0 | — |
| Outer distance band | 5 | 0.662 | 100.0% | 0 | — |

Scores average populated folds equally. Coverage tests individual measurements. Minima are separate exceedance events. These are development tests. [Held-out predictions](results/angular-reach+regional-flanks/folds.csv) · [Fit diagnostics](results/angular-reach+regional-flanks/report.json) · [Map checks](results/angular-reach+regional-flanks/deposit.json)

### How much depends on the thinning law?

| Median map | Exponential segments | Power law | Weibull |
|---:|---:|---:|---:|
| 8.728 | 7.556 | 21.59 | 7.883 |

All volumes are bulk km³ for the named target. The pointwise quartile maps integrate to 4.64 and 18 km³. The model supplies no joint volume interval. The three extrapolations use the **site-brackets-only** contour selection. They illustrate sensitivity to assumptions beyond the survey.

![Thickness and square root of area for the primary reconstruction](results/angular-reach+regional-flanks/volume-methods/thickness-area.png)

[Primary volume and validation table](results/principal-volumes.csv) · [All thinning laws and screens](results/angular-reach+regional-flanks/volume-methods/volume-methods.csv) · [Median grid](results/angular-reach+regional-flanks/median-grid.npz) · [Reconstruction files](results/angular-reach+regional-flanks/README.md)
