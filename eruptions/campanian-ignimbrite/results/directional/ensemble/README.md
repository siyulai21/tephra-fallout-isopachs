# Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall · fixed-direction ensemble

**346.1 km³ of bulk fallout** is the whole-Earth integral of the median thickness map below. The conditional 95% volume interval is **308.5–2,100.8 km³**.

The measured triangles contain **29.6 km³** (8.6%) of the median map. The remaining volume depends on how thickness continues through gaps, toward the vent and beyond the sites. Each mapped contour encloses the median thickness level. Lobes and holes can remain separate.

![Measured-bracketed median fragments and expanded median isopachs](isopachs.png)

The star marks the supplied vent. Its median thickness is 1,529.2 cm. The largest median thickness on the two display grids is 1,529.2 cm at a source distance of 0.0 km. The evidence panel contains 4 measured-bracketed triangle and level pairs. The right panel includes conditional continuation.

![Local median thickness and pointwise 95% uncertainty](local.png)

![Median thickness over the Earth](world.png)

## Direction and observational support

| Direction | Exact rows | Bounds | Median-map volume (km³) | Conditional 95% volume interval (km³) |
|---|---:|---:|---:|---:|
| N | 1 | 0 | 4.6 | 1.6–68.9 |
| NE | 28 | 1 | 160.8 | 124.3–323.9 |
| E | 66 | 0 | 109.6 | 72.6–514.0 |
| SE | 29 | 0 | 49.4 | 38.0–128.5 |
| S | 2 | 0 | 9.2 | 3.7–79.0 |
| SW | 1 | 0 | 4.8 | 2.3–192.1 |
| W | 0 | 0 | 5.2 | 1.4–1,114.1 |
| NW | 0 | 0 | 2.2 | 1.4–290.5 |

| Domain | Median-map volume (km³) | Conditional 95% volume interval (km³) |
|---|---:|---:|
| Measured triangles | 29.6 | 24.5–39.6 |
| Transition at triangle edges | 9.7 | 9.1–13.2 |
| Proximal background | 1.5 | 0.5–4.2 |
| Background between sampled radii | 246.1 | 223.4–932.2 |
| Distal background | 59.1 | 22.9–1,184.2 |

The median-map entries add to its global volume before rounding. Each simulated deposit uses one structure everywhere. Pointwise thickness bounds describe uncertainty at a location. The volume interval comes from integrating each complete field.

## Assumptions and weights

| Fan half-width | Additional fan in largest distal gap | Predictive weight | Conditional 95% volume interval (km³) | Fit and mass checks |
|---:|---|---:|---:|---|
| 22.5° | Absent from this structure | 15.5% | 328.9–1,180.9 | passed |
| 45° | Absent from this structure | 16.8% | 290.6–709.1 | passed |
| 90° | Absent from this structure | 11.9% | 310.8–760.5 | passed |
| 22.5° | Possible | 14.8% | 352.5–1,588.9 | passed |
| 45° | Possible | 23.0% | 306.0–2,316.2 | passed |
| 90° | Possible | 18.0% | 348.1–4,550.4 | passed |

Equal weights give a median-map volume of **344.6 km³**. Restricting to the three structures without an extra fan gives **349.8 km³**. Allowing an extra fan in all three gives **378.6 km³**. These possibilities share the same observations. A fan missed entirely by sampling remains weakly identified.

Independent calibration cases with usable folds were mazama, tambora, aso-4, b-tm, ytt, minoan. Weights describe held-out thickness prediction. They depend on the small eruption catalogue.

## Validation and numerical checks

| Held-out design | Rows scored | Ensemble score ↓ | Equal weights ↓ | Single reference ↓ | Exact-site 95% coverage |
|---|---:|---:|---:|---:|---:|
| Geographic | 128/128 | 2.168 | 2.147 | 3.796 | 73.2% |
| Quadrants | 128/128 | 3.255 | 3.275 | 4.164 | 75.6% |

Geographic sampling warnings occurred in zero folds. All four folds produced predictions.

Quadrants sampling warnings occurred in zero folds. Unscored folds were 3 (empty).

All six full-data structures passed their numerical checks. The whole-Earth spatial check passed using 16,384 points in each of two scrambles. The interleaved posterior-draw check passed (largest change 0.8%). The resolved isopach-area split checks passed. The independent same-fields mean-integral discrepancy was 0.01%.

The shared complete-contour audit found **0 qualifying policies out of 3**. The conditional global estimate remains sensitive to preservation, source-region thickness, distal thinning and possible unseen fans.

[Numerical report, fold identities and weight sensitivity](report.json) · [Complete contour decisions](complete-contour-audit.json) · [All fragment decisions](fragment-decisions.csv) · [Mapped fragment vertices](supported-fragments.csv) · [Held-out predictions](heldout.csv)

[Reconstruct the median field](map-fields.npz) · [Map grids and pointwise quantiles](median-grids.npz) · [Joint volume by chain, support class and compass sector](coherent-mass.npz) · [Checksums](artifacts.json)
