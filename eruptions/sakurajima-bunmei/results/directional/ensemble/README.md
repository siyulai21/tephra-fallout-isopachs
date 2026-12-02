# Sakurajima Bunmei (1471–1476), P3 airfall · fixed-direction ensemble

**0.6 km³ of bulk fallout** is the whole-Earth integral of the median thickness map below. The conditional 95% volume interval is **0.5–2.8 km³**.

The measured triangles contain **0.0 km³** (5.0%) of the median map. The remaining volume depends on how thickness continues through gaps, toward the vent and beyond the sites. Each mapped contour encloses the median thickness level. Lobes and holes can remain separate.

![Measured-bracketed median fragments and expanded median isopachs](isopachs.png)

The star marks the supplied vent. Its median thickness is 1,371.8 cm. The largest median thickness on the two display grids is 1,371.8 cm at a source distance of 0.0 km. The evidence panel contains 15 measured-bracketed triangle and level pairs. The right panel includes conditional continuation.

![Local median thickness and pointwise 95% uncertainty](local.png)

![Median thickness over the Earth](world.png)

## Direction and observational support

| Direction | Exact rows | Bounds | Median-map volume (km³) | Conditional 95% volume interval (km³) |
|---|---:|---:|---:|---:|
| N | 11 | 0 | 0.1 | 0.0–0.1 |
| NE | 43 | 5 | 0.2 | 0.1–0.2 |
| E | 39 | 3 | 0.1 | 0.1–0.2 |
| SE | 1 | 0 | 0.0 | 0.0–0.1 |
| S | 0 | 0 | 0.0 | 0.0–0.1 |
| SW | 0 | 0 | 0.1 | 0.0–1.6 |
| W | 0 | 0 | 0.0 | 0.0–0.5 |
| NW | 11 | 0 | 0.1 | 0.0–0.1 |

| Domain | Median-map volume (km³) | Conditional 95% volume interval (km³) |
|---|---:|---:|
| Measured triangles | 0.0 | 0.0–0.0 |
| Transition at triangle edges | 0.1 | 0.1–0.1 |
| Proximal background | 0.1 | 0.1–0.2 |
| Background between sampled radii | 0.4 | 0.3–1.4 |
| Distal background | 0.0 | 0.0–1.1 |

The median-map entries add to its global volume before rounding. Each simulated deposit uses one structure everywhere. Pointwise thickness bounds describe uncertainty at a location. The volume interval comes from integrating each complete field.

## Assumptions and weights

| Fan half-width | Additional fan in largest distal gap | Predictive weight | Conditional 95% volume interval (km³) | Fit and mass checks |
|---:|---|---:|---:|---|
| 22.5° | Absent from this structure | 15.5% | 0.5–0.8 | passed |
| 45° | Absent from this structure | 16.8% | 0.5–0.8 | passed |
| 90° | Absent from this structure | 11.9% | 0.5–0.8 | passed |
| 22.5° | Possible | 14.8% | 0.5–2.2 | passed |
| 45° | Possible | 23.0% | 0.5–5.1 | passed |
| 90° | Possible | 18.0% | 0.6–4.8 | passed |

Equal weights give a median-map volume of **0.6 km³**. Restricting to the three structures without an extra fan gives **0.6 km³**. Allowing an extra fan in all three gives **0.7 km³**. These possibilities share the same observations. A fan missed entirely by sampling remains weakly identified.

Independent calibration cases with usable folds were mazama, tambora, aso-4, b-tm, ytt, minoan. Weights describe held-out thickness prediction. They depend on the small eruption catalogue.

## Validation and numerical checks

| Held-out design | Rows scored | Ensemble score ↓ | Equal weights ↓ | Single reference ↓ | Exact-site 95% coverage |
|---|---:|---:|---:|---:|---:|
| Geographic | 113/113 | 1.662 | 1.667 | 1.630 | 84.8% |
| Quadrants | 113/113 | 2.529 | 2.526 | 2.604 | 95.2% |

Geographic sampling warnings occurred in zero folds. All four folds produced predictions.

Quadrants sampling warnings occurred in zero folds. Unscored folds were 2 (empty).

All six full-data structures passed their numerical checks. The whole-Earth spatial check passed using 65,536 points in each of two scrambles. The interleaved posterior-draw check passed (largest change 0.1%). The resolved isopach-area split checks passed. The independent same-fields mean-integral discrepancy was 0.00%.

The shared complete-contour audit found **0 qualifying policies out of 3**. The conditional global estimate remains sensitive to preservation, source-region thickness, distal thinning and possible unseen fans.

[Numerical report, fold identities and weight sensitivity](report.json) · [Complete contour decisions](complete-contour-audit.json) · [All fragment decisions](fragment-decisions.csv) · [Mapped fragment vertices](supported-fragments.csv) · [Held-out predictions](heldout.csv)

[Reconstruct the median field](map-fields.npz) · [Map grids and pointwise quantiles](median-grids.npz) · [Joint volume by chain, support class and compass sector](coherent-mass.npz) · [Checksums](artifacts.json)
