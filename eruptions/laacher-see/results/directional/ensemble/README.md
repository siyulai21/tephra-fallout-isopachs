# Laacher See (ca. 13 ka), primary airfall · fixed-direction ensemble

**16.4 km³ of bulk fallout** is the whole-Earth integral of the median thickness map below. The conditional 95% volume interval is **14.0–23.9 km³**.

The measured triangles contain **3.4 km³** (20.5%) of the median map. The remaining volume depends on how thickness continues through gaps, toward the vent and beyond the sites. Each mapped contour encloses the median thickness level. Lobes and holes can remain separate.

![Measured-bracketed median fragments and expanded median isopachs](isopachs.png)

The star marks the supplied vent. Its median thickness is 344.2 cm. The largest median thickness on the two display grids is 499.3 cm at a source distance of 3.7 km. The evidence panel contains 13 measured-bracketed triangle and level pairs. The right panel includes conditional continuation.

![Local median thickness and pointwise 95% uncertainty](local.png)

![Median thickness over the Earth](world.png)

## Direction and observational support

| Direction | Exact rows | Bounds | Median-map volume (km³) | Conditional 95% volume interval (km³) |
|---|---:|---:|---:|---:|
| N | 2 | 0 | 0.3 | 0.2–1.1 |
| NE | 36 | 29 | 4.5 | 3.7–6.4 |
| E | 10 | 7 | 5.6 | 3.6–11.4 |
| SE | 10 | 4 | 2.5 | 1.8–4.0 |
| S | 21 | 1 | 2.2 | 1.6–3.1 |
| SW | 5 | 8 | 0.7 | 0.5–1.7 |
| W | 1 | 1 | 0.3 | 0.2–0.6 |
| NW | 1 | 0 | 0.3 | 0.2–0.5 |

| Domain | Median-map volume (km³) | Conditional 95% volume interval (km³) |
|---|---:|---:|
| Measured triangles | 3.4 | 2.5–4.8 |
| Transition at triangle edges | 4.0 | 3.3–5.3 |
| Proximal background | 0.0 | 0.0–0.0 |
| Background between sampled radii | 8.6 | 6.9–13.2 |
| Distal background | 0.4 | 0.1–3.0 |

The median-map entries add to its global volume before rounding. Each simulated deposit uses one structure everywhere. Pointwise thickness bounds describe uncertainty at a location. The volume interval comes from integrating each complete field.

## Assumptions and weights

| Fan half-width | Additional fan in largest distal gap | Predictive weight | Conditional 95% volume interval (km³) | Fit and mass checks |
|---:|---|---:|---:|---|
| 22.5° | Absent from this structure | 15.5% | 13.8–21.2 | passed |
| 45° | Absent from this structure | 16.8% | 14.2–26.0 | passed |
| 90° | Absent from this structure | 11.9% | 15.4–23.9 | passed |
| 22.5° | Possible | 14.8% | 13.5–21.2 | passed |
| 45° | Possible | 23.0% | 13.7–26.7 | passed |
| 90° | Possible | 18.0% | 14.8–22.8 | passed |

Equal weights give a median-map volume of **16.5 km³**. Restricting to the three structures without an extra fan gives **16.6 km³**. Allowing an extra fan in all three gives **16.3 km³**. These possibilities share the same observations. A fan missed entirely by sampling remains weakly identified.

Independent calibration cases with usable folds were mazama, tambora, aso-4, b-tm, ytt, minoan. Weights describe held-out thickness prediction. They depend on the small eruption catalogue.

## Validation and numerical checks

| Held-out design | Rows scored | Ensemble score ↓ | Equal weights ↓ | Single reference ↓ | Exact-site 95% coverage |
|---|---:|---:|---:|---:|---:|
| Geographic | 136/136 | 2.622 | 2.598 | 2.951 | 67.4% |
| Quadrants | 136/136 | 2.961 | 2.910 | 5.337 | 43.0% |

Geographic sampling warnings occurred in folds 2. All four folds produced predictions.

Quadrants sampling warnings occurred in folds 0, 2. All four folds produced predictions.

All six full-data structures passed their numerical checks. The whole-Earth spatial check passed using 16,384 points in each of two scrambles. The interleaved posterior-draw check passed (largest change 0.1%). The resolved isopach-area split checks passed. The independent same-fields mean-integral discrepancy was 0.00%.

The shared complete-contour audit found **0 qualifying policies out of 3**. The conditional global estimate remains sensitive to preservation, source-region thickness, distal thinning and possible unseen fans.

[Numerical report, fold identities and weight sensitivity](report.json) · [Complete contour decisions](complete-contour-audit.json) · [All fragment decisions](fragment-decisions.csv) · [Mapped fragment vertices](supported-fragments.csv) · [Held-out predictions](heldout.csv)

[Reconstruct the median field](map-fields.npz) · [Map grids and pointwise quantiles](median-grids.npz) · [Joint volume by chain, support class and compass sector](coherent-mass.npz) · [Checksums](artifacts.json)
