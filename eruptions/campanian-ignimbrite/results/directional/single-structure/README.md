# Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall single-structure directional sensitivity

**290.8–709.2 km³ of bulk fallout** under the common two-scale continuation with an inferred distal thinning law. This is the conditional 95% volume interval. A median **8.2%** of the volume lies inside retained measurement triangles. The remainder depends on extrapolation. The reference passed the sampling and integration checks.

![Supported isopach fragments and conditional continuation](isopachs.png)

The first map shades the interpolation footprint and shows 4 measured-bracketed line segments. The second map shows the geometric mean of posterior thickness with labelled contours. The panels deliberately use different extents: every observation is visible locally, while the continuation view expands around the 0.1 cm contour. Circles mark exact observations, triangles mark bounds, and the star marks the source. Volume comes from integration of each complete field to the antipode.

![Local thickness and latent uncertainty](local.png)

![Whole-Earth conditional continuation](world.png)

Local detail can cut contours at its window; longitude edges join in the whole-Earth view. Colours saturate below 0.1 cm and above the displayed upper limit. Fine coastlines supply context, not fitting evidence. [Display bounds, finite-grid edge check and posterior subset](map-display.json).

The displayed grid reaches 1,595.2 cm at a source distance of 0.0 km (background continuation). At the supplied vent it gives 1,595.2 cm. These are summaries of the fitted map.

## Where the volume comes from

| Region | Conditional 95% volume interval (km³) | Median fraction |
|---|---:|---:|
| Retained measurement triangles | 24.4–38.0 | 8.2% |
| Transition around triangle edges | 9.1–12.7 | 3.0% |
| Remaining area closer than the nearest exact site | 0.5–4.4 | 0.4% |
| Remaining area between the nearest and farthest exact sites | 212.3–334.6 | 70.5% |
| Remaining area beyond the farthest exact site | 24.0–378.7 | 17.5% |

The five regions exhaust the Earth in each draw.

![Volume by compass sector](directions.png)

| Bearing | Exact rows | Bounds | Exact rows in distal half | Footprint km² | Sector 95% volume interval (km³) |
|---|---:|---:|---:|---:|---:|
| N | 1 | 0 | 0 | 0 | 2.8–9.9 |
| NE | 28 | 1 | 22 | 105,180 | 133.2–301.3 |
| E | 66 | 0 | 15 | 132,560 | 67.0–241.8 |
| SE | 29 | 0 | 25 | 143,402 | 37.9–128.4 |
| S | 2 | 0 | 0 | 0 | 4.3–78.6 |
| SW | 1 | 0 | 0 | 0 | 2.2–50.3 |
| W | 0 | 0 | 0 | 0 | 1.2–4.5 |
| NW | 0 | 0 | 0 | 0 | 1.2–4.5 |

Octants span 45° centred on each compass bearing. Distal half refers to radius at or beyond the median distinct exact-site radius. The largest gap between distal bearings spans **261.8°** around **273.3°**. Measurements at the vent have no bearing. The explicit extra-fan sensitivity gives **306.0–2,316.3 km³**.

## Unmeasured proximal fallout

The nearest accepted site is 6.9 km from the vent. With a compact positive ash cap filling a source depression, the conditional 95% interval is **290.8–709.2 km³**. It vanishes exactly at every accepted measurement and bound. Its amplitude comes from the fitted source-background contrast and its mass is analytic. The cap-inclusive numerical checks passed. Other unobserved proximal deposits can differ. Its matched geographic score is 3.796, with 34 held-out rows inside a training cap.

Adding the measured sites, triangle vertices and a finer near-source search to the displayed grid gives a reference thickness maximum of 1595.2 cm, 0.0 km from the vent in background continuation. With the cap the highest candidate is 0.0 km from the vent. Both peak searches are finite. [Paired volume draws](source-cap.npz).

## Assumptions and validation

| Common policy | Conditional 95% volume interval (km³) | Numerical checks |
|---|---:|---|
| reference | 290.8–709.2 | pass |
| heavy tail | 610.9–1,111.5 | pass |
| fixed fourth power | 361.1–664.8 | pass |
| exponential | 277.4–432.9 | pass |
| light tail | 303.8–520.1 | pass |
| narrow fans | 328.9–1,181.1 | pass |
| broad fans | 310.9–760.6 | pass |
| possible missing fan | 306.0–2,316.3 | pass |
| strict footprint | 287.0–712.8 | pass |
| permissive footprint | 295.6–667.6 | pass |
| broader background | 287.7–723.5 | pass |
| longer transition | 288.6–722.7 | pass |
| stronger local departures | 294.9–789.1 | pass |

13/13 fits passed the parameter, volume and integration checks. The intervals condition on the fitted field family, sampling locations and deposit identification. Unknown fans, preservation bias and marine redistribution can move the true total outside them.

The matched buffered geographic score is **3.796** (lower is better). Its 95% predictive intervals cover **66.9%** of exact held-out measurements. The quadrant-deletion test scored 128/128 rows with an equal-quadrant score of 4.164. Both tests rebuild the geometry from training rows.

Geographic deletion used four clusters. 4/4 fitted folds passed sampling checks. Quadrant deletion used four compass quadrants. 3/3 fitted folds passed sampling checks. Unscored folds were 3 (empty).

The shared whole-contour audit found 0 policies with a qualifying band out of 3. Its record retains rejected contours, holes and geographic-deletion checks. [Complete contour audit](complete-contour-audit.json)

[Numerical report and fold identities](report.json) · [Every contour decision](isopach-fragments.csv) · [Held-out predictions](heldout.csv) · [Assumption estimates](estimates.csv) · [Joint parameter and node draws](posterior.npz) · [Sector and support mass by chain and draw](directional-mass.npz) · [All sensitivity volume draws](volume-draws.npz)
