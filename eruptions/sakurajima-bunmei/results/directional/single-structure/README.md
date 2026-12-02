# Sakurajima Bunmei (1471–1476), P3 airfall single-structure directional sensitivity

**0.5–0.8 km³ of bulk fallout** under the common two-scale continuation with an inferred distal thinning law. This is the conditional 95% volume interval. A median **5.2%** of the volume lies inside retained measurement triangles. The remainder depends on extrapolation. The reference passed the sampling and integration checks.

![Supported isopach fragments and conditional continuation](isopachs.png)

The first map shades the interpolation footprint and shows 19 measured-bracketed line segments. The second map shows the geometric mean of posterior thickness with labelled contours. The panels deliberately use different extents: every observation is visible locally, while the continuation view expands around the 0.1 cm contour. Circles mark exact observations, triangles mark bounds, and the star marks the source. Volume comes from integration of each complete field to the antipode.

![Local thickness and latent uncertainty](local.png)

![Whole-Earth conditional continuation](world.png)

Local detail can cut contours at its window; longitude edges join in the whole-Earth view. Colours saturate below 0.1 cm and above the displayed upper limit. Fine coastlines supply context, not fitting evidence. [Display bounds, finite-grid edge check and posterior subset](map-display.json).

The displayed grid reaches 1,484.8 cm at a source distance of 0.0 km (background continuation). At the supplied vent it gives 1,484.8 cm. These are summaries of the fitted map.

## Where the volume comes from

| Region | Conditional 95% volume interval (km³) | Median fraction |
|---|---:|---:|
| Retained measurement triangles | 0.0–0.0 | 5.2% |
| Transition around triangle edges | 0.1–0.1 | 13.6% |
| Remaining area closer than the nearest exact site | 0.1–0.2 | 18.0% |
| Remaining area between the nearest and farthest exact sites | 0.3–0.5 | 60.2% |
| Remaining area beyond the farthest exact site | 0.0–0.0 | 2.4% |

The five regions exhaust the Earth in each draw.

![Volume by compass sector](directions.png)

| Bearing | Exact rows | Bounds | Exact rows in distal half | Footprint km² | Sector 95% volume interval (km³) |
|---|---:|---:|---:|---:|---:|
| N | 11 | 0 | 0 | 1 | 0.0–0.1 |
| NE | 43 | 5 | 31 | 54 | 0.1–0.2 |
| E | 39 | 3 | 22 | 76 | 0.1–0.2 |
| SE | 1 | 0 | 0 | 0 | 0.0–0.1 |
| S | 0 | 0 | 0 | 0 | 0.0–0.1 |
| SW | 0 | 0 | 0 | 0 | 0.0–0.1 |
| W | 0 | 0 | 0 | 0 | 0.0–0.1 |
| NW | 11 | 0 | 0 | 1 | 0.0–0.1 |

Octants span 45° centred on each compass bearing. Distal half refers to radius at or beyond the median distinct exact-site radius. The largest gap between distal bearings spans **313.6°** around **235.8°**. Measurements at the vent have no bearing. The explicit extra-fan sensitivity gives **0.5–5.1 km³**.

## Unmeasured proximal fallout

The nearest accepted site is 2.4 km from the vent. With a compact positive ash cap filling a source depression, the conditional 95% interval is **0.5–0.8 km³**. It vanishes exactly at every accepted measurement and bound. Its amplitude comes from the fitted source-background contrast and its mass is analytic. The cap-inclusive numerical checks passed. Other unobserved proximal deposits can differ. Its matched geographic score is 1.630, with 16 held-out rows inside a training cap.

Adding the measured sites, triangle vertices and a finer near-source search to the displayed grid gives a reference thickness maximum of 1484.8 cm, 0.0 km from the vent in background continuation. With the cap the highest candidate is 0.0 km from the vent. Both peak searches are finite. [Paired volume draws](source-cap.npz).

## Assumptions and validation

| Common policy | Conditional 95% volume interval (km³) | Numerical checks |
|---|---:|---|
| reference | 0.5–0.8 | pass |
| heavy tail | 2.7–6.4 | pass |
| fixed fourth power | 0.6–1.0 | pass |
| exponential | 0.5–0.7 | pass |
| light tail | 0.5–0.8 | pass |
| narrow fans | 0.5–0.8 | pass |
| broad fans | 0.5–0.8 | pass |
| possible missing fan | 0.5–5.1 | pass |
| strict footprint | 0.5–0.8 | pass |
| permissive footprint | 0.5–0.8 | pass |
| broader background | 0.5–0.7 | pass |
| longer transition | 0.5–0.7 | pass |
| stronger local departures | 0.5–0.8 | pass |

13/13 fits passed the parameter, volume and integration checks. The intervals condition on the fitted field family, sampling locations and deposit identification. Unknown fans, preservation bias and marine redistribution can move the true total outside them.

The matched buffered geographic score is **1.630** (lower is better). Its 95% predictive intervals cover **84.8%** of exact held-out measurements. The quadrant-deletion test scored 113/113 rows with an equal-quadrant score of 2.604. Both tests rebuild the geometry from training rows.

Geographic deletion used four clusters. 4/4 fitted folds passed sampling checks. Quadrant deletion used four compass quadrants. 3/3 fitted folds passed sampling checks. Unscored folds were 2 (empty).

The shared whole-contour audit found 0 policies with a qualifying band out of 3. Its record retains rejected contours, holes and geographic-deletion checks. [Complete contour audit](complete-contour-audit.json)

[Numerical report and fold identities](report.json) · [Every contour decision](isopach-fragments.csv) · [Held-out predictions](heldout.csv) · [Assumption estimates](estimates.csv) · [Joint parameter and node draws](posterior.npz) · [Sector and support mass by chain and draw](directional-mass.npz) · [All sensitivity volume draws](volume-draws.npz)
