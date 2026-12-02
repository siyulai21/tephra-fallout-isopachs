# Laacher See (ca. 13 ka), primary airfall single-structure directional sensitivity

**14.2–26.0 km³ of bulk fallout** under the common two-scale continuation with an inferred distal thinning law. This is the conditional 95% volume interval. A median **19.2%** of the volume lies inside retained measurement triangles. The remainder depends on extrapolation. The reference passed the sampling and integration checks.

![Supported isopach fragments and conditional continuation](isopachs.png)

The first map shades the interpolation footprint and shows 12 measured-bracketed line segments. The second map shows the geometric mean of posterior thickness with labelled contours. The panels deliberately use different extents: every observation is visible locally, while the continuation view expands around the 0.1 cm contour. Circles mark exact observations, triangles mark bounds, and the star marks the source. Volume comes from integration of each complete field to the antipode.

![Local thickness and latent uncertainty](local.png)

![Whole-Earth conditional continuation](world.png)

Local detail can cut contours at its window; longitude edges join in the whole-Earth view. Colours saturate below 0.1 cm and above the displayed upper limit. Fine coastlines supply context, not fitting evidence. [Display bounds, finite-grid edge check and posterior subset](map-display.json).

The displayed grid reaches 389.5 cm at a source distance of 5.3 km (transition). At the supplied vent it gives 336.9 cm. These are summaries of the fitted map.

## Where the volume comes from

| Region | Conditional 95% volume interval (km³) | Median fraction |
|---|---:|---:|
| Retained measurement triangles | 2.5–4.8 | 19.2% |
| Transition around triangle edges | 3.3–5.4 | 23.5% |
| Remaining area closer than the nearest exact site | 0.0–0.0 | 0.0% |
| Remaining area between the nearest and farthest exact sites | 7.0–13.6 | 51.7% |
| Remaining area beyond the farthest exact site | 0.2–4.5 | 4.6% |

The five regions exhaust the Earth in each draw.

![Volume by compass sector](directions.png)

| Bearing | Exact rows | Bounds | Exact rows in distal half | Footprint km² | Sector 95% volume interval (km³) |
|---|---:|---:|---:|---:|---:|
| N | 2 | 0 | 0 | 24 | 0.2–0.6 |
| NE | 36 | 29 | 29 | 13,906 | 3.6–6.0 |
| E | 10 | 7 | 2 | 13,046 | 4.1–14.2 |
| SE | 10 | 4 | 1 | 942 | 1.7–4.2 |
| S | 21 | 1 | 11 | 4,426 | 1.6–3.0 |
| SW | 5 | 8 | 0 | 34 | 0.5–1.6 |
| W | 1 | 1 | 0 | 0 | 0.2–0.6 |
| NW | 1 | 0 | 0 | 0 | 0.2–0.5 |

Octants span 45° centred on each compass bearing. Distal half refers to radius at or beyond the median distinct exact-site radius. The largest gap between distal bearings spans **205.9°** around **297.0°**. Measurements at the vent have no bearing. The explicit extra-fan sensitivity gives **13.7–26.7 km³**.

## Unmeasured proximal fallout

The nearest accepted site is 2.4 km from the vent. With a compact positive ash cap filling a source depression, the conditional 95% interval is **14.2–26.0 km³**. It vanishes exactly at every accepted measurement and bound. Its amplitude comes from the fitted source-background contrast and its mass is analytic. The cap-inclusive numerical checks passed. Other unobserved proximal deposits can differ. Its matched geographic score is 2.951, with 23 held-out rows inside a training cap.

Adding the measured sites, triangle vertices and a finer near-source search to the displayed grid gives a reference thickness maximum of 607.4 cm, 2.4 km from the vent in retained measurement triangles. With the cap the highest candidate is 0.5 km from the vent. Both peak searches are finite. [Paired volume draws](source-cap.npz).

## Assumptions and validation

| Common policy | Conditional 95% volume interval (km³) | Numerical checks |
|---|---:|---|
| reference | 14.2–26.0 | pass |
| heavy tail | 32.7–116.7 | pass |
| fixed fourth power | 15.1–30.6 | pass |
| exponential | 13.7–25.5 | pass |
| light tail | 14.3–25.8 | pass |
| narrow fans | 13.8–21.2 | pass |
| broad fans | 15.4–23.9 | pass |
| possible missing fan | 13.7–26.7 | pass |
| strict footprint | 13.8–26.6 | pass |
| permissive footprint | 15.6–25.6 | pass |
| broader background | 14.1–25.7 | pass |
| longer transition | 15.3–27.1 | pass |
| stronger local departures | 15.2–28.5 | pass |

13/13 fits passed the parameter, volume and integration checks. The intervals condition on the fitted field family, sampling locations and deposit identification. Unknown fans, preservation bias and marine redistribution can move the true total outside them.

The matched buffered geographic score is **2.951** (lower is better). Its 95% predictive intervals cover **60.5%** of exact held-out measurements. The quadrant-deletion test scored 136/136 rows with an equal-quadrant score of 5.337. Both tests rebuild the geometry from training rows.

Geographic deletion used four clusters. 4/4 fitted folds passed sampling checks. Quadrant deletion used four compass quadrants. 3/4 fitted folds passed sampling checks, with a numerical warning in fold 2.

The shared whole-contour audit found 0 policies with a qualifying band out of 3. Its record retains rejected contours, holes and geographic-deletion checks. [Complete contour audit](complete-contour-audit.json)

[Numerical report and fold identities](report.json) · [Every contour decision](isopach-fragments.csv) · [Held-out predictions](heldout.csv) · [Assumption estimates](estimates.csv) · [Joint parameter and node draws](posterior.npz) · [Sector and support mass by chain and draw](directional-mass.npz) · [All sensitivity volume draws](volume-draws.npz)
