# Can a modeled air path pass Chumildén?

**Yes, but passage on 28 May depends on which height and launch time we choose.** Under hourly ERA5 winds, 10 of 864 paths come within 2 km horizontally. All five approaches for launches on 28 May are at fixed altitude. The three descending approaches launch the following evening by Chilean local time. Two named comparison places and one rotated direction receive at least three times as many close paths as Chumildén. None of these calculations tracks ash to the ground.

[Original design](PLAN.md) · [Clock and displacement extension](PHASE.md) · [Field inputs and licenses](../../../../../sources/chaiten-2008/kinematics/README.md) · [Model and observation limits](../README.md) · [Acquisition windows](../modis/README.md)

![Closest horizontal distances by release schedule, with the launch hours qualifying under each sampling method](approaches.svg)

The upper grid gives separation from the GeoNames settlement reference during the supported portion of each path. A slash marks a path stopped by the wind or terrain screen. The lower grid shows the number of qualifying schedules in the corresponding launch hour under five methods. A blank means no approach within the retained path, with no inference for an unsupported continuation.

## Reference calculation

The [original design](PLAN.md) was committed at `c8db486ce519d0f5e848fe59c0a52d0278c52406` before reading the additional hourly profiles and calculating paths. The earlier [directional results](../era5/README.md), selected satellite views and large [model discrepancy](../../challenge/README.md) were already known. This is a physical feasibility check prompted by those observations.

* Launch every hour of 27, 28 and 29 May 2008 **local civil time** (UTC−4), at 72.6514°W, 42.8349°S. Compare fixed altitudes 1,600, 2,500, 3,500 and 4,000 m above sea level with descent at prescribed rates 0.10, 0.25, 0.50 and 1.00 m/s from 3,500 and 4,000 m. Release times and rates are probes. They need not describe real emissions or particle velocities.
* Convert geopotential to height using 9.80665 m/s². Require pressure below the local surface pressure at both bracketing levels of every contributing model column. Interpolate east and north components in height first, then bilinearly in longitude and latitude, then linearly in time. No vertical or horizontal extrapolation. The clock uses UTC in all wind evaluations. The assumed vertical motion omits vertical air velocity.
* Advance by geodesic midpoint steps on WGS84 (60 s or a shorter final step). Require wind support at initial, provisional midpoint and final evaluations. Guard provisional and accepted segments against all intersected 0.005° terrain cell maxima plus a 50 m margin using each segment's lowest altitude. The [terrain construction](../../../../../sources/chaiten-2008/kinematics/README.md) includes a one-post halo. Segment checks use straight lines in longitude and latitude for the short steps. Stop before accepting an unsupported or obstructed step. A coarse maximum can suppress real valley passage. The present-day DEM does not recover the exact surface in 2008.
* Analyze horizontal proximity in a WGS84 azimuthal equidistant chart centered on the vent. Minimize point distance along each retained projected segment and interpolate elapsed time and altitude there. Verify the Chumildén distances independently with GEOS. Use a closed 2 km circle around GeoNames 3884914 as the main screen. Also test 1 and 5 km and intersections with the two modern INE polygons. These circles and polygons explore geographical scale. They do not measure uncertainty in the original ash report.

Of 864 attempts, 32 reach the six-hour limit, 363 reach the prescribed 1,500 m floor and **469 stop early** (413 leave the wind domain, 51 encounter the terrain envelope, 5 fail the model surface mask). None fails at launch. The truncated paths include five that already passed the 2 km screen. The remaining 464 have an unresolved continuation. **600** paths reach the 37.20 km radial distance of the proxy somewhere, and 621 reach at least 35.20 km. Even trajectories that achieve that radius may pass at completely different azimuths.

| Launch date (local) | Within 1 km | Within 2 km | Within 5 km | Distinct hours within 2 km |
|---|---:|---:|---:|---:|
| 27 May | 0 | 0 | 0 | 0 |
| 28 May | 4 | 5 | 21 | 5 |
| 29 May | 5 | 5 | 18 | 4 |

The closest approach after any 27 May launch is 6.08 km. Across the three days there are seven approaches within 2 km from 288 fixed-altitude attempts, and three from 576 descending attempts. All three descending launches occur on **30 May UTC** (29 May local). Their nearest positions are still at 2.36–3.08 km altitude. Neither 0.50 nor 1.00 m/s yields a 2 km approach. At 1 m/s, neither release height permits more than 42 minutes before the 1,500 m endpoint, which itself limits possible transport.

| ID | Launch UTC | Initial m | Descent, m/s | Minutes to nearest point | Separation, km | Altitude there, m |
|---|---|---:|---:|---:|---:|---:|
| 288 | 28 May 04:00 | 1600 | 0 | 125.6 | 0.59 | 1600 |
| 373 | 28 May 11:00 | 2500 | 0 | 114.8 | 0.51 | 2500 |
| 385 | 28 May 12:00 | 2500 | 0 | 125.6 | 0.07 | 2500 |
| 397 | 28 May 13:00 | 2500 | 0 | 136.9 | 0.45 | 2500 |
| 504 | 28 May 22:00 | 1600 | 0 | 244.7 | 1.29 | 1600 |
| 817 | 30 May 00:00 | 2500 | 0 | 97.4 | 0.31 | 2500 |
| 833 | 30 May 01:00 | 3500 | 0.25 | 75.9 | 0.76 | 2362 |
| 844 | 30 May 02:00 | 3500 | 0.10 | 69.4 | 0.28 | 3084 |
| 854 | 30 May 03:00 | 3500 | 0 | 69.3 | 0.65 | 3500 |
| 861 | 30 May 03:00 | 4000 | 0.25 | 70.6 | 0.04 | 2942 |

Digits in these diagnostics locate calculations in the tables. Neither the atmospheric grid nor the settlement position supports a claim of metre-scale physical accuracy.

## Independent changes in sampling

| Wind and integration | Within 1 / 2 / 5 km | 2 km launch hours | Also within 2 km in reference | INE entity / locality |
|---|---:|---:|---:|---:|
| Hourly bilinear, 60 s | 9 / 10 / 39 | 9 | 10 | 13 / 25 |
| Hourly nearest, 60 s | 7 / 8 / 36 | 7 | 8 | 9 / 24 |
| Six-hourly bilinear, 60 s | 4 / 7 / 26 | 6 | 3 | 8 / 16 |
| Six-hourly nearest, 60 s | 3 / 7 / 25 | 6 | 3 | 8 / 16 |
| Hourly bilinear, 30 s | 9 / 10 / 39 | 9 | 10 | 13 / 25 |

Only **373, 833 and 861** approach within 2 km under every sampler. Using winds at 00/06/12/18 UTC and interpolating in between moves the main 28 May window earlier. With bilinear spatial interpolation, seven reference approaches disappear and four others appear. Across all 864 paths the median absolute change in closest distance is 1.43 km (maximum 12.97 km) for the six-hourly experiment versus 0.133 km (maximum 7.00 km) for nearest hourly sampling. These are correlated tests using the same reanalysis.

Halving the time step changes the accepted duration for 223 paths because a rejected last step can be replaced with a shorter accepted step. The reasons for stopping are unchanged. The largest absolute change in closest distance is 1.70 m. No threshold class changes for any of the 19 centers or either census area. The [separate displacement test](phase/angular.csv) advances longitude and latitude with the standard ellipsoidal curvature radii and a local second-order midpoint step. It tests the approximation of using a displaced local compass heading at the original geodesic step origin. Maximum changes at 60 and 30 s are 0.683 and 0.341 m, with one duration change at each resolution and no change of stop classes or near-approach classes. Numerical agreement here offers little protection against uncertainty in the wind field.

## Controls and launch time

The [extension](PHASE.md) was signed at `bdf13540e908018e6481bbdfa62304d1a537a62c` after seeing the main approaches and the apparent satellite alignment. Each 60 s trajectory with hourly bilinear winds was repeated with a launch 15, 30 and 45 minutes later. All combined totals below use four phases including the original clock hour. Launch-day totals refer to 27–29 May local time. The 3,456 attempts draw on one wind field.

| Place or rotated bearing | Primary reaching near radius | Primary 2 km hits | Primary launch hours | Four phases 2 km hits | Distinct launch times |
|---|---:|---:|---:|---:|---:|
| **Chumildén** | 621 | 10 | 9 | 44 | 34 |
| Casa de Pesca | 646 | 3 | 3 | 23 | 18 |
| Río Negro | 631 | 10 | 8 | 39 | 31 |
| Río Hondo | 639 | 5 | 4 | 32 | 26 |
| Río Aquellas | 656 | 4 | 4 | 19 | 17 |
| Remolinos | 645 | 0 | 0 | 0 | 0 |
| Puerto Cárdenas | 584 | 0 | 0 | 0 | 0 |
| Talcán | 651 | 0 | 0 | 5 | 5 |
| Estero Lago | 642 | 33 | 11 | 123 | 44 |
| Santa Victoria | 590 | 0 | 0 | 0 | 0 |
| Chulín | 601 | 1 | 1 | 6 | 6 |
| Pillán | 643 | 35 | 14 | 149 | 50 |
| +45° | 621 | 30 | 12 | 113 | 43 |
| +90° | 621 | 8 | 6 | 36 | 26 |
| +135° | 621 | 1 | 1 | 1 | 1 |
| +180° | 621 | 0 | 0 | 0 | 0 |
| +225° | 621 | 0 | 0 | 0 | 0 |
| +270° | 621 | 1 | 1 | 4 | 4 |
| +315° | 621 | 1 | 1 | 6 | 6 |

The first five places are within the ±22.5° sector. The next seven are outside. Named points are [GeoNames populated places](stations.csv) 32.2–42.2 km from the vent. The rotations are artificial controls at the Chumildén radius. Reaching the near radius means reaching the station distance minus 2 km in any direction. The controls require neither verified occupancy in 2008 nor observations of ash. In particular, the shipboard reading near Talcán cannot be assigned to the island point.

Across the four launch phases the 2 km counts are 10, 12, 10 and 12. No path launched on 27 May local time reaches that circle. The 19 on 28 May are **all at constant height**. The 25 on 29 May include 16 descending approaches. In total, 34 distinct quarter-hour launches out of 288 have a close path at one or more vertical schedules. Shifting a launch changes the trajectory and time of passage. These counts are not encounter probabilities.

### Does passage coincide with a satellite view?

For each of nine candidate granules on 27–30 May UTC we clip the projected segments to the five-minute acquisition window before minimizing distance. Adjacent endpoints count. The [window table](phase/windows.csv) includes 729 supported comparisons across four clocks. Both 30 May candidates are outside the maximum six-hour continuation of the last 29 May local launches. They provide no test of passage at those times.

| Launch offset from hour | Active at Terra 28 May | Closest, km | Active at Aqua 28 May | Closest, km |
|---|---:|---:|---:|---:|
| 0 minutes | 35 | 5.38 | 33 | 7.38 |
| 15 minutes | 37 | 0.43 | 36 | 7.21 |
| 30 minutes | 39 | 3.04 | 39 | 9.81 |
| 45 minutes | 32 | 5.40 | 42 | 9.77 |

Only one path passes within 2 km during **any** supported candidate window. It is the constant 2,500 m path launched at 12:15 UTC on 28 May, with the window minimum at its opening, 14:25 UTC. The analogous 12:00 UTC launch passes near 14:06. No descending example passes within 2 km in any supported window. The [apparent alignment](../modis/README.md) is sensitive to parallax and brightness thresholds. A candidate window does not determine a pixel's origin or its actual acquisition second. This targeted timing comparison cannot establish an ash-bearing cloud above the village.

## Limits and reproducibility

The reported ash at Chumildén may record more than one event and material moved after deposition. Report 16 describes northern to north-northeastern dispersion aloft and lower-level westward dispersal on 28 May. The short modeled window covers only part of the eruption. These wind paths omit plume rise, vertical air motion, turbulent dispersion, aggregation, hydrometeor effects, remobilization and the final 1,500 m to the ground. The greater apparent support at several comparison places cautions against assigning a single cause to the field estimate.

* [All five trajectory sets](tracks/tracks.json) use compressed second differences at a nanodegree. [Attempts](attempts.csv.gz) include elapsed time, support, stop cause, extrema and thresholds. [Distances](closest.csv.gz), [termination summaries](termination.csv), [matched controls](matches.csv), [sample contrasts](sensitivity.csv) and [checksums](encounters.json) retain unsuccessful paths and changes in both directions.
* [Supplementary attempts](phase/attempts.csv.gz) add the three shifted launch sets and the two alternative angular runs to the original tables. [All counts](phase/matches.csv.gz), [termination](phase/termination.csv), [window support](phase/windows.csv), [approaches by window](phase/during.csv.gz), [numerical controls](phase/angular.csv) and [checksums](phase/phase.json) include all clocks. The alternate trajectory binaries can be regenerated and compared to their receipt without retaining duplicate archives.
* Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains. [Terrain, ERA5 and GeoNames credits](../../../../../sources/chaiten-2008/kinematics/README.md) apply. The intersection flags use INE Chile 2024 census cartography as described in [the western source notes](../../../../../sources/chaiten-2008/west/README.md). The attribution and share-alike terms there apply to derived census material.

The public extracts suffice for a complete calculation from winds and terrain. Run from the repository root with the tested environment. Omit `--replay` for quicker trajectory and phase receipt checks. The encounter command always derives geometric comparisons from the archived tracks.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m benchmarks.andes_chaiten_paths --verify --replay
.venv/bin/python -m benchmarks.andes_chaiten_encounters --verify
.venv/bin/python -m benchmarks.andes_chaiten_phase --verify --replay
.venv/bin/python -m benchmarks.andes_chaiten_path_figure --verify
.venv/bin/python -m pytest -q tests/test_andes_chaiten_paths.py
```
