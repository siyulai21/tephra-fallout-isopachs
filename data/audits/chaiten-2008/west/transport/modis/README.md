# Can the 28 May image place a plume over Chumildén?

**The Terra rendering shows a bright, nearly north-northwest feature extending from the vent across the apparent settlement bearing. Its western margin can fall on either side of the proxy after plausible changes in viewing geometry and display threshold.** The later Aqua rendering places the nearest comparably bright strip farther east. Neither rendering can establish ash composition, plume altitude, or deposition.

[Source register and manual readings](../../../../../sources/chaiten-2008/weather/README.md) · [Candidate acquisition times and viewing offsets](offsets.csv) · [Coverage counts](coverage.json) · [Exploratory transect design](TRANSECTS.md) · [All transects](transects.csv.gz) · [Receipt](transects.json) · [Wind comparison](../README.md)

## Visibility and timing

The [manual inventory](../../../../../sources/chaiten-2008/weather/scenes.csv) covers 1 May–5 June 2008. We reviewed paired Terra and Aqua cutouts from each daily GIBS display, with enlarged views on selected dates. To recover the overview crop from the registered 1344 × 1080 PNGs, use pixel bounds [210,1056) × [320,860), origin upper left, then reduce threefold in each dimension. Longitude and latitude map to edge coordinates `x = (lon + 75) × 1344 / 5` and `y = (−41.2 − lat) × 360`. The vent and settlement markers used for review have no role in the pixel calculations.

| UTC date | Terra | Aqua | Other evidence or complication |
|---|---|---|---|
| 15 May | Sector obscured | Short bright line east | A separate vessel account cannot locate a thickness at Talcán. |
| 19 May | Band north to northeast | Band apparently near north | SERNAGEOMIN report 11 §1.1 and Fig. 1 give 6–7 km and northeast dispersion from Queilen. Tilt, cloud and perspective can differ. |
| 26 May | Broad bright cover north | Streak east to northeast | Northern cloud and bright mountain surfaces meet. |
| 27 May | Narrow northward band east of the proxy | Similar, with coastal clouds | Report 15 Fig. 1 also indicates north. Two Aqua acquisition windows are possible. |
| 28 May | Bright core appears to span proxy | Core to east, diffuse haze west | Report 16 distinguishes transport directions by height. |
| 29 May | Band bends northeast to east | Broad northeast band in broken cloud | A clear connection to the vent is harder to establish in Aqua. |
| 30 May | West then northwest | South then west | Both have widespread haze. Report 17 describes westward dispersion over Chiloé. |
| 31 May | Bright band east | Bright band east | Much of the coast is visible. |
| 1 June | Multiple pale bands including valleys | Mixed cloud including valley-like streaks | Two candidates per platform. No secure unique source. |
| 2–3 June | Dense or broken cloud | Dense or broken cloud | Absence of an identifiable feature cannot exclude fallout. |

The scene descriptions concern visible features only. White vapor, hydrometeors, dust, snow and suspended particles can overlap. Color mapping and atmospheric correction also alter contrasts. A bright feature extending from the vent is useful context. It cannot identify the material. The [western survey audit](../../README.md) records the underlying Spanish reports.

NASA CMR returns 45 daytime Terra and 46 Aqua [granule pairs](../../../../../sources/chaiten-2008/weather/granules.csv) for the search area. Of 72 daily views, 54 have a single candidate, 17 have two and Aqua 9 May has three. Each pair is a geolocation and radiance granule with matching time and vertices. A footprint bounding the study area or crossing its edge does not locate the scan sample used by the visualization. Neighboring swaths can meet at a visible seam.

On 28 May only Terra **14:25–14:30 UTC** and Aqua **18:40–18:45 UTC** meet the corresponding searches. These are 10:25–10:30 and 14:40–14:45 on the local clock. The several-hour gap matters during varying winds. The [trajectory timing study](../kinematics/README.md) retains the actual five-minute windows with their native timing.

## Viewing scale

For each candidate, estimate the scan center line as the geodesic joining the WGS84 midpoints of the two broad footprint edges. The broad edges span approximately 2,382–2,435 km here and the narrower ones 2,028–2,045 km. Find the closest point along that segment to each nominal ground target. The nearest point lies at an endpoint for one 9 May Aqua candidate at both the vent and the village. Treat these offsets with extra caution. The scan-center estimate is a check on scale, without access to the actual ground track and pixel view angles.

Let `R = 6371 km`, `S = R + 705 km` from the nominal [Terra](https://terra.nasa.gov/about) and [Aqua](https://aqua.nasa.gov/content/about-aqua) altitudes, and `a = distance to the track / R`. On a sphere the zenith angle of the satellite seen from the displayed sea-level intersection is `z = atan2(S sin a, S cos a − R)`. A ray toward the satellite reaches height `h` at slant distance `d = sqrt((R cos z)² + 2Rh + h²) − R cos z`. The surface offset is `R atan2(d sin z, R + d cos z)` **toward** the satellite. Conversely a physical feature above the settlement would appear displaced **away** from it on a sea-level map. That second direction determines the image lookup. Across each short transect we hold the settlement's angle and shift fixed.

At the village on 28 May, approximate zenith angles are 34.8° and 26.8°, with directions to the scan center 108.8° and 79.2° respectively. One to four kilometres above sea level would imply horizontal offsets of about **0.69–2.78 km** in Terra and **0.51–2.02 km** in Aqua. Surface relief, actual spacecraft coordinates, scan curvature, swath boundaries, atmospheric refraction and image resampling remain unresolved. The inferred offsets are illustrative. The assumed altitudes and ±100 km perturbations are neither retrieved quantities nor confidence limits.

## Quantitative display check

The [design](TRANSECTS.md) was frozen at `785407a9435c4af64a29d2f3c93a50e2b5450db3` after seeing the views and approximate geometry, before measuring the pixels. A radial from the vent passes through the proxy at 37.2 km. Take 81 samples at 0.5 km spacing across this radial and the median across five parallel transects spanning 2 km in range. Positive cross distance is to the right when looking away from the vent, approximately east-northeast here. Scores are in 0–255 display units. A run's two signed endpoints are sampled centers, with no inference beyond the window edges at ±20 km.

| Assumed height | Terra central score | Terra nearest run, km | Aqua central score | Aqua nearest run, km |
|---|---:|---:|---:|---:|
| 0 km | 192 | −3.5 to +11.5 | 125 | +4.5 to +17 |
| 1 km | 189 | −2.5 to +12 | 124 | +5 to +17.5 |
| 4 km | 173 | −0.5 to +13.5 | 110 | +6.5 to +19 |
| 7 km | 127 | +2.5 to +15.5 | 104 | +8 to +20 |

This table uses the minimum RGB channel and threshold 170. Reducing the Terra scan-center distance by 100 km at height 4 km gives score 188 and closest edge −1 km. Increasing by 100 km gives 169 and +0.5 km. In that latter case the mean-channel alternative gives **170** and a run beginning at the center sample. Even without a shift the stricter threshold 204 fails at the proxy for both platforms. Threshold 128 gives a very broad Terra run from −18.5 to +12 km without a shift.

**Cloud is a decisive negative control.** Counting each daily image once at zero shift, central passes by minimum-channel threshold are as follows.

| Visual class | Views | ≥128 | ≥170 | ≥204 |
|---|---:|---:|---:|---:|
| Clear | 7 | 0 | 0 | 0 |
| Partial | 32 | 16 | 11 | 3 |
| Blocked | 33 | 31 | 30 | 25 |

Both west-turning scenes of 30 May also exceed 170 and each contains four distinct runs. The two fully obscured scenes of 2 June pass along the entire 40 km transect. These examples preclude using a central brightness threshold as an ash detector. Conversely a diffuse, dilute or cloud-covered plume can fail that test.

The [geometry script](../../../../../../benchmarks/andes_chaiten_modis.py) checks dates, registration and the 91 pairs. The [transect script](../../../../../../benchmarks/andes_chaiten_transects.py) evaluates all 3,276 candidate, height, geometry, channel and threshold combinations. The retained counts include multiple candidate swaths for the same daily rendering. See [replay instructions](../../../../../sources/chaiten-2008/weather/README.md) for exact-input and offline verification.
