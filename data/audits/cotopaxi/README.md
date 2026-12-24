# Cotopaxi outcrops shared between two eruptions

**Recover 43 thicknesses at 29 named sections and two further candidate Layer 5 measurements without secure names.** Keep them available for review. Defer principal fits. The 2011 plate lacks confirmed redistribution rights, its coordinates depend on image registration, and two station codes conflict. Layer 3 pumice (about 820 ± 80 BP) and Layer 5 black scoria (about 1,180 ± 80 BP) are separate eruptions in this stratigraphy. Never sum them.

[Design](DESIGN.md) · [Original readings](marks.csv) · [Links](links.csv) · [Approximate positions](stations.csv) · [Later transects](transect-check.csv) · [Check the source marks locally](#replay)

![Pumice is thicker at all paired sections except CP023. The downwind distances tend to be shorter than reconstructed from the Smithsonian summit, the crosswind distances longer.](comparison.png)

## What can the sections establish?

| Fall | Readable depths | Range (cm) | Median, all / paired (cm) | Distance from summit (km) | Bearing from north |
| --- | ---: | ---: | ---: | ---: | ---: |
| Layer 3 | 18 | 14–179 | 66.5 / 66.5 | 7.70–25.11 | 237–309° |
| Layer 5 | 25 | 6–115 | 18 / 17 | 3.95–25.09 | 212–352° |

The 14 pairs show a consistent difference with one exception, **CP023 at 14 and 16 cm**. Four other sections report only Layer 3 depth and eleven only Layer 5 in the first map. CP013 has a Layer 3 lithic symbol but no corresponding depth. The missing entries do not establish absent layers. The sample lies to the west and north of the vent. No Layer 3 measurement reaches 180 cm, and none of the Layer 5 measurements reaches the thin side of 5 cm. Contours there extrapolate. Converting their areas into extra field readings would manufacture support.

## Evidence search on 19 December 2026 UTC

- [Biass and Bonadonna (2011)](https://doi.org/10.1007/s00445-010-0404-5), [Geneva edition with cover](https://archive-ouverte.unige.ch/unige:39353), PDF pp. 3–6, Figs. 2a–b and 3 and Appendix 2 Table 9. Read numbers next to section symbols in Fig. 2 in cm. Keep contour labels out. Fig. 3 supplies a station key. Table 9 concerns lithics and lists 19 and 25 codes with 15 shared. Fig. 3 gives CP016 where the Layer 5 list instead includes CP017. Retain the plotted CP016 at 19 cm. CP010's star is a sampling location.
- [Tsunematsu (2012), Fig. 2.1, p. 19](https://doi.org/10.13097/archive-ouverte/unige:26675) and [Tsunematsu and Bonadonna (2015), Fig. 1](https://link.springer.com/article/10.1007/s00445-015-0949-4/figures/1) identify CP001, 9.7 km from the vent, with white pumice 179 cm and black scoria 27.5 cm. Our 9.60 km and 179 and 28 cm agree to plotting precision. Use the half-centimetre reading if resolving a future fitting table. Fig. 2.7, p. 28 of the thesis raises CP017 and CP008 but cannot resolve the code conflict. This is a related survey.
- Followed [Barberi et al. (1995)](https://doi.org/10.1016/0377-0273%2895%2900017-8), Table 1, and [Hall and Mothes (2008)](https://doi.org/10.1007/s00445-007-0161-2), Table 1 and Fig. 16. The X and L cycles cannot supply a unique section crosswalk on chronology alone. Searches of Geneva, Pisa, author repositories, dataset registries and modelling examples used Cotopaxi, CP numbers, L3/L5, 179, 27.5, thickness, field sheets, isopach, isopache, tesi, mémoire, thèse and TEPHRA2. No complete station table with thickness, coordinates and datum surfaced. [Biass (2015), p. 31](https://archive-ouverte.unige.ch/unige:78594), [course data](https://cerg-c.github.io/CERG-C/latest/files/deposit/isopach.csv) and the [hazard supplement](https://doi.org/10.1007/s11069-012-0378-z) give contour areas or model products. The early MSc survey annex remains unlocated and [Costantini's doctorate](https://archive-ouverte.unige.ch/unige:8497) was restricted. Seek the original CP register and explicitly correlated eastern or distal beds.

## Locating the earlier sections

[Marks](marks.csv) are centre picks in page points from the upper left, y downward. A separate reader read the depth labels and vector symbols. Another read the key before comparison. Director raster checks agree within 0.082 pt for the 43 marks and 0.326 pt for the 44 key picks. For every proposed link, fit a translation, rotation and uniform scale on all the other named pairs. The largest withheld error is 0.666 pt in Layer 3, 0.431 in Layer 5 and 0.412 between depth panels. The nearest competing mark in either direction is more than 5.31 pt away. The median symbol diameter is 3.526 pt or about **0.71 km** from the 5 km bars (24.677 and 24.684 pt). Good internal matches cannot settle a mislabeled station.

No graticule is available. The [alignment code](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks/cotopaxi_terrain.py) matches the relief backgrounds to two elevation products. It masks dark labels, measures local contrast, searches scale and translation, then estimates separate east and south scales on odd 60-pixel checkerboard blocks. North stays up. Read the [fit coefficients](terrain.csv) and [held-out checks](patches.csv) separately. For each remaining block search shifts of up to ten 3-arcsecond posts per axis. Require peak correlation ≥0.40, a margin ≥0.05 over shifts more than four posts from the best, and an interior peak. **53 of 60** resolve, with a maximum shift of √8 posts (about 260 m). Seven fail, including recurring weak terrain. Filter footprints overlap and the DEMs can share underlying observations. Differences of up to 6.9 m between the fitted positions measure repeatability only.

For CP001 on Fig. 2a, subtract the image corner (178.568, 570.259) from (295.386, 614.149) pt. Multiply by 378/181.469 and 300/143.669, then subtract half a pixel on each axis. Multiply the results by the fitted scales and add the Skadi offsets. The resulting column and row on a 1,200-post-per-degree grid give longitude −79 + column/1200 and latitude −row/1200, about **−78.518°, −0.649°**. Fig. 2b uses (479.411, 613.730) and the second [image box](../../../benchmarks/cotopaxi.py) to give almost the same position. Treat [all coordinates](stations.csv) as tentative. Bearings and radii use WGS84 geodesics from the [Smithsonian summit](https://volcano.si.edu/volcano.cfm?vn=352050), 78.436° W, 0.677° S.

## Two extra depths and an unknown

[Biass, Bonadonna and Houghton (2019)](https://doi.org/10.1186/s13617-018-0081-1), Fig. 1a and Table 2, printed pp. 4–5, give a second view of Layer 5. We transcribed [source distances in km and thicknesses in cm](transects.csv) and picked [all 28 symbols](transect-marks.csv). The [authors' example](https://github.com/e5k/TephraFits/blob/a610b5ed6a36da6ae75e187a7e32b701cb3ea760/demo.m#L33-L39) agrees. DW denotes downwind, XW crosswind. The article uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Register on 15 black controls alone. The largest control omission error is 0.154 pt. Six red and four white marks match earlier stations within 0.17 pt. **Each depth occurs exactly once within its transect.** Match by location and depth, keeping distance out of the assignment. The remaining coloured mark on each transect receives the only unused row. A separate reader using the vector geometry and distance ordering came to the same assignments.

| Later mark | Candidate interpretation | Separation from nearest older Layer 5 symbol | Decision |
| --- | --- | ---: | --- |
| 23, red | 35 cm at 13.1 km | 6.80 pt | Retain unnamed, southeast of CP010 |
| 27, white | 33 cm at 5.3 km | 5.62 pt | Retain unnamed, north of CP026 |
| 1, black | No depth in Table 2 | 18.76 pt | Location only |

The [distance test](transect-check.csv) exposes a problem. The mapped crosswind radii differ from published values by up to 1.12 km. Estimate a common source by least squares on the ten shared distances, with scale and positions fixed. It falls about 1.16 km from the Smithsonian location at 78.4394° W, 0.6870° S. Leave each shared target out in turn. Errors then reach 0.152 km, while the two new marks miss by **−0.391 and +0.201 km**. A different origin, plot displacement or survey differences could explain the pattern. This inferred centre has no independent geological status.

Layer 3 CP029 lies 0.53 km from mark 23 and its fitted radius of 13.20 km is closer to the table. Test that alternative if new field keys surface. CP008 misses mark 1 by about 1.47 km. Assign neither name. Decline adding repeated transect depths to the earlier sample. Before principal use, obtain a releasable source plate or verified station table, resolve position and code alternatives, and register coherent shifts, omissions and linked-section tests under the [digitization protocol](../../../docs/methods/map-digitization.md).

## Replay

From a source checkout run `python -m benchmarks.cotopaxi` and `python -m benchmarks.cotopaxi_transects`. Render the original comparison with `python -m benchmarks.cotopaxi_figure /tmp/sections.png`.

For a local reading aid use the two Geneva PDFs ([2011](https://archive-ouverte.unige.ch/unige:39353) and [2019](https://archive-ouverte.unige.ch/unige:114605)) and Poppler. File names below are local aliases. Both pages use the full unrotated crop. Pages 4 and 6 of the first are 595.276 × 790.866 pt. Page 5 of the second is 595 × 791 pt. The latter picks use `pdftoppm -f 5 -l 5 -r 300 -x 545 -y 2320 -W 706 -H 615 -singlefile -png`. The [design](DESIGN.md) gives the first PDF hash. The second is `186e56ad04db3dbdeb4ee0c13e18096eb5b783931565bf26d6f99e93cc2f28a8`.

```sh
work=$(mktemp -d)
python -m benchmarks.cotopaxi_plates bb.pdf step.pdf "$work/plates"
python -m benchmarks.cotopaxi_terrain bb.pdf S01W079.hgt cop90.tif "$work/fit"
python -m benchmarks.cotopaxi --terrain "$work/fit"
```

Open `plates/index.html` locally for numbered views and linked close-ups. Keep that folder private. The second command requires GDAL and the decompressed [Skadi tile](https://s3.amazonaws.com/elevation-tiles-prod/skadi/S01/S01W079.hgt.gz) and [Copernicus GLO-90 tile](https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_S01_00_W079_00_DEM/Copernicus_DSM_COG_30_S01_00_W079_00_DEM.tif). The code checks both hashes and the embedded backgrounds. Only our measurements and diagnostics travel with the audit. See [Terrain Tiles sources](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) and [Copernicus DEM](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM). Produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA. We compared filtered relief and inferred positions.

First reading SHA-256 commitments for the privately retained checks are `fd9e56875f98c577e4ce3c678dcec89066273cf8cbb12b80892e13c3258cbdda` (marks), `33bb6d90b1c0a395314bf7a4089c86e25b3ff59ab09072e0b45eccdbce827e4a` (codes) and `086034a078bcb026365c4d41660ee177d4eebd85da00ffee59b840327077290f` (transects).
