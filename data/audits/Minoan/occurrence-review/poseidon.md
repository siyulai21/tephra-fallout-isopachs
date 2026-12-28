# Where POS513 recovered Minoan ash

Two station latitudes change in the [168-site survey](../../../inputs/minoan-poseidon-reported.csv). Both rows keep the published fall components. A separate replicate pair now has a phase assignment in the [phase table](../../../inputs/minoan-phases.csv). No site or thickness is added.

## Match casts before comparing depths

The [cast ledger](poseidon.csv) follows the [R/V Poseidon POS513 event list](https://www.pangaea.de/expeditions/events/POS513?format=textfile) for all 57 gravity and three box deployments. Omit the 12 multibeam tracks. Match the full event label to Kutterolf et al. (2021), [Table 3](https://doi.org/10.1594/PANGAEA.937486) ([archived TSV](../../../sources/minoan/pangaea_937486.tsv)). Its 159 sample entries cover 49 deployments, 43 with Minoan labels. The 11 casts without table entries have no such thickness constraint. Use the event header coordinates where available. They agree with the cruise list to 1.1 m, with matching timestamps and elevations. Coordinates in the sample columns differ from those headers by at most 294 m except for two casts.

| Section and sample | Printed longitude, latitude | Deployment longitude, latitude | WGS84 shift | Plinian A + upper CIA |
|---|---|---|---:|---:|
| K23-019 · 34_35-48 | 26.484333, 36.401850 | 26.484305, 36.701868 | 33.293 km N | 9 + 13 = 22 cm |
| K23-032 · 51_27-33 | 27.267467, 36.282000 | 27.267433, 36.615237 | 36.978 km N | 6 + 6 = 12 cm |

[Karstens et al. (2023)](https://doi.org/10.1038/s41467-023-38176-3), Supplementary Data 2, [Tabelle1](../../../sources/minoan/supplementary_data_2.xlsx) rows 21 and 34, reproduce the sample coordinates. [Sedimentation Table S2](https://doi.org/10.1594/PANGAEA.937494) repeats them. [Duman et al. (2026)](https://doi.org/10.1007/s00445-026-02028-x), [Supplementary Table 3, rows 151 and 164](duman-crosswalk.csv), instead give both deployment positions to rounding. Their 13 and 6 cm recoveries refer back to Kutterolf. [Glass Table S3](https://doi.org/10.1594/PANGAEA.937662) identifies both samples as Minoan. Deeper samples 34_210-224 and 51_200-225(CC) belong to Cape Riva and Nisyros. Use the facies split from Karstens, Methods, “Quantification of marine tephra fall volume”. Each station contributes its A and CIA once. Neither older sample thickness is an extra component.

## Position checks

[Kutterolf et al., part 2](https://doi.org/10.1029/2021GC010011), p. 2, Fig. 1, supports the northern placement at 34 but plots 51 near the southern table position. The cruise chronology helps resolve this conflict. On 21 May 2017 the ship recorded 51 at 05:14:45 UTC and 52 at 06:43:24 (27.304258° E, 36.546007° N). With 88 min 39 s between starts, the geodesic separation requires at least 3.06 knots from the registered 51 (8.36 km) or 10.77 knots from the table position (29.48 km), before allowing for coring and recovery. This is a consistency check only.

The **ship soundings** strongly favor the deployment positions. Depth in metres, positive down, is shown at the printed and deployment positions in that order.

| Cast | Ship | GEBCO 2020 | ETOPO1 | NOAA DEM mosaic |
|---|---:|---:|---:|---:|
| 34 | 488.7 | 310 → 441 | 229 → 399 | 352 → 494 |
| 51 | 296.7 | 760 → 307 | 762 → 305 | 734 → 307 |

Recheck the four points in table order using Open Topo Data [GEBCO](https://api.opentopodata.org/v1/gebco2020?locations=36.40185,26.484333%7C36.701868,26.484305%7C36.282,27.267467%7C36.615237,27.267433) and [ETOPO1](https://api.opentopodata.org/v1/etopo1?locations=36.40185,26.484333%7C36.701868,26.484305%7C36.282,27.267467%7C36.615237,27.267433). For the [NCEI mosaic](https://gis.ngdc.noaa.gov/arcgis/rest/services/DEM_mosaics/DEM_all/ImageServer/getSamples) use WGS84 multipoints in longitude, latitude order, raster 2527, 15 arc seconds. These regional grids may share source soundings. No position was selected by searching for a matching depth. The [cruise report](https://doi.org/10.3289/CR_POS513) was unavailable for direct inspection.

## Replicates and uncounted occurrences

* **K23-008**. [Workbook rows 10 and 14](karstens-crosswalk.csv) assign all 2 cm from POS513-15 and all 4 cm from POS513-21 to Plinian fallout. Table 3 calls 21 “BC on St15”. Its 21_14-18 interval is 4 cm. Sample 15_16-19 spans 3 cm in the earlier account. Retain the single 2–4 cm range at station 15. The printed positions differ by about 24 m. Use one certain A interval because both facies calls agree. Coverage remains complete. This evidence applies to these two logs only.
* Table 3 points back to 14 for box sample 22_45 and to 25 for 24_26. Both numbers describe depth. The additional 2_20-25 recovery and 4_CC1 minimum have existing station matches at 2 and 55 in [Duman rows 132 and 134](duman-crosswalk.csv). Preserve the facies-screened minima at those stations. The 38 cm open recovery at 26 already appears as D26-145. No new independent fallout constraint was identified among these casts. See the [field audit](README.md) for the precursor, land records and other marine archives.

## Influence on bulk volume

Single-field SPS, 720 angles × 193 radii, anchored segmented estimate. The previous positions give 35.627 km³ and the corrected survey gives 35.746 km³. Restoring only 34 gives 35.619 and restoring only 51 gives 35.755 km³. Removing one station entirely gives 35.532 without 34 or 35.749 without 51. The result still has limited contour support. Geographic held-out negative log score worsens from 1.486 to 1.533, while distal score changes from 1.671 to 1.662. Location choices follow the navigation evidence independently of these results.

## Marine follow-up, 28 December 2026 UTC

Crossref and DataCite searches covered Santorini, Thera, Minoan tephra, Z-2 marine ash, Μινωική τέφρα Σαντορίνη στρώμα πάχος Θήρα and Santorini kül tabakası Minoan kül kalınlık karot. The new Duman inventory already appears in the accepted audit. Bibliographic services returned no downloadable author copy for [Taddeucci & Wohletz](https://doi.org/10.1016/S0377-0273%2801%2900197-4), the [1983 marine reinterpretation](https://doi.org/10.1016/0025-3227%2883%2990011-7), or the [Thera cave study](https://doi.org/10.1002/gea.10078). General OpenAlex queries encountered rate limits, while individual DOI records were retrieved. The older [Expedition 398 supplement](https://doi.org/10.1016/j.epsl.2025.119633) includes a Minoan volume and correlated thick deposits. Neither the volume nor the sampled shard depths in the saved chemical exports supply field contacts of new discrete airborne beds. Keep the prior decisions for U1589A/B and U1592A.
