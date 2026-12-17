# Which reported positions can reach modern land?

Two coarse coastlines give the same answers in two difficult cases. Finer data challenge **both** answers. Land exists immediately west of the TB141/142 rounding square and in a small part of the TB-108 square. Modern layers cannot establish the coastline during collection or in 1815.

![Five equal-scale land-cover windows. TB141/142 has no mapped land in the square. TB-108 has a small patch in the southwest. TB-080 and TB-144/145 lie mostly on land. TB-093 straddles the coast.](coast.png)

[Design](COAST.md) · [Counts and coast distances](coast.csv) · [Joint checks](joint.csv) · [Field decisions](README.md)

## A shoreline can change the answer

The first two columns give the percentage of the printed rounding square covered by land polygons. The next two count 10 m pixels in that square (14,400 per edition). The last counts 30 m surface postings strictly above 2 m among 1,369 postings, including boundary points.

| Group | GSHHG full | High | Permanent water in 2020 / 2021 | Terrestrial in both | Above 2 m |
|---|---:|---:|---:|---:|---:|
| TB141/142 | 5.54% | 1.05% | 14,400 / 14,400 | 0 | 0 |
| TB-080 | 100% | 100% | 779 / 782 | 13,603 | 1,287 |
| TB-093 | 24.54% | 19.43% | 7,830 / 7,992 | 6,405 | 638 |
| TB-108 | 0% | 0% | 14,245 / 14,101 | 147 | 20 |
| TB-144/145 | 63.38% | 63.75% | 2,345 / 2,317 | 12,032 | 1,139 |

* **TB141/142.** Water in both years and a flat 0 m surface across the entire rounding square. This persists if coordinates are truncated toward zero. Expanding the half-width to 0.01° reaches thousands of terrestrial cells. The ambiguity could be as simple as imprecise location.
* **TB-108.** The initial shoreline check excludes land even under truncation. Nearby positive elevations in a coarse relief check prompted a closer look. In the rounding square the finer surface grid has 43 positive postings up to 11.27 m. The western patch of terrestrial cover survives both years. A coastal location is plausible. The centre still plots in water.
* **TB-093.** All four cells touching the printed centre are water in both years, with terrestrial cells nearby. The surface posting right there is 3.04 m. Coast pixels and differing spatial support matter. TB-080 and TB-144/145 have no water among the four immediate neighbours in either edition.

The figure uses WorldCover alone. These fractions describe map coverage. They are neither sampling probabilities nor historical reconstructions. Both WorldCover editions rely on related sensors with changes in classification. The surface model measures elevations of reflecting surfaces, including vegetation, with edited and flattened water bodies. A zero cannot establish a water depth. Positive heights near a boundary need not indicate accessible terrain. The 2 m cut is an additional screen against tiny positive values, without a claim of vertical accuracy. The two shoreline resolutions also share a source.

## Does compatible terrain also meet the distance?

This exploratory check follows the [origin test](DISTANCES.md) and the land-cover results. At every WorldCover pixel centre classified terrestrial both years, require its WGS84 distance to fall within 0.5 km of the reported value. Use the working vent and the fixed four-land example from the distance test. Keep the square half-width at 0.005° (`round`), then try 0.01° (`wider`). The [counts](joint.csv) measure **overlap**, without picking a station.

* At TB-108 none of the 147 terrestrial centres in the rounding square meets the distance from the working vent. All 147 do from the example origin. TB-093 and TB-144/145 have possible matches from either.
* The example can accommodate all four non-TB-080 land groups on this terrain screen if the TB141/142 square alone is widened. For TB141/142 there are 3,862 such cells in the wider square versus zero at the working vent.
* No terrestrial centre for TB-080 meets its distance at either origin even in the wider square. A clean land classification does little to resolve the most discordant distance. Failure at two points does not by itself rule out other origins. The global tests address that separate question.

## Offline replay and source integrity

From the repository root run `python -m benchmarks.tambora_land`. Add `--output /path/to/new-directory` to regenerate the tables and illustration. For full extraction use `--geotiffs /path/to/downloads` with the three named originals below and GDAL's `gdal_translate` on the path. The [driver](../../../../benchmarks/tambora_land.py) checks hashes, compares every cell with the [archived windows](grids.npz) and checks the source crosswalk. File order follows the five groups above. Dates of access and extraction are 17 December 2026 UTC.

* [GSHHG 2.3.7 packs and terms](../../../../src/empirical_isopach/assets/shorelines/README.md) by Wessel and Smith, full and high, tile 29/8. The repository reader checks the pack hashes. Retain polygons intersecting 116.8–118.2° E, 7.8–8.8° S, alternating land and water levels. No lake crosses the study boxes. Percentage uses degree-plane intersections. Signed distance in km is positive inland, with local east and north scales from WGS84 differences over 0.001° at the point. `vent_minus_table_km` is working-vent distance to the printed centre minus reported distance. No maps or masks in the fitting package changed.
* [ESA WorldCover 2020 v100](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/ESA_WorldCover_10m_2020_v100_S09E117_Map.tif) SHA-256 `569ce792ada96034f5e1ceef5129fc865235cf2c47cc147b20cb105949ad280e`.
* [ESA WorldCover 2021 v200](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_S09E117_Map.tif) SHA-256 `36fea99abd0e16926460952234ef910be66999ce709b3839b4a02785a3c576f5`.
* [Copernicus DEM GLO-30](https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_S09_00_E117_00_DEM/Copernicus_DSM_COG_10_S09_00_E117_00_DEM.tif) SHA-256 `59e1fcdb1dea9dd39e02c162b14642cc9cec0f1e9a6924109001ec39427c5c2c`.

All data are on native EPSG:4326 grids, rows north to south, columns west to east. No resampling. WorldCover has 12,000 cells per degree starting at the northwest edge (117° E, 6° S). The reported positions are grid intersections. Save 180 cells on each side as `classes` (two years, five sites, 360 × 360, unsigned bytes). Use class 80 for permanent water and classes 10–60 in steps of ten for the terrestrial screen. Orange includes wetlands, mangroves or mixed classifications. `nonwater` includes every class except 80. The rounding and truncation squares are respectively slices 120:240 and 180:300 on both axes.

GLO-30 has 3,600 samples per degree from the first **centre** (117° E, 8° S). Store 36 either side plus the centre in `metres` (five sites, 73 × 73, float32). Use slices 18:55 and 36:73. Include the far edge of the truncation interval as a limiting case. Independent checks using the inverse GDAL geotransforms recovered all 15 windows. Archive SHA-256 `68376833eaccb0637da337d65ecfa105772cd98a467613de97123d81884e449b`.

## Data notices

WorldCover windows are native extracts. The illustration combines and reclassifies them. Zanaga et al., [2020 v100](https://doi.org/10.5281/zenodo.5571936) and [2021 v200](https://doi.org/10.5281/zenodo.7254221), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Product documentation](https://esa-worldcover.org/en/data-access).

© ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium

Surface data © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

The extracts and comparisons were produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30. Subsequent distribution and communication are subject to the same obligations in [Article 6, COP-DEM-GLO-30-F](https://dataspace.copernicus.eu/sites/default/files/media/files/2025-06/copernicus_contributing_mission_data_access_v2_cop_dem_licenses.pdf). No endorsement is implied.
