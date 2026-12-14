# St Vincent shoreline and site positions

**The map uses the island’s 2020 land cover.** This is a pre-explosive reference for locating the surveys. No shoreline clips the fitted field. A coast in April 2021 could move over days. A year-long classification cannot resolve a fresh fan or the tide at a visit.

[Site distances](coast-sites.csv) · [Shoreline comparison](coast-check.json) · [Rebuild](../../../benchmarks/st_vincent_shoreline.py) · [Source addresses and SHA-256](../../sources/soufriere-st-vincent-2021/upstream.csv)

## Map choice

The full-resolution GSHHG polygon available to the original renderer (`f/11/10/1`) puts 15 of the 77 local Table S1 positions offshore. The mismatch concentrates on the east coast. Comparing independent representations of the island indicates a broad registration problem, separate from the west-facing river mouths.

For each candidate outline, follow the main island exterior in WGS84 UTM 20N (EPSG 32620), sampling every 20 m from the first vertex of its normalised ring. Measure the shortest distance to any exterior segment in the comparison layer, including islets. These are **directed** geometric distances. They can be small in one direction when a thin river channel extends far inland in the other. They also depend on shoreline complexity and the starting point.

| Reference → comparison | Median | 95th percentile | Maximum |
| --- | ---: | ---: | ---: |
| WorldCover 2020 → 2021 | 8 m | 36 m | 105 m |
| WorldCover 2021 → 2020 | 9 m | 46 m | 651 m |
| WorldCover 2020 → local GIS | 10 m | 29 m | 144 m |
| WorldCover 2020 → geoBoundaries | 6 m | 28 m | 153 m |
| WorldCover 2020 → Copernicus DEM water mask | 30 m | 104 m | 271 m |
| WorldCover 2020 → GSHHG | 398 m | 636 m | 783 m |

The largest reverse departure from 2021 is near 692215 E, 1472159 N. The 2021 classification carries permanent water inland up a western drainage there. In the clear views below the channel changes, but the sea does not appear to extend anything like 650 m up it. Changes in classification method, shadow, dark wet ground and real erosion all complicate interpretation. Grids from the same WorldCover programme share input systems. The two years do not provide independent validation or a clean land-change estimate.

[![Sentinel-2 views of the two western river mouths and the disputed survey locations](west-coast.jpg)](west-coast.svg)

[Native true-colour windows](../../sources/soufriere-st-vincent-2021/west-coast-tci.png) · [Vector labels and original pixels](west-coast.svg) · [Byte ranges and hashes](../../sources/soufriere-st-vincent-2021/coast-windows.csv) · [Rebuild](../../../benchmarks/st_vincent_windows.py)

The L2A TCI windows are from Sentinel-2 tile 20PPV. The analysis includes 23 January, 8 and 23 April, 13 and 28 May 2021, and 18 January 2022, each near 14:39 UTC. They bracket explosive activity on 9–22 April, the first distal survey and later fieldwork. Cloud obscures much of 13 May. Turbid coastal water, waves, shadows and sensor alignment make individual beach pixels ambiguous. Preserve all six rather than treating the clearest image as a measurement at each site.

[Phillips et al.](https://doi.org/10.1144/SP539-2022-313), sections on syneruptive and post-explosion lahars and Fig. 3, report fallout **below** lahar deposits at both the Dry Wallibou and Wallibou valley mouths. Fans developed on 11 April. In the lower Wallibou deposits reached roughly 10 m, compared with roughly 1 m at Dry Wallibou. Field inspection on 26 April and marked incision on 29 April and 3 May make simple position or thickness corrections unsafe. [Cole et al.](https://doi.org/10.1144/SP539-2022-292), Fig. 4, report seaward pyroclastic density currents only in the Larikai and Roseau valleys. Do not use a river-mouth fan as evidence of an atmospheric fallout thickness.

There is consequential counterevidence. The [Smithsonian GVP May 2021 bulletin](https://doi.org/10.5479/si.GVP.BGVN202105-360150) describes 13 April reports of flows reaching the sea in every valley from Larikai to Wallibou. The [later field and modelling study by Gueugneau et al.](https://doi.org/10.1144/SP539-2022-290) distinguishes a boat confirmation in Larikai and Roseau on 12 April, observed runout in upper Wallibou near Trinity Falls, and simulations that can reach the Wallibou shore. A 12 April sighting alone cannot refute reports on 13 April. The later mapped deposits and lower-valley lahar sections favour the more limited interpretation of dense currents in 2021. Maintain the competing early report and uncertainty on any local late layers. These reports postdate both target phases.

## Two western positions remain uncertain

Signed distances in metres are positive within each polygon and negative outside. A distance to a mapped edge includes inland water holes. The DEM elevation column uses bilinear interpolation of point samples. Heights are surface elevations in metres and can include vegetation or buildings.

| S1 | WC20 | WC21 | Local GIS | geoBoundaries | GLO-30 non-ocean | GLO-30 height |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | −51 | −48 | −21 | −42 | +25 | 6.3 |
| 76 | −26 | −24 | +13 | −5 | +45 | 7.3 |
| 3 | +390 | +49 | +411 | +395 | +425 | 51.8 |

The other 75 local positions fall inside both annual land masks. Cole Fig. 2 marks are about 43 m and 11 m from 4 and 76 respectively. Both lie beyond the control hull and share the survey, so agreement does not prove an accurate beach coordinate. The map, topography, tide and changing sediment provide several possible explanations. Keep both reported pairs with these warnings and omit them jointly in a sensitivity calculation. Do not snap them onto land. Site 3 at Richmond Vale Academy illustrates the sensitivity of nearest-edge distances to the channel classification.

## Spatial sources and replay

- [ESA WorldCover 2020 v100](https://doi.org/10.5281/zenodo.5571936) and [2021 v200](https://doi.org/10.5281/zenodo.7254221), N12W063 map tiles, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Water is class 80, permanent water bodies covered for more than nine months. All other classes including wetlands are retained. Neither window has missing cells. Exact attribution and citations appear below.
- [Coastline of Saint Vincent](https://www.arcgis.com/home/item.html?id=2611ab5b1f304b908a7076a22390b804), layer 0 `vct_elev_cst_ln_s1_govl_pp`, 533 lines assembled into polygons. The service dates to May 2021. Its shoreline survey year, positional accuracy and underlying authorship are uncertain. The diagnostic uses a pinned response for comparison only.
- [geoBoundaries](https://www.geoboundaries.org/), record VCT-ADM0-27863697, gbOpen national geometry labelled 2017. © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), via Wambacher, [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Keep whole intersecting polygons. The two comparator GIS products could share ancestry. No comparator traces are distributed.
- [Copernicus DEM GLO-30](https://copernicus-dem-30m.s3.amazonaws.com/readme.html) N13W062, with [product handbook, issue 5, p. 21](https://dataspace.copernicus.eu/sites/default/files/media/files/2024-06/geo1988-copernicusdem-spe-002_producthandbook_i5.0.pdf). Metadata give the acquisition range 2011–2013. The WBM comparison omits code 1 ocean. Codes 2 and 3 lakes and rivers remain. These are point-registered samples with no half-pixel shift. Crop rows 2160–3203 and columns 2448–3383. See the [source credit](../../sources/soufriere-st-vincent-2021/README.md).
- [Barbados check](barbados-coast.csv) uses N12W060 and GLO-30 N13W060. Select the containing ESA cell and nearest GLO-30 grid point. The nearest **opposite class centre** is a WGS84 geodesic distance over a 301 × 301 cell window, including inland water. It is a screen for position conflicts. See [Barbados](BARBADOS.md).

The N12W063 tiles start at −63°, 15° and have 12,000 pixel areas per degree. The water-padded window extends from −61.32°, 13.11° to −61.06°, 13.40°. Starting at column 20160, row 19200, read 3120 × 3480 cells. An independent GDAL read of both windows agreed byte for byte with the selected-tile decoder. Store the binary grids with non-water = 1, row-major, most significant bit first, gzip compressed. Trace 0.5 midway between water and land cells using serial ContourPy, retain every island and hole, orient exterior rings counterclockwise and write WGS84 GeoJSON rounded to eight decimal places. Every horizontal and vertical cell transition is checked. The 37 polygons and 5 holes in 2020 yield a UTM area of 344.204 km². This estimates classified non-water in the window.

An independent GDAL rasterisation at the original grid centres reproduced **all 10,857,600 cells**, including 4,133,365 non-water. The resulting unsigned-byte array SHA-256 is `a4c50a22ae1cd35daf76d0fa2b96a3e18d868d41a6b81f2f4ad4f812746bf014`. The GeoJSON SHA-256 before compression is `1db8cb6d45db815690c62d90607618b870e1491469d31146cb857c97200d80cf`.

The window extractor uses the first 16,384 bytes of each cloud-optimised Sentinel-2 TIFF to locate two adjacent blocks, removes horizontal prediction using unsigned-byte cumulative sums and crops columns 9025–9349, rows 2501–2868. Upper left **edge** 690250 E, 1474990 N. Independent GDAL reads agreed with the decoded crop mosaic. Preserve the original values, including clouds. The exact acquisition stamps and public object names are in the range register.

```sh
python -m benchmarks.st_vincent_shoreline
python -m benchmarks.st_vincent_windows
python -m benchmarks.st_vincent_shoreline --cache /tmp/st-vincent-2021 --fetch --comparisons
python -m benchmarks.st_vincent_windows --cache /tmp/st-vincent-2021 --fetch
```

The first two commands use local data only. Add `--write` to rebuild. The last command accepts `--raster` for an Inkscape JPEG preview. Live third-party services may change. The upstream checks reject substituted files. For a pixel-equivalence check use `gdal_rasterize -burn 1 -ot Byte -te -61.32 13.11 -61.06 13.40 -ts 3120 3480` on the decompressed GeoJSON and compare the resulting unsigned-byte band against the above digest.

## Credits

© ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium

The TCI windows contain modified Copernicus Sentinel data (2021, 2022), distributed as [Sentinel-2 Cloud Optimised GeoTIFFs](https://registry.opendata.aws/sentinel-2-l2a-cogs/). Cropping, juxtaposition and overlays added here.

Zanaga, D., Van De Kerchove, R., De Keersmaecker, W., Souverijns, N., Brockmann, C., Quast, R., Wevers, J., Grosu, A., Paccini, A., Vergnaud, S., Cartus, O., Santoro, M., Fritz, S., Georgieva, I., Lesiv, M., Carter, S., Herold, M., Li, Linlin, Tsendbazar, N.E., Ramoino, F., Arino, O. (2021). [ESA WorldCover 10 m 2020 v100](https://doi.org/10.5281/zenodo.5571936).

Zanaga, D., Van De Kerchove, R., Daems, D., De Keersmaecker, W., Brockmann, C., Kirches, G., Wevers, J., Cartus, O., Santoro, M., Fritz, S., Lesiv, M., Herold, M., Tsendbazar, N.E., Xu, P., Ramoino, F., Arino, O. (2022). [ESA WorldCover 10 m 2021 v200](https://doi.org/10.5281/zenodo.7254221).
