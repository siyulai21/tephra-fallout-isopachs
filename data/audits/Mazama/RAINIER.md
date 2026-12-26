# Mazama layer O at Mount Rainier

[Mullineaux (1974), USGS Bulletin 1326](https://doi.org/10.3133/b1326), pp. 27–29, attributes layer O to Mazama from its petrography, distributions of grain size and thickness, and age. Table 5 brackets the ash with W951 below and W2422 above. These are regional controls. O is distinct from the local Rainier units and the younger St. Helens ash beds. The report describes mostly 1–5 cm of airfall with local variation, and much thicker deposits where ash washed into ponds. **Only the measured sections** on pp. 77–80 (PDF pp. 85–88) supply thicknesses here.

## Sections and contacts

Each retained exposure contains a bounded local O horizon beneath younger deposits. Code the section complete and keep one `undifferentiated_distal` row. The label O identifies the eruption, without resolving the source phases. Variation across a face remains a range. No additional observation represents the mean.

| Key | Contact evidence and decision |
|---|---|
| M1974-A | Section A, p. 77, Fig. 5. **4 cm** grayish yellow ash below 4 cm of sand and above 32 cm of sand bearing organic material. The Paradise avalanche deposit is higher, separated by the upper sand. |
| M1974-B | Section B, p. 78. **1–7 cm** reddish yellow ash between laminated sand and silt above and organic-bearing sand and silt below. The authors give a mean of 3 cm. The stream accumulation assigned to layer R is deeper. |
| M1974-C | Section C, pp. 78–79. **2 cm** pale yellowish gray ash below 1 cm of sand and above 20 cm of interbedded sand and silt. The distinct layer A is higher. Keep just the measured exposure. Figure 6 depicts the same part of Ohanapecosh Park. |
| B2020-104 | Section D, p. 79, Fig. 7. **5–6 cm** upward-fining pumiceous and crystal ash between sand and silty sand. The latter includes W951. [Buckland S1, ID 104](buckland2020-293-localities.csv), row 116, names this McNeeley meadow, describes the same direction from the ranger station and reports 6 cm. Restore the range in place of its high endpoint. [Young site 7](young1990-distal.csv) gives an equivalent at much coarser resolution. Retain one observation. |
| Mystic Lake | Section E, p. 80. Exclude the composite 3–25 cm pond deposit. Page 29 describes hydraulic sorting and anomalously coarse ash at Mystic Lake. Neither endpoint represents a single measured airfall section. |

## Reconstructing the four positions

Page 8 refers to the 1:62,500 park quadrangle. For these proxies, use the named features and offsets with [Esri USA Topo Maps](https://server.arcgisonline.com/ArcGIS/rest/services/USA_Topo_Maps/MapServer), which displays USGS topography. Allow several hundred metres of uncertainty for differences in map editions, approximate directions, and unnamed channels. Use the ash thicknesses above regardless of the topographic registration.

At zoom 15 join 256-pixel tiles starting at the indicated northwest tile (column, row). The URL ends in `/tile/15/{row}/{column}`. Pixel offsets run right and down. Convert offset (x,y) by setting u = (column + x/256)/32768 and v = (row + y/256)/32768. West longitude is negative. Longitude = 360u − 180 and latitude = atan(sinh(π(1 − 2v))) in degrees. Round to four decimal places for replay only.

| Section | NW tile | Landmark pixel → bank proxy | Latitude, longitude | Check |
|---|---|---|---|---|
| A | 5304, 11553 | (92,806) → (161,428) | 46.7800, −121.7216 | From the road near the east end of Reflection Lakes to a stream on Mazama Ridge, about 1.26 km northward. Text gives about 1.2 km. |
| B | 5306, 11549 | (389,777) → (375,594) | 46.8052, −121.6905 | About 0.60 km north of the upper falls on Williwakas Creek. The meadow lies on the Cowlitz side. [USGS 3DEP](https://epqs.nationalmap.gov/v1/json?x=-121.69045&y=46.805171&wkid=4326&units=Meters) gives about 1,797 m against the published 1,800 m. A lower waterfall does not match that altitude. |
| C | 5311, 11546 | (297,645) → (293,336) | 46.8353, −121.6390 | About 1.01 km north of Wauhaukaupauken Falls in southeast Ohanapecosh Park. [USGS GNIS Washington](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_WA_Text.zip) 1533638 locates the falls at 46.8262209, −121.6389812. |
| D | 5310, 11535 | (469,445) → (366,232) | 46.9210, −121.6469 | About 0.78 km NNW of the Yakima Park ranger station at Sunrise, on the Huckleberry Basin side of the divide. Text gives 0.7 km NNW. The S1 position (46.915977, −121.6376) lies about 0.40 km ENE of the station, about 0.90 km from the revised proxy. |

## Two later soil descriptions

In each National Cooperative Soil Survey description, join the **typical pedon**, WGS 84 GPS **type location**, and **remarks** on distinguishable tephra layers. Names of the soil series do not identify the field coordinates. The field logs explicitly assign O to individual horizons. They document soil formation and seasonal saturation without an independent chemical correlation.

* [Mountwow](https://soilseries.sc.egov.usda.gov/OSD_Docs/M/MOUNTWOW.html), revision March 2017. On 22 August 2013 the crew described a 2% meadow at 46.815208, −121.622868 on the Cowlitz Divide. Bgb3 is 60–66 cm, a **6 cm** reddish yellow fine sandy loam with a few very fine roots and signs of iron redistribution. No gravel is reported in that horizon. Its top is abrupt and wavy against Bgb2 (Rainier D), its base abrupt and smooth against the buried 2Agb2. Take the preserved thickness with possible weathering, compaction and slope effects.
* [Unicornpeak](https://soilseries.sc.egov.usda.gov/OSD_Docs/U/UNICORNPEAK.html), revision July 2017. On 19 September 2013 the crew described a 5% forested debris apron in a drainage southwest of Lake Eleanor at 46.979433, −121.678175. Bg2 is 72–88 cm with a clear irregular top below Rainier F and a gradual wavy base at the mapped lithologic discontinuity. The underlying 2Bg3 is gravelly. Bg2 itself includes **10% andesite gravel**. Use the full **16 cm as a conditional upper limit** only if the bed retained the local fall and any compaction or export did not outweigh added material. The log identifies the whole interval but does not quantify imported ash, soil or loss. Do not make a percentage correction.

The 3DEP elevations at the GPS positions round to 1,803 and 1,543 m, within 3 m of the logged values. The closest pair among the six records is section C and Mountwow at 2.55 km. The nearest independent prior observation to the revised D is the Shadow Lake core 1.32 km away. No cross-site sums or map-derived thicknesses enter the tables.

SHA-256 of the two NRCS HTML descriptions retrieved 26 December 2026 in the order above is `521246e3f5afc083e5c441a76aee77d8ff900110f72aa7c61e4e757bdbf9e6f5` and `d0fc8e84001867f03519e034d4ab44bf7d01b7c7ed19df923bacf32882baf49f`. The bulletin is the [archived edition](../../sources/mazama/README.md) with SHA-256 `c3817ebbff3285c0dc5081cc612fa8949834341fa2f506e752a55bd384226bee`.

### Two lake records with unresolved thicknesses

[Stone and Fritz (2008), NOAA 2008-070](https://www.ncei.noaa.gov/pub/data/paleo/paleolimnology/northamerica/usa/montana/foy2006.txt) locates a deep Foy Lake record at 48.1648° N, 114.3589° W in 42 m water. Part 3 marks Foy-912 and Foy-960 as top and base. Column 1 contains sample numbers. Column 3 uses adjusted depths after ash and slump removal and has no value for Foy-960. The difference of 48 in sample number does not validate a 48 cm physical section without an original depth key. The Shuman A and C sites remain independent. Keep the exclusion of B2020-128.

[Steinman et al. (2016), Lime Lake, Washington, NOAA chronology](https://www.ncei.noaa.gov/pub/data/paleo/paleolimnology/northamerica/usa/washington/lime2016iso.txt), lines 81–119, gives a 1 cm interval at 306.4 cm for the Mazama date. The same 1 cm field applies to isotopic dates and tephra age ties. Without a separate contact log, a dating sample cannot supply the whole ash thickness at S2016-LIME.

## Regional fit after the field review

The [map from the preceding survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/90f99598a9c0328b48850ee67721c5dcff86613b/eruptions/mazama/results/angular-reach+regional-flanks/deposit.png) uses 328 regional observations. There are 541 entries in the phase register. With Angular Reach and regional flanks, the whole-Earth median map integral changes from [98.7654 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/2d6c31bc630db1ad4f19b26f5d083991d1cfc515/eruptions/mazama/results/angular-reach+regional-flanks/README.md) to **98.2017 km³**. Exploratory omission of the five new Rainier stations while retaining the McNeeley correction gives 98.264 km³. Omitting only the conditional Unicornpeak ceiling gives 98.147 km³. These are sensitivity checks on the median map. Each check removes the named rows before fitting, without moving neighbouring sites. Use the primary model and the same whole-Earth integration settings.

The 1 cm outline contains 298 of 328 sites. The broad northeastern lobe extends beyond the northernmost controls. Rainier medians span 4.03–4.46 cm. The 4.21 cm estimate at McNeeley falls below the 5–6 cm log. Poorer quadrant coverage and the southern gap limit extrapolation.

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.854 (51) | 88.7% | 0.666 (131) | 0.179 (115) | 2.880 (31) |
| Quadrants | 2.337 (51) | 78.3% | 1.223 (131) | 0.106 (115) | 3.461 (31) |
| Outer distance band | 1.507 (20) | 95.0% | 0.554 (2) | 0.221 (52) | 2.710 (8) |

Measured negative log loss before and after the change, in table order, was 1.869 → 1.854 · 2.333 → 2.337 · 1.510 → 1.507. Smaller values indicate better prediction. Compare like observation types. The 95% column is measured coverage averaged across populated folds. Outer holdout membership compared with the previous edition — Added `B2020-133`. [Predictions by fold](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/mazama/results/angular-reach+regional-flanks/folds.csv).
