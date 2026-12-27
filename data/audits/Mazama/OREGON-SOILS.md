# Three Mazama ash mantles in Oregon

The [soil sections](oregon-soils.csv) add three conditional ceilings to the [preceding survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a9e46673/data/inputs/mazama-expanded-reported.csv). Each US National Cooperative Soil Survey **Typical Pedon** has a forest floor, a continuous ash-rich mineral mantle and an abrupt boundary with a buried soil. Use the entire local mineral mantle once. The **Remarks** or **Geographic Setting** identify its source. These are field correlations without independent dates at the pits.

## Reading the contacts

Depths are inches below the top of the litter. The last column converts the difference to centimetres using 2.54 cm per inch. The decimal places preserve the conversion.

| Series and revision | Logged depth and preservation | Conditional upper limit |
|---|---|---:|
| [Steiger](https://soilseries.sc.egov.usda.gov/OSD_Docs/S/STEIGER.html), June 2011 | The survey explicitly describes airfall. Under 3 inches of ponderosa litter, A, Bw, BC and C span 3–52. BC and C are loose, single-grain coarse sands. Burrows cut C but thin internal layers remain and its base against 2Bwb is abrupt and smooth. Exclude the underlying loam despite its minor ash content. | 124.46 cm |
| [Shukash](https://soilseries.sc.egov.usda.gov/OSD_Docs/S/SHUKASH.html), June 2011 | Oi and Oe cover A, Bw1, Bw2 and BC at 2–41. Loose BC has 25% pumice and an abrupt wavy base on buried 2Bwb with 55% hard gravel. The colluvium is below the mantle. | 99.06 cm |
| [Deepdish](https://soilseries.sc.egov.usda.gov/OSD_Docs/D/DEEPDISH.html), January 2001 | On 5 November 1998 the level depression floor under lodgepole pine had one inch of litter. A, AB, Bs, BC and Cg span 1–103. The loose, single-grain Bs, BC and Cg contain 70%, 70% and 60% pumice gravel. The white Cg ends abruptly and smoothly on buried loam 2Ab. The depression can collect additional pumice. | 259.08 cm |

As at [Unicornpeak](RAINIER.md), the contact pair bounds the retained share. The distinct substrate, cover and open packing support conditional transfer to original bulk fall. At Shukash and Deepdish the separated mantle and coarse pumice support local fall by interpretation. No profile quantifies settling, root disturbance or erosion before forest cover. Loss of late fine ash, downward mixing or compaction can defeat the ceiling if greater than soil addition, earlier fallout or local focusing. At Steiger the burrows and ash in the underlying horizon warrant particular caution. Test omission together.

In the [phase register](../../inputs/mazama-phases.csv) mark the observed local package complete and undifferentiated. No pit distinguishes the basal and divider ashes, lower and upper pumice, or late co-ignimbrite ash. Potential older products including Cleetwood and the debated early lower pumice can increase the host thickness. Thus these are neither primary point estimates nor lower bounds. Do not convert soil percentages to thicknesses.

## Identifying the pits

Use the **Type Location** for each pedon. The [BLM Oregon section query](https://gis.blm.gov/orarcgis/rest/services/Land_Status/BLM_OR_PLSS/MapServer/4/query?f=json&where=FRSTDIVID+IN+%28%27OR330230S0100E0SN200%27%2C%27OR330340S0070E0SN040%27%2C%27OR330320S0072E0SN190%27%2C%27OR330190S0080E0SN350%27%2C%27OR330330S0100E0SN320%27%2C%27OR330210S0080E0SN170%27%2C%27OR330330S0072E0SN240%27%2C%27OR330330S0072E0SN250%27%2C%27OR330260S0090E0SN090%27%29&outFields=FRSTDIVID&returnGeometry=true&outSR=4326) returns longitude and latitude in EPSG 4326. At the two quarter-quarter sites use the approximate centre of the named tract. Interpolate the four exterior section corners bilinearly at the stated fractions east and north of the southwest corner. Allow about 300 m to a tract corner and additional cadastral error. Six decimal places allow replay.

* Steiger, T23S R10E section 20, SW of NW. Fractions 0.125, 0.625 give 43.567999° N, 121.562937° W. [3DEP](https://epqs.nationalmap.gov/v1/json?x=-121.56294&y=43.56800&wkid=4326&units=Meters) gives 1,312 m, within the series elevation band. The nearest previous section is Young 69, 4.27 km away.
* Shukash, T21S R8E section 17, SE of SW. Fractions 0.375, 0.125 give 43.747272° N, 121.797467° W. [3DEP](https://epqs.nationalmap.gov/v1/json?x=-121.7974669&y=43.7472722&wkid=4326&units=Meters&includeDate=true) gives 1,511 m within the published band. North Twin Lake is 3.38 km away.
* Deepdish, 43°20′16″ N, 121°39′56″ W. Adopt the printed angular pair, datum unspecified. The alternative 100 ft east and 1,310 ft south of the northwest corner of T26S R9E section 9 gives 43.337758° N, 121.666766° W, about 98 m west. Allow at least this discrepancy. Young 34 is 2.78 km away. Keep the two sections independent despite the uncertainty of the older map.

## Alternatives checked

The other Oregon profiles do not justify the same transfer. [Lapine](https://soilseries.sc.egov.usda.gov/OSD_Docs/L/LAPINE.html) logs air-laid pumice from the surface to buried soil at 60 inches. Its section 24 offset lies about 0.79 km north of the [GNIS](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames_OR_Text.zip) Sugar Hill summit 1150534 in section 25. The surface lacks a covering horizon. [Shanahan](https://soilseries.sc.egov.usda.gov/OSD_Docs/S/SHANAHAN.html) starts at the surface and explicitly records material from above and below within C (15–26 inches). At [Timbercrater](https://soilseries.sc.egov.usda.gov/OSD_Docs/T/TIMBERCRATER.html) C1 and C2 span 16–62 inches without a recovered base or diagnostic climactic contact. The near-rim pumice cannot safely supply a climactic minimum. [Cupper](https://soilseries.sc.egov.usda.gov/OSD_Docs/C/CUPPER.html) has a cultivated surface above its buried soil at 26 inches. [Maklak](https://soilseries.sc.egov.usda.gov/OSD_Docs/M/MAKLAK.html) is a flow deposit and [Tutni](https://soilseries.sc.egov.usda.gov/OSD_Docs/T/TUTNI.html) records water redeposition. Keep these observations outside the principal input.

SHA-256 of the original HTML and BLM JSON retrieved 27 December 2026 UTC follows.

| Record | SHA-256 |
|---|---|
| STEIGER | `6f542cf0c55376f2ab19b2c00fe23392fbf9cfbfec362dc06721441250b99642` |
| SHUKASH | `2e28a68943f9864dbb3f14c05b8952ae5a21b65367d3be1916b66e9bbb7cbf3c` |
| DEEPDISH | `89660684fd7ce647f23c9a6166b1e916f356032d2a6c1b9de346781cf4552c25` |
| LAPINE | `6ad52f72d732a9498bb1994c6566c6385607bdefda7553559786cbb5cc85f0f6` |
| SHANAHAN | `91319258700ec13daae67446d295a19ea7f708b0a580bceb03ca004f23a35142` |
| TIMBERCRATER | `5f744a5085166418a5cd834904cedbf240af735935b7b98bb809429cefa03d21` |
| CUPPER | `f1cf8e59c27a45d72f3fb185f6405a7546d19b6f9b3b29a8b20587dab8a23b2c` |
| MAKLAK | `47057b715ca3021ce7432759492add3987f0861f51c31349fe8700a4ba91dfc1` |
| TUTNI | `3eb3251554765e06cdadedf7b1756e378a286aa107ebfd27104ee17e784e2784` |
| BLM sections | `b6b98f2cd7d7f8aa4d67e74a3b5885b4a0a97cc68558ba3b2757e9f71948c29c` |

## Steered Phase Shapes check · 27 December 2026

The [published reconstruction](../../../eruptions/mazama/README.md) uses one observation per accepted position and the terminal exponential. Omitting the new observations reproduces the preceding volume of **103.47480 km³**. With them it is **103.34348 km³**.

The fitted medians at Steiger, Shukash and Deepdish are 78.66, 37.86 and 157.38 cm. Each lies below its ceiling. Leave out just Steiger, Shukash or Deepdish and the bulk estimates become 103.436, 103.339 or 103.382 km³. Omit all three to remove the assumption of mantle retention. Detail plates 15, 16 and 13 locate the pedons.

Measured negative log loss for geographic blocks, quadrants and the distal band, in that order, changes as follows.

1.851 → 1.844 · 1.956 → 1.957 · 1.522 → 1.509

Distal test membership compared with `a9e46673`. Added `B2020-072`. The table gives the new scores by observation type and the nominal 95% interval coverage for measurements. Sample counts appear in parentheses.

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.844 (53) | 89.3% | 0.654 (131) | 0.334 (127) | 2.786 (31) |
| Quadrants | 1.957 (53) | 95.1% | 1.152 (131) | 0.169 (127) | 2.852 (31) |
| Outer distance band | 1.509 (21) | 95.2% | 0.306 (2) | 0.463 (55) | 2.422 (8) |
