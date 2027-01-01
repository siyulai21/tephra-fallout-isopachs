# Hudson, 8–15 August 1991

**Current survey, 1 January 2027 UTC.** The [register](../../inputs/hudson-1991-phases.csv) has 186 rows at 166 sections, 103 complete and 63 partial. The [reported survey](../../inputs/hudson-1991-fissure-reported.csv) and [fitting survey](../../inputs/hudson-1991-fissure-fitting.csv) include 161 sites with 101 measurements, four intervals, 54 minima and two conditional ceilings. Keep five interim accounts separate from that survey. In the section analysis four still supply minima, and the fifth has no whole-deposit bound. [77 remaining archive sites](archive-epma.json) · [Source and edition hashes](fissure-provenance.json) · [Reconstruction](../../../eruptions/hudson-1991/README.md) · [Atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#hudson-1991)

## The 9 August road survey between Coyhaique and Puerto Chacabuco

**One new Phase I estimate and one corrected position, 1 January 2027 UTC.** [Hepp, Ruiz & Besoain (September 1991), INIA-238](https://hdl.handle.net/20.500.14001/34240), PDF pp. 4, 8–9, supplies the missing road log for [Besoain et al. (1995), pp. 210–212, 216](https://oes.chileanjar.cl/files/V55I3%20-%204A02_es.pdf#page=7). The five soluble fluoride measurements in the report's Table 1 match all five samples in the article's Table 5, including a distinctive low Cu value of 9.4 mg/kg for 4a. This resolves the earlier [farm survey](#the-two-farm-surveys) conflict. Use [these five linked positions](aysen-fields.csv) once. The earlier article-only decisions below serve as history. The register now has 72 certain, 45 ambiguous and 69 unknown phase rows.

| INIA km from Coyhaique | F mg/kg | 1995 sample | Local interpretation |
|---:|---:|---|---|
| 0 | 693 | 5a | BR5A. Retain the later estimate with the conflict below. |
| 12 | 554 | 1a | BR1A. Move from the Villa Baguales access to the Puente Baguales sector. |
| 39 | 443 | 2a | BR2A. Villa Los Torreones at the west X-572 junction. |
| 50 | 348 | 3a | BR3A. Retain the Viviana Sur access. The alternative X-500 to Viviana is closer to the printed distance. |
| 68 | 444 | 4a | **BR4A**. Road between Puerto Aysén and Puerto Chacabuco. |

**Thickness.** Table 8 assigns 80 t/ha to 4a. On the authors' scale of 10 t/ha per mm on p. 211 this gives **8 mm = 0.8 cm**. The original report estimates about 5 mm near Puerto Aysén and under 10 mm toward Chacabuco. It describes subjective estimates and resident reports. Keep 0.8 cm as an approximate Phase I measurement and a conditional minimum for both falls together. This assumes the later load applies to the sampled sector and the retained ash was locally deposited. It may reuse the town estimate. H91-PC retains Naranjo's separate 5–7 mm observation. Test the [earlier survey without the road station](https://github.com/siyulai21/tephra-fallout-isopachs/blob/2f5dbc4a164c84f356adad6b1036816624d5dc3a/data/inputs/hudson-1991-phases.csv) and a lower reading of 0.7 cm from the 1995 description on p. 208.

The report gives 2–3 mm over the intermediate sector without site-specific depths. At Coyhaique it estimates only 200–300 kg/ha, equivalent to 0.002–0.003 cm on the later conversion. This conflicts with the repeated 5 t/ha in the paper. Retain the later 0.05–0.1 cm interpretation with 0.002 cm as a weaker alternative. No second measurement or field density is established.

**Position replay.** Use the [MOP layers and route interpolation](#kilometre-stations-around-lago-general-carrera) with the registered response hashes. Bridge 71P10028 (spelled BGAGUALES 2) lies within 4 m of Ruta 240 km 2.298 on OBJECTID 123582. Adopt the rounded bridge location, −72.133°, −45.501°. Bridge 71P10015 at Ruta 7 km 591 lies beyond the turn to the ports at km 596.997. The old town-access proxy was at Ruta 240 km 0. Using km 12 at the bridge, the inferred odometer offset is 12 − 2.298 = 9.702 km. The X-572 west end (road 123792) at 29.233 gives 39 − 29.233 = 9.767 km independently. At Viviana the junctions are farther off, around km 34.28 and 36.645 versus 40.298 expected. Historical road changes or rounded mileage can shift the positions by several kilometres.

For BR4A use 68 − 9.702 = 58.298 km on 123584, or −72.7061°, −45.4303°. This lies 3.23 km from PA and 9.55 km from PC. Both revised coordinates sample ESA WorldCover 2021 tile S48W075 class 10 using the method below. This modern check cannot locate the actual collecting surfaces.

**Second survey.** [INIA PDF](https://biblioteca.inia.cl/server/api/core/bitstreams/e90b52f4-a311-4844-9fe5-a68bc5e283b7/content), pp. 2, 4, 14–15 and 18, dates the General Carrera measurements to 22–24 August. Fig. 3 repeats the 23 stops of the later Fig. 5 in order. Stop 12 appears labelled km 255 versus the later reading 225. Neither has a readable bar. Stop 13 is near 1 cm, compatible with the lower end of BR13. The authors observed wind redistribution at Villa Cerro Castillo, Puerto Ibáñez and Chile Chico, and incorporation into soil at Mallín Grande, Guadal and Murta. Their Table 5 distinguishes Puerto Ibáñez Chacra 1 and Chile Chico Chacras 1–4, the two Fachinal road distances, Valle Murta km 169, three levels at Bajada Cofré km 149 and Río Manso km 120. No separate depth or coordinates for the farms or thickness of the Cofré levels. The 149 label conflicts with the traverse order around km 155. Retain the named Cofré position. Do not add repeated analyses or sectors as independent sites.

Keep Posesión and the Falklands (p. 14) as reports of reach without verified ground thickness. El Blanco was a control described as unaffected by the second eruption, with no detection limit (p. 4). Puerto Tranquilo, upper Río Ibáñez and adjacent valleys on pp. 26–27 have only relative, regional or indirect accounts. The forest project [INFOR 11363](https://hdl.handle.net/20.500.12220/11363) had no downloadable field report in its repository bundles. INIA and INFOR searches used Hudson, Hepp and cenizas. SEGEMAR and SERNAGEOMIN searches were unavailable.

## Kilometre stations around Lago General Carrera

**31 December 2026 UTC.** Nine bars in [Besoain, Ruiz & Hepp (1995), Fig. 5, p. 212](https://oes.chileanjar.cl/files/V55I3%20-%204A02_es.pdf#page=9) have road distances in place of town names. Their order constrains the route sufficiently for **approximate positions**. These are agricultural measurements about ten days after the start of Phase II. Each interval covers the second fall as reported at one site. It cannot rule out local fallout during Phase I. Use partial coverage and a conditional minimum at the lower endpoint for both August falls combined. This assumes the retained ash represents primary fallout without substantial inflation by drifting, snow or soil. Early erosion, especially after 16 August, remains possible. The register has **71 certain, 45 ambiguous and 69 unknown** phase rows. Certainty here concerns the reported fall only.

The [ledger](aysen-fields.csv) appends these observations to the twelve below. The [previous register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a27fabade74b5f4deccc6ffa17bcdc64aa78ce2f/data/inputs/hudson-1991-phases.csv) omits the group. I rechecked pp. 205, 211–212, all 23 labels and the [bar readings and scale](#aysén-forest-and-farm-surveys) against the original. In particular, BR13 has a short horizontal stroke above the baseline. At stop 12 the baseline alone supplies neither thickness nor detection threshold. Of 23 stops, 16 now supply individual readings, six named places retain their earlier representative readings (4, 5, 10, 11, 14 and 23) and one remains blank. The Phase I farm observations are unchanged.

| Fig. 5 stop | Printed km | Present route, approximate km | MOP road ID | Phase II, cm | Closest previous fitted site, km |
|---|---:|---|---:|---|---|
| BR02 | 110 | X-65, 21.109 | 123579 | 2.5–3.5 | JA12, 0.16 |
| BR03 | 115 | X-65, 26.109 | 123579 | 2.5–3.5 | N04, 1.52 |
| BR07 | 15 | 265 CH, 101.891 | 133191 | 6.5–8 | B05, 1.48 |
| BR08 | 40 | 265 CH, 76.891 | 133190 | 4.5–5.5 | B08, 0.70 |
| 12 | 225 | 7, 829.943 | 145090 | Unreadable | N07, 5.96 |
| BR13 | 220 | 7, 824.943 | 145090 | 1–2 | N07, 2.22 |
| BR16 | 169 | 7, 773.943 | 145100 | 4.5–5.5 | BR17, 7.95 |
| BR18 | 155 | 7, 759.943 | 145100 | 29.5–30.5 | K27, 1.12 |
| BR20 | 132 | 7, 736.943 | 145100 | 26.5–27.5 | K32, 0.56 |
| BR22 | 105 | 7, 709.943 | 145074 | 4.5–5.5 | N05, 6.41 |

**Route replay.** Repeated the [MOP road and bridge queries](#where-the-measurements-can-be-placed) on 31 December. Both SHA-256 values and the journal scan matched the [receipt](fissure-provenance.json). For each road OBJECTID sum WGS84 ellipsoidal segment lengths along the single path. Interpolate kilometres at each vertex as (KM_I + KM_TRAMO × cumulative length / path length) / 1000. Use the nearest vertex on the main road to each junction or bridge. Round that kilometre to three places, then interpolate longitude and latitude along the road for each estimated stop and retain four decimals. The digits allow replay only. Field uncertainty can exceed several kilometres. No contour, thickness trend or model output determined the positions.

* On Ruta 7 the turn to Puerto Ibáñez (X-65) is at 693.834, Villa Castillo (X-720) at 702.310, Manso at 720.930, Cajón (X-726) at 739.784, Cofré (Las Ovejas) at 764.290, Traihuanca at 783.129 and the turn to Murta (X-731) at 798.065. The MOP bridge register independently gives 721, 764 and 783 at the three river crossings used here. The crossing positions fall within 4 m of the nearest road vertices.
* Infer a shared odometer origin on the approach from Coyhaique. With unchanged distances, station 22 must be beyond Villa Castillo (origin > 702.310 − 105), and station 20 short of Cajón (origin < 739.784 − 132). The Puerto Ibáñez town proxy N04 at X-65 km 28.874 further limits the origin to below 693.834 + 28.874 − 115. This gives 597.310–607.708 km. Use the road junction with Ruta 243 CH (Coyhaique start, OBJECTID 126049) at 604.943 as a reproducible city approach. Add each road label from 12 to 22 to that value. For 2–3 also subtract 693.834 at the branch. All adjacent named stops retain their order. An origin at the turn to Ibáñez itself would put both stops far beyond the town. These checks assume the 1991 mileage continued at the turn.
* On the south shore the road numbers increase eastward, opposite the traverse. The Bahía Jara and Fachinal access roads X-763 and X-765 join 265 CH at 108.076 and 72.747. The order Bahía Jara, 15, 40, Fachinal requires an origin between 112.747 and 123.076. Subtract 15 and 40 from 116.891 at the Chile Chico junction with X-753 (OBJECTID 133199). Vásquez and Las Cabras bridges give 99.785 and 78.970 against register km 100 and 79.
* Under a different historical road alignment or reset, the mileage offsets may change together. The order constraints are conditional checks only. For a placement stress test use origins 597.4 and 607.6 on Ruta 7 and 112.8 and 123.0 on 265 CH. For a more conservative transfer omit all nine. The [ESA WorldCover check](#where-the-measurements-can-be-placed) gives classes 50, 60, 30, 60, 10, 10, 30, 50 and 50 in ledger order, excluding the blank. All are land classes. Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.

**Dependencies.** Compared against 151 previous survey positions and 77 archive positions. BR02 is near a later peat trench, BR16 about 36 m of sample-only K23, and BR18 and BR20 near later Kratzmann columns. BR03 is 1.23 km from unresolved B03. The original storm reports at N04 and N07 precede the road survey. Banks and Iven B05 and B08 could overlap the south-shore stops. Their positions, reading labels and attribution to a different survey do not identify a shared measurement. BR07 at km 15 also differs from B07, 7.5 cm at modern km 89.96. Retain the separate traverses, with no claim of independence or measurable temporal change. Do not reuse an archive sample as a second thickness. The original field sheets would be needed to separate repeated visits from neighbouring pits.

Crossref searches on `Hudson cenizas erupción 1991 Aysén bosques Sudamérica` and `Hepp Kelm Reid cenizas Hudson 1991` yielded no survey key. OpenAlex rate-limited `Hudson 1991 ceniza espesor` and the DataCite Aysén query timed out. A dated road log, farm coordinates or the original Banks and Iven register could supersede these proxy locations and resolve overlap.

## Aysén forest and farm surveys

**30 December 2026 UTC.** [Twelve additional localities](aysen-fields.csv) bring the phase assignments to 62 certain, 45 ambiguous and 69 unknown. Each new section documents one fall. Use a single thickness or interval for that fall, and only its lower endpoint as a conditional minimum for both falls combined. No author excludes all other local deposition. `certain` describes which fall the investigator identified. It says nothing about the accuracy of the position or the preservation of the bed. No correction for compaction, drift or slope was applied. Compare with the [preceding register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e87287a3bf1849606043726292f3d9f1a0daee2c/data/inputs/hudson-1991-phases.csv).

### Estero el Alto

[Flores Haltenhoff (2017)](https://hdl.handle.net/11594/2614), pp. 6–7, 11, 19–20 and Fig. 3.1, reports **32–59 cm, median 39 cm** of the coarse 1991 horizon over finer paleosol. The author identifies the second fall at this site. The 5–10 mm number is pumice grain size. The five 29.5 ± 2.5 cm cores per horizon were hydraulic specimens taken outside the basin. Neither gives another bed thickness.

* H91-EA17 represents one 5,900 m² headwater basin on a tributary of Río Ibáñez. Convert 46°15′26″ S, 72°23′43″ W as WGS84. The published 58 km SE compares with 59.52 km from the catalogue vent. The 1,020 m elevation compares with 1,025 m at pixel (77, 5) of the [Terrarium elevation tile](https://s3.amazonaws.com/elevation-tiles-prod/terrarium/12/1224/2643.png), origin at top left, `256R + G − 32768`. Nearest prior survey site K33 is 15.59 km away and nearest unused archive position K37 is 11.17 km away. Distances here use a 6,371 km sphere.
* Section 2.2 says **19 augered pits** to bedrock. Section 3.1 and the plot have **20 sites**, with no key connecting the slope observations to the plan numbers. Plotting the recent horizon gives approximately 27–110 cm across all slopes. The discrepancy with the printed range matters. Steep sites may have received material from upslope even under the mature beech canopy. The author discusses changes above 23–27° and possible early movement.
* To check the printed summary privately, open [PDF page 17](https://repositorio.udec.cl/server/api/core/bitstreams/11e1f419-489e-418c-b4d9-0ce637011f39/content#page=17) in PyMuPDF. Use the centres of the 20 open and 17 filled circular paths in Fig. 3.1b, excluding the two legend symbols. In upper-left page points, slope in degrees is `50(x−365.0826)/(524.3001−365.0826)` and depth in cm is `200(497.8123−y)/(497.8123−383.7064)`. Round both to integers. The gentle cluster at 3–16° gives recent depths 32, 34, 36, 37, 38, 39, 41, 43, 43, 44, 59 and paleosol depths 118, 121, 121, 123, 125, 130, 139, 161. Both published ranges and medians (39 and 124) match exactly. The slope selection is inferred. Widening it to 22° admits 28 cm. Retain one printed interval conditional on local preservation. A weaker 28 cm minimum or omission tests this assumption.

### The two farm surveys

[Besoain, Ruiz & Hepp (1995), Agricultura Técnica 55, 204–219](https://oes.chileanjar.cl/files/V55I3%20-%204A02_es.pdf) separate the northern ash of **8 August** (16 hours) from the second eruption beginning on 11 August, peaking on 12 August and declining from 15 August (pp. 204–205). The English summary's 08.09.91 conflicts with this chronology. All five northern samples and 12 of 26 southern samples were selected for study. Table 2, p. 210, reports bulk SiO₂ values of 51.4, 52.6, 52.8, 51.9 and 53.2 wt% for 1a–5a versus 58.4–62.7 for the seven southern analyses. This supports the authors' division into two groups. Neither the chemistry nor thicknesses identify internal Phase II units.

**Northern sites, Phase I.** Tables 2–5 fix the first five names. Pages 208 and 211 explicitly assume 1 mm corresponds to 10 t/ha. Dividing the authors' own approximate loads in t/ha by 100 recovers their thickness estimates in cm. Site-specific values take precedence over the 3–4 mm average given for the intermediate area. The loads are dependent on thickness and supply no extra observations.

| Sample | Locality | t/ha, p. 211 | Decision |
|---|---|---:|---|
| 1a | Baguales | 60–70 | BR1A, 0.6–0.7 cm. See the map conflict below. |
| 2a | Torreones | 40–60 | BR2A, 0.4–0.6 cm. Table 8 agrees. Possible admixture of soil, p. 207. |
| 3a | Viviana | 30 | BR3A, 0.3 cm. |
| 4a | Chacabuco | 80 | Already PC. Pages 204, 208 and 217 give 7, 7–8 and 10 mm. No distinct farm position. Retain the earlier 5–7 mm account. |
| 5a | Coihaique | 5 | BR5A, 0.05–0.1 cm. Called trace on p. 208, quantified again in Table 8 and rounded to 1 mm on p. 217. Organic soil admixture on p. 211 makes this a weak estimate. |

**Southern sites, Phase II.** Page 212 explicitly dates Fig. 5 to ten days after 12 August, about **22 August 1991**. The left axis measures thickness. The right axis estimates load. The printed density unit in the caption is inconsistent with p. 211 and the tabulated loads. Use the cm scale directly. Fig. 5 station numbers run in traverse order and **differ from Table 3 sample numbers**. Join by name. The table below gives the 30 December decisions. The [kilometre review](#kilometre-stations-around-lago-general-carrera) supersedes the road deferrals. The numeric suffix after BR is the traverse station.

| Fig. 5 | Site | Table 3 | Decision and cross-check |
|---|---|---|---|
| 1 | Cruce Castillo | 4 | BR01, 2–3 cm. Distinct junction 7.15 km from the villa at station 23. |
| 2–3 | km 110, 115 | — | Both about 3 cm. No secure 1991 road datum. |
| 4 | Puerto Ibáñez | 6 | About 4 cm, also p. 212 and 400 t/ha in Table 8. Fig. 6a gives 4–5 cm. Retain N04, 4.5 cm. |
| 5 | Chile Chico | 2, 7, 26 | About 10 cm. Table 8 gives 1,000 t/ha twice. The farm numbers vary among tables. No defensible separation of the bar from the existing town observations. |
| 6 | Bahía Jara | 9 | BR06, 10 cm on p. 217 and 1,000 t/ha in Table 8. |
| 7–8 | km 15, 40 | — | About 7.5 and 5 cm. Uncertain road origin. Compare B07 and B08. |
| 9 | Fachinal | 17 | BR09, about 5 cm, also 500 t/ha in Table 8. |
| 10–11 | Mallín Grande, Puerto Guadal | 24, — | About 2 and 1 cm versus 0.9 and 2 cm at N03 and N08. No separate positions. |
| 12–13 | km 225, 220 | — | No readable bar at 12. No zero or threshold inferred. About 1.5 cm at 13, road datum unresolved. |
| 14 | Murta | 18 | About 2 cm versus 2.5 at N06. Possible soil mixing. |
| 15 | Traihuanca | — | BR15, 2–3 cm. |
| 16 | km 169 | — | About 5 cm. Road datum unresolved. |
| 17 | Río Cofré | 12 | BR17, 10.5–15 cm. Enclose the 10.5–11.5 cm graphic reading and the 15 cm Bajada Cofré account on p. 212. Treat as one locality, with uncertain equivalence and snow interlayers (Fig. 6b). |
| 18 | km 155 | — | About 30 cm. Road datum unresolved. |
| 19 | Río Cajón | — | BR19, 62–63.5 cm. Early field reading, possibly the area revisited at K17. |
| 20 | km 132 | — | About 27 cm. Road datum unresolved. |
| 21 | Río Manso | 8 | BR21, about 17 cm. Table 8 gives 1,700 t/ha at “Puerto Manso”. Tables 3 and 7 support the river and bridge identification. |
| 22 | km 105 | — | About 5 cm. Road datum unresolved. |
| 23 | Villa Castillo | 21 | About 3 cm and 300 t/ha in Table 8. Page 217 gives 5 cm, agreeing with N05. |

For a private graphical check use PyMuPDF `doc.extract_image(101)["image"]` on the hashed scan, page 9, native 1488 × 2075 pixels. Place the cursor or a small crosshair at each paired x and y below, in order from station 1 to 23, origin at top left. Compare the top horizontal stroke of each bar with the ticks, excluding text and vertical edges.

```text
x  158 179 200 222 243 264 285   307 328 349 370 392 413 434    455    477 498    519 540 562    583    604    625
y  1619.5 1617 1617 1613 1586 1586 1597.5 1608 1608 1622 1626 — 1624 1621.5 1618.5 1608 1581.5 1495 1347 1508.5 1554.5 1607.5 1616
```

Scale in cm as `65(b−y)/(b−t)` with baseline b = 1630.5 ± 0.5 px, tick t = 1337.5 ± 1 px and y ± 1 px. For graphical readings alone take the extrema and round outwards to half cm. BR19 gives 62.45–63.33 before rounding. These ranges cover interpretation of the strokes. They cannot quantify field variation, erosion, compaction or mixing.

### Where the measurements can be placed

The [ledger](aysen-fields.csv) gives longitude first. Farm positions are **locality estimates** with errors potentially several km or more. No farm GPS coordinates were recovered. The [1982 census](https://bibliotecadigital.ciren.cl/handle/20.500.13082/17635), PDF pp. 57, 63, 69 and 83, records Alto Baguales, Villa Los Torreones, Bahía Jara, Fachinal and Viviana. Choose road access or a bridge in the named sector where possible. Retain town points for Coihaique and Fachinal. No thickness, contour or fitted surface was used to choose a location.

| ID | Position evidence | Nearest preceding survey position and distance in km |
|---|---|---|
| BR1A | X-580 start, Villa Baguales on Ruta 240, road 123801 | PA 46.96 |
| BR2A | X-572 west end at Ruta 240, road 123792. The other end is also in Los Torreones. | PA 21.49 |
| BR3A | X-570 start at Ruta 240, Viviana Sur access, road 123699 | PA 17.32 |
| BR5A | GeoNames 3894426, Coyhaique | PA 52.40 |
| BR01 | X-65 start at Ruta 7, road 123579, turnoff toward Puerto Ibáñez | N05 7.15 |
| BR06 | X-763 end at Bahía Jara, road 123741, land access instead of the bay centre | C-CCL3_01 2.75 |
| BR09 | GeoNames 3889640, Fachinal, also served by X-765, road 123761 | B08 4.99 |
| BR15 | Ruta 7 Puente Traihuanca, bridge 71P40005 | N06 15.42 |
| BR17 | Ruta 7 Las Ovejas, 71P40004, watercourse DESLAGCOFRE. Approximate Bajada sector. | K27 4.97 |
| BR19 | X-726 start at Ruta 7 toward Pasarela Río Cajón (road 123750, bridge 71P40059). Puente El Cajón 71P10024 crosses Río El Blanco. | K17 0.78 |
| BR21 | Ruta 7 Puente Manso, 71P40002 | K33 11.42 |

**Map disagreement.** Check Fig. 1 on PDF page 2 (image object 5, 2563 × 3304). Interpolate between 45° and 46° S at y = 1074, 1589 and between 73° and 72° W at x = 1303, 1692 in the north and 1306, 1690 in the south. Using the same origin, Hudson at (1324,1550), Chacabuco at (1376,1308), Coihaique at (1674,1350) and Villa Castillo at (1646,1632) miss the catalogue or named points by about 3.0, 1.4, 4.7 and 4.8 km respectively. The 1a circle at (1407,1283) instead falls near Puerto Aysén, about **50 km** from the named Baguales. The 2a and 3a circles at (1510,1270) and (1550,1286) also reverse the order of the two road accesses. GeoNames places Río Baguales (3898996) within 1 km of the X-580 access. The repeated sample names in the caption and tables take priority over the schematic. A competing interpretation puts BR1A near (−72.735, −45.406), only 3.4 km from PA. Do not use both positions or infer a gradient from their difference.

**Dependence.** BR19 records fresh ash in August 1991. K17 is a later, subdivided 54 cm exposure in 2005 near [RI4](#juncal-alto-and-río-ibáñez). The surveys and dates are distinct but may sample the same road reach. Evaluate omission of BR19 and avoid treating the 8–10 cm difference as a compaction estimate. Archive-only K22, K25 and K38 lie about 1.61, 0.26 and 0.88 km from BR15, BR17 and BR21. These later samples have no direct station identifiers linking them to the early survey. Do not transfer depths between them.

**Coordinate replay.** On 30 December 2026 the Chilean Ministerio de Obras Públicas, Dirección de Vialidad, [roads](https://rest-sit.mop.gob.cl/arcgis/rest/services/VIALIDAD/Red_Vial_Chile/MapServer/3) and [bridges](https://rest-sit.mop.gob.cl/arcgis/rest/services/VIALIDAD/Puentes/MapServer/0) layers returned 201 and 184 features. Append `/query?f=json&outFields=%2A&geometry=-72.85%2C-46.75%2C-71.62%2C-45.20&geometryType=esriGeometryEnvelope&inSR=4326&outSR=4326&geometryPrecision=5&where=1%3D1&returnGeometry=true&spatialRel=esriSpatialRelIntersects` for roads. Replace the envelope with `-72.84%2C-46.75%2C-71.62%2C-45.2` for bridges. Read the indicated endpoint by OBJECTID or bridge point by CODIGO_PUENTE, rounding to 0.001°. [GeoNames Chile](https://download.geonames.org/export/dump/CL.zip) coordinates retain source precision. [Response hashes](fissure-provenance.json) identify the versions used. These live services can change.

For a modern land check, sample the [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221) Map band using `gdallocationinfo -wgs84 -valonly` at the ledger points, tile S48W075 except BR06 in S48W072. Classes in ledger order are 10, 50, 10, 10, 50, 30, 50, 60, 10, 10, 10, 10. None is open water, although the Manso bridge is close to water. This only tests the proxy positions. It cannot establish conditions at the sampling dates. Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. WorldCover and GeoNames are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Source search and unresolved leads

* Universidad de Concepción searches for `Hudson 1991`, `Hudson lapilli`, `Flores Haltenhoff`, `Estero el Alto`, `ladera tefra` and `respuesta hidrológica deposición` recovered the 2017 thesis. Its reference led to the [agricultural journal record](https://www.chileanjar.cl/abstractms.php?cmd=ABSTRACT&lang=ENG&id=733) and the complete scan. Neither the 2016 civil engineering thesis cited by Flores nor an individual depth-to-pit key was recovered. Further leads include Hepp, Kelm & Reid (2015) on Aysén geochemistry and Vogel, Hildebrand-Vogel & Godoy (1994) on forest response. The secondary 30–40 km sector discussed by Besoain et al., p. 216, cannot locate individual forest observations.
* CIREN searches included `Hudson 1991 erupción`, `Bajada Cofré`, `Puente Cajón Aysén` and `Baguales Viviana Torreones`. [Stolpe, p. 71](https://bibliotecadigital.ciren.cl/handle/20.500.13082/33123) describes up to 50 cm of 1991 ash in the Río Cajón–Cerro Castillo sector. The sector is too broad to identify a second site or to impose a ceiling at BR19. CONICET searches included `Hudson espesor`, `Hudson 1991` and `ceniza Hudson`. The [San Julián sample](https://hdl.handle.net/11336/37629), §2.1, collected within hours 550 km SE, supports arrival but lacks a bed measurement. The [farm impact study](https://hdl.handle.net/11336/66182) uses Scasso et al. isopachs to estimate thickness. Neither provides a new field depth.

## Two grass pits at Laguna Serena

**30 December 2026 UTC.** The [field log](../../sources/hudson-1991/terrestrial_measurements.csv) explicitly correlates the upper ash at LS_G02 and LS_G03 with sampled LS_G01. Infer a Phase II contribution at both, with I unresolved. The [22 correlations](horizon-links.csv) now rely on five sampled sections. Before the Aysén additions the register had 50 certain, 45 ambiguous and 69 unknown assignments. No position, width, limit or section coverage changed.

[Lawson, Cutler & Hiles (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1) logged all three pits on 11 January 2020. Rows count the header. Row 26 describes a distinct coarse grey 1991 bed over 8–12 mm of finer grey ash tentatively assigned to 1971. Both were sampled. Row 27 explicitly compares the stratigraphy to LS_G01. Row 28 refers to both preceding pits. The change described in each comparison concerns the **older layer**, from 5–10 mm lenses across about half the area at LS_G02 to flecks on one face at LS_G03. No log says that older ash entered the measured upper bed. Keep the four faces in mm once per pit, with the source's integer rounding.

| Pit, row | Faces in mm | Mean in mm | Retained cm | Distance from LS_G01 |
|---|---|---:|---:|---:|
| LS_G01, 26 | 53, 48, 55, 48 | 51 | 5.1 | — |
| LS_G02, 27 | 52, 47, 57, 45 | 50.25 | 5.0 | 14 m |
| LS_G03, 28 | 56, 65, 51, 49 | 55.25 | 5.5 | 19 m |

Distances follow the spherical approximation below. Both links go directly to the row 26 sample. [Streeter (2024)](https://doi.org/10.60520/IEDA/113146), Analytical Data rows 215–234, identifies LS_G01, [IERTS000D](https://doi.org/10.58052/IERTS000D), Hudson 1991 in columns C, D and O. All 20 pass AJ ≥97 wt%. Normalized SiO₂ in Z spans 61.030–64.078 wt%, median 63.324, entirely within the [Phase II window](#glass-chemistry-and-the-two-august-falls). The [workbook and article hashes](fissure-provenance.json) and the [sample page hash](glass.csv) matched. Derived chemistry retains [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

**Limits.** [Streeter et al. (2024)](https://doi.org/10.3389/feart.2024.1433960), §§2.4, 3.2, 3.5, 4.1 and Table 3, list LS G01 under grass and distinguish the buried 1991 horizon from thinner older ash. Their general woodland spacing cannot supply a contact depth in these grass pits. Three 1971 analyses at the separate woodland pit LS_W03 (rows 255–257) span 61.372–64.736 wt% SiO₂. Chemistry alone cannot distinguish years here. The pit order and field correlation are essential. Neither the limited grain fraction nor the presence of II excludes an earlier fine fall. Short-term reworking and uncertain continuity in the grassy hollows weaken the links. Revert both together to [unknown](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a03d6eb14f021389828a3251f23801af41ca5d84/data/inputs/hudson-1991-phases.csv) to test that assumption.

LS_G04 shows reworking. LS_G05–06 have an older layer but no explicit match of the upper ash to LS_G01. The woodland and lake logs remain separate. At Magdalena the coarse upper bed at LM04–05 resembles sampled LM03, but the explicit stratigraphic comparison connects only the two unsampled drives. Keep their original assignments. The LS_G01 and LS_G02 field photographs 378–380 and 385–387 would help verify the contact, although 378 is also listed for LS_G04.

Crossref and CONICET searches for `Hudson 1991 eruption volcanic ash fall Argentina thickness Patagonia`, `ceniza Hudson 1991 capa depósito Santa Cruz suelo` and `Hudson 1991 core sediment tephra lago Aysen Chile` yielded no additional section. OpenAlex rate-limited the Spanish query. [Wilson et al. (2011)](https://doi.org/10.1007/s00445-010-0396-1), [supplement 1](https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-010-0396-1/MediaObjects/445_2010_396_MOESM1_ESM.doc), Table 1, lists remobilisation at five other volcanoes. The publisher supplied landing pages for the main paper and the [1995 environmental assessment](https://doi.org/10.1007/BF00767868). Those searches left the [original station registers](SEARCH.md) unresolved.

## Matching one ash bed across southern cores and pastures

**Twenty sections now have an inferred Phase II contribution, with Phase I unresolved.** Ten lake drives and ten pasture pits share the logged contacts of four sampled sections. The [link table](horizon-links.csv) distinguishes each measured section from its sampled counterpart. These are four shared correlations. Before the Laguna Serena review, the [phase register](../../inputs/hudson-1991-phases.csv) had 50 certain, 43 ambiguous and 71 unknown assignments. All depths, positions, bounds and coverage decisions are unchanged.

**Field test.** Require a shared description of the ash bed and its bounding materials within one field group, a glass sample from that bed in the same group, and no reported intervening sediment, erosion surface or change of unit. Apply the test separately to each lake and each pasture. [Lawson, Cutler & Hiles (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1) sampled Laguna sin Nombre (CCL1) on 12 January 2020 and Laguna de los Flamencos (CCL2) on 13 January. Rows count the header. Widths follow station order 01 through 06.

| [Drives](../../sources/hudson-1991/lake_core_measurements.csv) or [pits](../../sources/hudson-1991/terrestrial_measurements.csv) | Retained widths in mm | Field link to the sampled bed |
|---|---|---|
| CCL1 cores, rows 24–29 | 70, 65, 62, 48, 88, 48 | Row 24 records one extruded width at CCL1_01. Grey tephra in fine matrix under about 1 cm of organic cover rests on dense light grey clay. Each of rows 25–29 explicitly matches the stratigraphy of the preceding drive. |
| CCL2 cores, rows 30–35 | 83, 89, 141, 100, 80, 83 | Row 30 applies the coarse bed between loose organics and light grey clay, with generally sharp contacts, to all six drives. It mentions sampling despite a negative sample flag. Only CCL2_03, row 32, has a positive flag, sample ID and chemistry. No inference relies on the ambiguous shorthand CCL_01 in row 30. |
| CCL1 pasture, rows 38–43 | 76, 79, 71, 68, 80, 80 | Row 38 describes the same clear, even bed across six sheep pasture pits, diffuse against turf above and sharp against brown fibrous material below. Row 39 identifies the CH1991 sample at CCL1_G02. |
| CCL2 pasture, rows 50–55 | 106, 141, 115, 123, 104, 109 | Row 50 applies both contacts to six pits, diffuse at the root mat and sharp on grey clay. It identifies the CCL2_G01 sample. The four faces average 106.25 mm despite 114 in the mean column. Rows 51, 54 and 55 report tougher turf under rushes. Even bedding need not imply equal widths. |

Verified each position and recomputed the widths from the faces, rounding means to whole mm. Approximate distances from each sampled station to the five others in its group are 116–172, 24–134, 8–40 and 8–28 m respectively, using a local tangent plane on a sphere of radius 6,371 km. Distance checks the scale. The contact descriptions identify the shared beds.

**Glass test.** Rechecked [Streeter (2024), Analytical Data](https://doi.org/10.60520/IEDA/113146) against the [station summaries](glass.csv). Match C and D to the named station and IGSN, O to Hudson 1991, and require AJ ≥97 wt% before reading normalized SiO₂ in Z. Use the [Kratzmann comparison](#glass-chemistry-and-the-two-august-falls). All 79 retained analyses lie outside the 50–54 wt% Phase I window. Seventy fall within 60–65 wt% and all four medians are inside that Phase II window. Keep all nine outliers. The [workbook and paper digests](fissure-provenance.json) matched. Calculations from the workbook retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

| Sample | IGSN suffix | Workbook rows | In II window / retained | Median wt% |
|---|---|---|---|---|
| CCL1_01 | 7 | 131–150 | 20/20 | 63.2805 |
| CCL2_03 | 8 | 151–170 | 17/20 | 63.7180 |
| CCL1_G02 | G | 258–277 | 16/19 | 63.5070 |
| CCL2_G01 | I | 278–297 | 17/20 | 63.2635 |

[Streeter et al. (2024)](https://doi.org/10.3389/feart.2024.1433960), §§2.3–2.4, 3.2, 3.5 and 4.1, pp. 6, 8–10, 13, report a single buried 1991 bed, re-coring when the base was invisible and digging into the substrate on land. They confirm grey clay beneath the ash at both lakes. No log identifies a break within this bed. [Naranjo, Moreno & Banks (1993)](https://bibliotecadigital.ciren.cl/handle/20.500.13082/15896), PDF pp. 20–22, 31 and 33, document repeated fallout in the Chile Chico sector on 13–15 August and wind redistribution by the 17th. [Kratzmann et al. (2010)](https://doi.org/10.1016/j.jvolgeores.2009.11.021), pp. 337–340, contrast the northward first fall with the main fall turning southeast. This chronology corroborates the correlation without assigning a town depth to any section.

An I-only interpretation would require losing the sampled II horizon locally or mistaking a different bed for it despite the shared contacts. Retain **II or I+II** conditional on the bed match. The 63–500 µm aliquots cannot exclude an earlier fine contribution. No local pulse split follows. Shallow-water mixing, compaction, wind loss and trapping under turf can blur contacts and bias thickness (Streeter §§4.1–4.3). Test the shared assumption by reverting all 20 together to [the earlier unknown assignments](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7e7b98421775f74dd63e91fbeb88507dace29068/data/inputs/hudson-1991-phases.csv).

**Limits.** The CCL3 dark mud description in core row 36 lacks a six-drive correlation. The CCL2 and CCL3 shrub notes describe common cover and sampling conditions without shared bounding contacts. The paired CCL1 shrub beds lack separate glass analyses. None inherits a phase. Individual chemistry or additional field logs distinguishing the two August falls would supersede these conditional inferences.

**Archive cross-check.** A DataCite search for “Hudson 1991 tephra” returned [Newcastle 34507413 v1](https://doi.org/10.25405/ncl.34507413.v1). Its [single file](https://ndownloader.figshare.com/files/70126296) (SHA-256 `c4d745070bc94802239deba8828374f83e0ef2902670925696dc17c3bcafc68b`) is another copy of the 2024 paper. Table 3, p. 11, lists each of the four sampled stations under its own lake and environment. Table 2, p. 10, repeats 70 and 141 mm for the two cores. Neither supplies extra depths. Crossref “Hudson 1991 Chile Chico depósitos ceniza lago tephra registro” and CONICET “Hudson” “1991” “espesor” led back to existing chronology and unrelated records. No additional locality or measured phase increment emerged.

## Laguna Magdalena and the station glass analyses

We recovered [Streeter (2024), EarthChem 113146, v1.0](https://doi.org/10.60520/IEDA/113146) through the [public download](https://ecl.earthchem.org/view.php?id=3146). The workbook matches the posted SHA-1 `cc46aa58aaf28b0505ec2bd1ea32d189138bc1ea`. The [station summaries](glass.csv) include calculations from that source under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). No workbook is redistributed. These analyses replace the pooled inference for 14 earlier observations and support two additional local bounds. The [earlier register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/50c7c3ea93204a207a7072a3a944c1cffd742972/data/inputs/hudson-1991-phases.csv) preserves the control.

**Two January 9, 2020 drives.** [Lawson, Cutler & Hiles (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1), [core register](../../sources/hudson-1991/lake_core_measurements.csv), rows 17–18, and [Streeter et al. (2024)](https://doi.org/10.3389/feart.2024.1433960), §§2.4–2.5, 3.2–3.5, 4.1, 4.3 and Tables 1–3. Table 2 prints LMO1a and LMO2. The identities match by sequence, catchment and thickness in mm. Retain the GPS fixes as given, assuming WGS84. LM01 is a failed recovery at a different position. Its zero supplies no limit.

| Drive, sample suffix | Water depth | Four mixed layer widths, mm | Mean as published | Maximum width divided by ten |
|---|---:|---|---:|---:|
| LM01a, 4 | 5.2 m | 80, 95, 100, 110 | 96 mm | ≤11 cm |
| LM02, 5 | 4.7 m | 85, 80, 90, 85 | 85 mm | ≤9 cm |

The field team saw a pale fine layer mixed with lake sediment, with relatively distinct margins at LM01a and a matching description at LM02. They extruded the visible layer for analysis, repeated cores with unseen lower contacts, worked at least 5 m from shore and found one discrete CH1991 horizon. This very small basin has no notable inflow. All 45 screened 1991 analyses from the two layers fall in the Phase II comparison window. Infer recovery of the full local package, including any unresolved first fall. Use the thickest of the four sides to allow for the uneven contacts. The other three sides and the mean are checks on the same package. The extra sediment and organic matter make the mean unsuitable as a direct reading of the ash alone.

**Transfer assumption.** The original fallout must fit inside the largest enclosing mixed layer at comparable packing. The unusually low dry densities (0.15 and 0.16 g/cm³, versus 0.50 at deeper LM03), organic contents of 23.6 and 8%, visual margins and buried fine material support a relatively open fabric and retention. The authors also found a general tendency toward thicker preserved beds in these northern lakes. The observed inorganic loadings of 1.48 and 1.39 g/cm² give a check. Even assigning the entire residue to the eruption, the two ceilings require an effective retained mass per cm of original fall of at least 1.48/11 = 0.135 and 1.39/9 = 0.1545 g/cm³ respectively as sufficient conditions. At an illustrative 0.50 g/cm³ initial density these require about 27% and 31% retention. LM03 is a comparison only. Neither original density nor recovery fraction was measured. The Table 2 densities nearly equal loading divided by mean width despite different organic conventions in §2.5, so do not count these as independent calibrations. Mixing with other sediment can relax the requirement. Loss toward the deeper basin, erosion or compaction could violate it. Test both bounds together by omission and by doubling the ceilings.

**Reading the workbook.** In Analytical Data use sample C and IGSN D together, trimming spaces at LS06 and ignoring case at CCl3_S02. Match all 19 pairs to the [21 registered samples](glass.csv). C and H suffixes have no analyses. Use E = glass, F = N, X = single. Row 378 separates the 294 standard analyses below it. Column O assigns 364 of rows 11–377 to 1991 across 18 sites. The three unsieved LS_W03 analyses at rows 255–257 concern 1971. The text in §3.5 gives 367 shards at 20 locations. No additional station can be assigned from that count.

Apply §2.7's 97 wt% screen to the original total AJ. Only row 258 (CCL1_G02, 87.9936) fails. For each sample report the count before and after, extrema and median of normalized SiO₂ in Z and median K₂O in AH, all in wt%. The [Kratzmann comparison](#glass-chemistry-and-the-two-august-falls) gives 350 of 363 screened 1991 entries in 60–65 wt% and none in 50–54. Every 1991 site has a median in the higher window. Preserve all 13 outlying analyses in the summaries. The older LS_W03 glass also overlaps this window. Local stratigraphy and the source assignments remain essential. A 63–500 µm aliquot cannot rule out unsampled Phase I material or apportion the whole bed. Keep II or I+II ambiguous.

**Gaps.** LS06 still lacks a width or local density. At LM_G03 all 20 shards support II, but the soil mixture lacks the lake cores’ packing evidence and identifiable enclosing contacts. The other pits and empty drives in the previous review still lack a defensible transfer. CONICET and OpenAIRE queries included `cenizas Hudson Patagonia 1991`, `Hudson cenizas Santa Cruz` and `Hudson tefra Cochrane`. The [fluorine study](https://doi.org/10.1016/j.chemgeo.2019.119402) Fig. 1 identifies sampling, without a field depth. The [Kratzmann survey](https://hdl.handle.net/11336/68795) repeats earlier columns. OpenAlex rate-limited these searches. Revisit with in situ density and redistribution controls, or a depth log for LS06.


## Preceding survey

The [northeast lapilli section](fissure.md) adds a 10 cm minimum from the first fall. The [current register](fissure-provenance.json) has 142 sections including 41 partial ones. One section has no usable whole-deposit bound. The other 141 contribute 97 measurements, four intervals and 40 minima.

The [12–15 August transect](scasso.md) now extends to Estancia El Volcán, about 463 km southeast of the vent. Two new sections and a primary exposure at Perito Moreno supersede the earlier town-only interpretation. The [four section records](scasso.csv) use Phase II once at each location. The [layer readings](scasso-layers.csv) preserve local detail.

## Paired layers at Laguna sin Nombre

On 30 December 2026 UTC we recovered **six bed observations in three sections** from the [original terrestrial register](../../sources/hudson-1991/terrestrial_measurements.csv), rows 44–46 including the header. [Lawson, Cutler & Hiles (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1) report two traverses of each exposed face on 12 January 2020. Row 44 describes two sampled grey layers, the finer basal unit below coarse ash. Rows 45–46 repeat that order. The pair in the notes gives the basal widths. The two thickness columns measure the full bed. Taking the within-face differences gives the coarse widths. Each face contributes once to its section.

| Section suffix | WGS84 longitude, latitude as recorded | Full face readings, mm | Basal, mm | Coarse remainder, mm | Retained basal + upper, cm |
|---|---|---|---|---|---|
| CCL1_S01 | −71.84252, −46.52327 | 105, 97 | 45, 42 | 60, 55 | 4.4 + 5.7 = 10.1 |
| CCL1_S02 | −71.84251, −46.52314 | 35, 35 | 20, 15 | 15, 20 | 1.8 + 1.7 = 3.5 |
| CCL1_S03 | −71.84245, −46.52308 | 77, 80 | 40, 35 | 37, 45 | 3.8 + 4.1 = 7.9 |

Use the table’s whole-millimetre precision for cumulative heights above the base. Round the mean internal contact and the mean total once each, with half millimetres rounded upward, then difference the heights and divide by ten. Thus S02 has equal unrounded means of 17.5 mm. Its apparent 1 mm difference comes entirely from rounding. S03 has a mean total of 78.5 mm and a recorded 79 mm. The individual raw widths above remain the basis for finer comparisons. The GPS datum is assumed. The three site numbers and unique coordinates distinguish the exposures despite their proximity. In the same series S04–06 have only coarse ash recorded. No thin basal unit is inferred there.

[Streeter et al. (2024)](https://doi.org/10.3389/feart.2024.1433960), §§2.4, 3.2–3.3 and 4.1, pp. 6, 8–9, 13, describe coherent layers at stable vegetated shrub sites, grain-size changes within CH1991 and a lack of persistent, correlatable subunits. No intervening soil or older ash is identified on these three faces. Infer complete local sections, retaining the risk of wind removal or trapping during early redistribution. The measured means are proxies for primary fallout. The colour changes cannot be equated with Phase I and II or the [Scasso numbers](scasso.md). The [sample register](glass.csv) links IERTS000H to S01 without a phase-specific analysis. Keep **unknown** phase attribution on both components, using site-specific labels. For Phase II thickness use only the existing independent assignments elsewhere.

The [new phase register](../../inputs/hudson-1991-phases.csv) has 162 readings across 142 sections, with the same 101 complete and 41 partial sections. The 137-site reported and fitting surveys are unchanged. The [previous register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f950df79fd8d772b80d26cf62ad1f0850bf54e47/data/inputs/hudson-1991-phases.csv) gives the unsplit control. Section sums, endpoints and all identifiable regional contributions agree. The legacy survey design can no longer treat these components separately as local totals. The section model still combines them. See [source fingerprints](fissure-provenance.json).

Crossref searches for Hudson 1991 near Puerto Deseado and for marine and lacustrine sediment records near Aysén and General Carrera yielded no further station log. The search for Santa Cruz pasture ash in Spanish and the OpenAlex queries were rate-limited. DataCite returned no matches for `Hudson 1991 tephra Argentina` or `Hudson tephra Aysen`. Rechecked the 73 pit records and 40 core drives. Mixtures at LLP_G01–02 and G05 and LM_G01–03 lack a basal thickness separable from soil. The LM01a and LM02 core masses concern mixed sediment. Neither supports a calibrated retention bound. The next useful evidence would be separate analyses of the two S01 samples or contact photographs keyed to these three faces.

## Glass chemistry and the two August falls

**Earlier on 30 December 2026 UTC.** The [register before splitting the three shrub sections](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f950df79fd8d772b80d26cf62ad1f0850bf54e47/data/inputs/hudson-1991-phases.csv) retained 159 readings in 142 sections. Sixteen previously unknown assignments become ambiguous. Glass identifies a likely contributor without measuring its share of the local bed. The register now has **50 certain, 21 ambiguous and 88 unknown** rows. The [preceding register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0d4aa68f45f1823bc8c3e1e841b6d21776c15cbe/data/inputs/hudson-1991-phases.csv) had SHA-256 `ea8946b4e25822700e82e1a30b4c5ac422d334d02babb298eef0f37215f0f352`. No thickness, endpoint, position or completeness flag changed. The [137-site source survey](../../inputs/hudson-1991-fissure-reported.csv) still omits all five [interim reports](#the-northern-fall-and-the-august-chronology). Four share town proxies with later readings. In the section fit the four interim amounts supply separate minima and the early ceiling supplies no whole-eruption bound. Never add the visits together.

[Kratzmann (2009), pp. 11–12, 71, Tables 1.4 and 2.6](https://doi.org/10.23860/diss-2317) differentiates **matrix glass** at 50–54 wt% SiO₂ in Phase I from 60–65 wt% in II. The Phase II units themselves overlap. [Kratzmann et al. (2010), pp. 337–340, 347–348](https://doi.org/10.1016/j.jvolgeores.2009.11.021) and [Boletín 44, pp. 30–32](https://bibliotecadigital.ciren.cl/handle/20.500.13082/15896) support different dispersal directions. Geography alone cannot establish either assignment. For the aggregate II column use the existing sum `II-A+II-B+II-C+II-late`. The alternatives mean I alone or I plus that sum at AY20, and the sum alone or with I elsewhere. This tests the local package without claiming four visible beds, resolving the internal contacts or setting an absent phase to zero.

* **H91-AY20.** [Wils et al. (2020), Fig. 9 and §4.4, pp. 13–14](https://doi.org/10.1029/2020JB019405) report basaltic trachyandesite. The AY20 plus signs cluster with the low-silica 1991 comparison glasses in both panels, well below the Phase II field. Some points lie beyond the narrow reference range. Infer I with possible II admixture. Retain the [1.5–2.5 cm interval](AYSEN.md) at the covered marker between turbidites. Do not transfer the truncated MD07-3117 thickness.
* **H91-LJe14B-E1.** [Fagel et al. (2021), §§3.1, 4.3, 5.1, pp. 6–7, 9, Figs. 2–4](https://doi.org/10.1016/j.quascirev.2021.107134) report nine E1 glass analyses averaging 62.39 ± 1.07 wt% SiO₂ and 2.48 ± 0.10 wt% K₂O. Infer II with I unresolved. The sharp-based buried E1 lies at 4.5–5 cm, in the 1981–1996 CE radionuclide age interval, despite the regional non-deposition account in §2. The 4–5 cm analytical sample and 4.5–4.9 cm age-model removal in Table 2 serve different purposes. Use the logged **0.5 cm** once at 46°50′42″ S, 72°00′47″ W. E2 is the deeper 1971 candidate. The second coring attempt failed.
* **Six lake drives and eight pits.** [Streeter et al. (2024), §§2.7, 3.2, 3.5, 4.1, pp. 7–10, 13–14, Fig. 8](https://doi.org/10.3389/feart.2024.1433960) identify one discrete CH1991 horizon, compositionally homogeneous overall. Their 367 shards from 20 locations across all six lakes and catchments overlap Phase II, with outliers. The [sample crosswalk](glass.csv) checks all 21 IGSNs from IERTS0001 through IERTS000L against the [Lawson et al. field tables](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1). Names and both coordinates agree. Row counts include the header in the [core](../../sources/hudson-1991/lake_core_measurements.csv) or [pit](../../sources/hudson-1991/terrestrial_measurements.csv) file. The year is the SESAR assignment, not an independent date. Of 19 identifiers linked by [Streeter's glass dataset](https://doi.org/10.60520/IEDA/113146), exclude LS06 without a depth, mixed LM01a, LM02 and LM_G03, and the **1971** sample at LS_W03. This leaves suffixes **1, 3, 6–9, A, D, E, G, I–L**. Only these retained 1991 sample sites inherit the pooled evidence for II. Neither the 19 links nor the pooled plot identifies the full set of 20 stations by analysis. The workbook was unavailable for independent shard checks. This is a weaker inference than the two core-specific comparisons. Reopen if station analyses identify a different group.

Streeter et al. §2.7 selected the 63–500 μm fraction. Excluding Phase I alone at the 14 linked sites is a shared assumption about the sampled population. Test restoring all 14 to unknown together.

The [contacts](#southern-field-sheets) stand independently. For example, LS_G01 has younger coarse ash over a possible older 8–12 mm bed. CCL3_G04 retains a measured layer in a **partial** section because of possible wash. CCL1_S01 has no linked glass record. Its two textures cannot identify phases. Of 73 pits and 40 named drives, 65 and 33 remain in the survey. The other 84 retained pit and core records, SD2–4 and PC0607B lack comparable sample ties. Neither a grain-size profile nor an analysis of the neighbouring Anónima A core transfers to a B-core phase.

Crossref searches included `Hudson 1991 tephra phase fissure I II Aysen` and `Hudson 1991 erupcion espesor fase ceniza Aisen`. DataCite `Hudson 1991 tephra Streeter` recovered IEDA 113146. OpenAlex rate-limited the searches. The Scasso and Streeter papers repeat surveyed areas, with no new distal station key. [Source hashes](fissure-provenance.json) cover the papers and IEDA DataCite record. The crosswalk records the SHA-256 of each DataCite JSON and SESAR page retrieved by sample DOI. A linked sample supplies no new thickness.

### How much depends on the shared glass evidence?

[Single](../../../eruptions/hudson-1991/README.md) remains 5.455 km³ because every section total and bound is unchanged. Joint rises from 10.083 to 10.432 km³. Keeping only the two direct revisions and reverting all 14 linked assignments to unknown gives 10.323 km³. Much of the increase is in the unassigned component, which grows from 8.408 to 8.752 km³ in the full revision. No station gains a measured split.

The measured section targets and folds are unchanged. Single retains mean absolute log errors of 0.379 across blocks and 0.573 at the outer sites. Joint changes from 0.4122 to 0.4129 across 97 measurements and from 0.477 to 0.483 at 22 outer sites. The attribution change offers no clear gain in section prediction.

## Juncal Alto and Río Ibáñez

**H91-JA12, about 4 cm.** [Lachowycz (2016)](https://doi.org/10.5287/ora-jvy17qav5), Supplementary Table 4.1, p. 266, gives the base of the white medium lapilli at 6 cm in the Juncal Alto peat trench (46.2515° S, 71.9438° W). This leaves about 2 cm of cover. The team sampled each visible layer from top to bottom (p. 117, Fig. 4.2b iii). Stratigraphic order and glass composition tie JA12 to 1991. JA11 lies deeper, and the authors infer that 1971 is absent from this trench (Table 4.2, pp. 129–130). They place the mafic first fall north of both sections (pp. 123, 127). Count one complete Phase II package with no internal split. Infer complete local coverage from the buried bed and full inventory. Young roots complicate dating and wind loss before burial remains possible.

[Naranjo & Stern (1998), p. 294, Fig. 3](https://doi.org/10.1007/s004450050193) show a 1991 cap above T9 (1971) at the same bog, 94T-49/59. No independent trench position supports a second reading. Assuming WGS84, JA12 lies 88.48 km from Hudson and 4.55 km from the nearest fitted station, H91-N04. The unresolved [Puerto Ibáñez circles](localities.csv) B02 and B03 lie 2.10 and 2.23 km away.

**Río Ibáñez.** Lachowycz revisited roadcut 94T-45 (p. 117, Fig. 4.2a). Table 4.1 of the supplement, p. 265, gives 40 cm for RI4 at 46.1231° S, 72.5603° W. Its listed basal depth of 12 cm conflicts with that thickness. The roadcut is only 43 m from H91-K17 and shares the H1, H2 and 1991 sequence. Treat RI4 as a likely repeat and retain the earlier [54 cm subdivided column](#recovering-the-southeast-beds) once. The 28 Kratzmann Phase II entries add no widths. Laguna Alta groups HUD110 with stations 3 and 4 without a Phase I thickness.

**Map check.** The southeast axis persists. The 2 cm Single contour reaches
about 459 km. JA12 gives 4 cm against 5.25 cm fitted. Single changes from 5.483 to
**5.455 km³**, including 2.356 beyond the 4.76 cm anchor. Joint changes from 10.259
to **10.083 km³**. Phase II contributes 1.675 and unassigned ash 8.408. The latter
includes 7.994 km³ of extrapolation and cannot be read as a Phase I volume.

Measured whole-section block and outer log errors change from 0.378 and 0.572 to
0.379 and 0.573 for Single and from 0.423 and 0.478 to 0.412 and 0.477 for Joint.
The new sets have 97 and 22 targets. Removing JA12 recovers the previous volumes.
Marking its otherwise intact bed as partial local coverage gives 5.527 and 10.187 km³.
Replacing the entire K17 column with RI4 as 40 cm of Phase II in a partial section
gives 5.357 and 10.169 km³. These tests hold the vent and estimator fixed.

## Northern pits and lake cores · 29 December 2026

The [43 station notes](northern.csv) link **29 soil pits and 14 cores** at Laguna de los Patos (LLP), Laguna Magdalena (LM) and Laguna Serena (LS) to [Lawson, Cutler & Hiles (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1). The [phase register](../../inputs/hudson-1991-phases.csv) now reports the span of the four observations at each station along with its preservation evidence. These spans describe unevenness within a pit or tube. The survey uses one estimate per station. It retains the published millimetre rounding and the previous LM04 correction. This review changes no endpoints, phase assignments or section flags.

* **[Land, rows 2–37](../../sources/hudson-1991/terrestrial_measurements.csv).** A continuous layer below cover supplies a plausible local total under the excavation protocol in [Streeter et al. (2024), §2.4 and Fig. 4](https://doi.org/10.3389/feart.2024.1433960). The sharper bases of LLP_G04 and LLP_G06 support this inference independently. Both contacts at LM_W04 are sharp despite possible overland flow at the hollow. LM_W03 has four measurable faces (95–110 mm) but a roughly 40° slope. Its measured bed stays complete within a partial section. Keep the six uncertain or mixed LLP and LM pits (G01, G02 and G05 at LLP, G01–03 at LM) and reworked LS_G04 outside the fit.
* **Older ash.** At LLP_W02 the 40–65 mm span includes roots in the pit and an explicit 10 mm basal contribution on two faces. Removing that contribution from the sum of 204 mm before dividing by four gives 46 mm. Keeping it gives 51 mm. Only this evidence supports the 4.6–5.1 cm interval. The other descriptions of basal ash, including the 1971 lenses at LS_G02 and patches at LS_W03, do not say the older bed entered the 1991 measurement. See the [sample checks](SEARCH.md) and [earlier arithmetic](#southern-field-sheets).
* **[Cores, rows 2–23](../../sources/hudson-1991/lake_core_measurements.csv).** Four readings support recovery where the observer gives no contact description. LM05 has sharp margins. LM06a preserves a more diffuse layer below organic cover on a separate drive from LM06. Neither an empty drive nor a missing water depth supplies an ash bound. LM04 has 172, 164, 170 and 170 mm (169 mm on average). At LLP04 the 42 mm reading differs sharply from 180, 144 and 143 mm. The mean is 127.25 mm and the ledger gives 127 mm. The authors identify no failed side. Retain the four together and check omission of that core. The [LS01 calculation](SEARCH.md) uses separate evidence, since the field sheet has no thickness.

The whole-section and joint fits reproduce 3.2794 and 7.6323 km³ with identical holdout errors. Omitting LLP04 yields 3.2779 and 7.6876 km³. Omitting LM_W03 instead gives 3.2804 and 7.6332 km³. Both remain informative locally. The whole-section model predicts only 7.10 cm at LLP04 against 12.7 cm and 7.09 cm at LM_W03 against a 10.4 cm minimum.

## Southern field sheets

On 29 December 2026 UTC we checked 54 retained sections against [Lawson, Cutler & Hiles (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1). The register now gives the number and span of readings at each site with local qualifications. Readings across one pit or drive describe variation across the bed and enter the mean once. No site or measured thickness changed. Four CCL3 meadow beds change from partial to inferred complete. All four remain undifferentiated.

[Streeter et al. (2024), p. 6 §2.4, §§3.2–3.3 and Fig. 5B](https://doi.org/10.3389/feart.2024.1433960) describe selecting locally flat, stable sites with mature vegetation and exposing the substrate. Their southern grass sample is 83 ± 35 mm across 18 pits. From the four faces of each retained grass pit in the [land register](../../sources/hudson-1991/terrestrial_measurements.csv), rows 38–43, 50–55 and 62–68 excluding row 63, the site means give 83.33 mm and sample SD 35.03 mm. This links the measured population to the field protocol. It cannot establish perfect retention at individual pits. At CCL2_G01 the four readings 105, 105, 105 and 110 average 106.25 mm. The survey already uses 10.6 cm despite 114 mm in the mean column.

| CCL3 grass pit | Four faces in mm | Evidence for local coverage |
|---|---|---|
| G01 | 23, 30, 25, 30 | Both contacts visible though diffuse. Include the thin bed in full. |
| G02 | 115, 95, 85, 87 | The crew rejected this disturbed pit. Continue to exclude it. |
| G03 | 48, 35, 30, 32 | Possible periodic flooding. Keep partial. |
| G04 | 30, 32, 20, 25 | Possible surface wash at the meadow margin. Keep partial. |
| G05 | 138, 141, 105, 115 | Cover like G01. Infer whole local bed from the excavation protocol. |
| G06 | 97, 87, 112, 100 | Same cover evidence as G05. Infer whole local bed. |
| G07 | 30, 35, 25, 50 | Four measured faces but no individual contact description. Whole local bed by protocol alone, the weakest inference. |

The other 18 land sites have two readings each beneath shrub cover. Keep the steep CCL2_S06 face partial. The [18 lake drives](../../sources/hudson-1991/lake_core_measurements.csv) have four readings each except CCL1_01 with a single 70 mm extrusion measurement. Water depths give context for retention. They supply no ash thickness. At CCL1_S01–03 the lower sublayer widths and the paired totals permit coarse remainders (rows 44–46 below). The protocol does not distinguish pulses I and II at these sites.

**Sensitivity in km³.** The whole-section and joint fits move from 3.331 and 7.582 to 3.279 and 7.632. Counting only G01 of the four as complete gives 3.313 and 7.860. Omitting the four gives 3.352 and 7.542. Removing all six retained meadow pits together gives 3.411 and 7.603. Their proximity limits their independence. Seek contact notes for G05–07. Searches for Scasso, Hudson and Serret found no additional original station table. The 25 and 35 cm wind scenarios are hypothetical. Chile Chico is already represented in the [regional search](SEARCH.md).

Streeter PDF SHA-256 `bc8d6103a3d1a9c1456d01fc46e0439741fdec5e07225adc0adc183964bf9fc5`.

[Earlier sections](https://github.com/siyulai21/tephra-fallout-isopachs/blob/85db8d620349241472f733a4d072d799d6ceea80/data/inputs/hudson-1991-phases.csv) · [Reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/85db8d620349241472f733a4d072d799d6ceea80/data/inputs/hudson-1991-fissure-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/85db8d620349241472f733a4d072d799d6ceea80/data/inputs/hudson-1991-fissure-fitting.csv)

## Previous additions

The [Río Ibáñez section](IBANEZ.md) added a 110 cm minimum to the earlier survey. The [Ibáñez register](ibanez-provenance.json) had 138 sections including 41 partial ones.

The [Laguna Magdalena review](#laguna-magdalena-grass-and-shrub-pits) restored two separate coarse ash beds. Those 132 survey sites comprised **100 measurements, five intervals and 27 minima**. Of 137 sections in that edition, 97 were complete and 40 partial. Five of the partial sections are interim reports and stay outside the fit. [Source hashes](magdalena-provenance.json) · [Unfitted sites](archive-magdalena.json) · [Independent searches](SEARCH.md#magdalena-and-santa-cruz)

The [Aysén Fjord core audit](AYSEN.md) added one 1.5–2.5 cm interval for the 1991 marker in AY20. MD07-3117 corroborates the correlation. That edition comprised 130 mapped sites and 152 readings across 135 sections.

The [Anónima bog and lake audit](COCHRANE.md) adds one 1 cm H3 bed in core PC0607B. That 129-site edition counted the corroborating A core and B core only once. The two further lake records remain outside the fit. Earlier comparisons below retain their original targets and methods.

[Phase readings](../../inputs/hudson-1991-phases.csv) · [Reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/data/inputs/hudson-1991-ibanez-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/data/inputs/hudson-1991-ibanez-fitting.csv) · [Three-scale map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/40203191a713f92ce585822ab29791720e17dcb7/eruptions/hudson-1991/results/expanded-transport-trend.png) · [Signed Phase II audit](README.md)

## What the new survey measures

The first fall went north-northeast. The much larger second fall went southeast. **Two ports are the only numerical constraints here on the first fall.** The 132-position map fits one thickness field across both falls. It cannot separate their volumes. Treat it as a sensitivity study, especially east of Perito Moreno, where vegetation and wind may have strongly modified the observed ash.

Starting from the [123 Phase II observations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/hudson-1991-phase-ii-reported.csv) at `79ec438b3c7162bbfc79413dcffeb2680d381b04`, add the two ports and three Argentine field areas plus the [LS01 lake estimate](#laguna-serena-ls01-hudson), the [Anónima bog](COCHRANE.md), [AY20](AYSEN.md) and the two [Magdalena pits](#laguna-magdalena-grass-and-shrub-pits), replace one Chilean mean with a range and omit one reworked deposit. The 123-site and 127-site editions remain available for replay.

* The 154 readings have 137 section IDs at 133 positions. Splitting seven columns adds 17 rows. Five interim reports have distinct IDs, four at positions also used by the final reports. The other is a Chile Chico town proxy. The register preserves 147 measurements, six ranges and one ceiling. Whole local beds can have unresolved contributions from the two falls.
* For joint work use `I`, `II-A`, `II-B`, `II-C`, `II-late` in order. Direct counts are 2, 7, 6, 4 and 4. Three additional readings span subsets of II and 18 span all of II. The five `II-in-progress` reports have ambiguous early contributions. Keep them outside the resolved phase design. The strict design also sets aside 105 `undifferentiated_distal` beds. Treating these as totals is an assumption in the [joint fit](../../../docs/methods/joint-phases.md). “Complete” describes the local reading within its stated scope.
* For the expanded map, sum disjoint packages only in the same logged column. A known single fall supplies a minimum on the two-fall target. Even a maximum of 7 mm for I cannot cap I plus II. The [fitting convention](../../../docs/methods/reported-minimum-fitting.md) fits all 27 minima at the reported floor and scores them separately as exceedances. The 105 unresolved deposits enter as 100 measured beds and five ranges with both endpoints. There are no overlapping interim reports or cross-site sums.

## The northern fall and the August chronology

[Naranjo, Moreno & Banks (1993), Boletín 44](https://bibliotecadigital.ciren.cl/handle/20.500.13082/15896), printed pp. 11 and 30 ([scan](https://bibliotecadigital.ciren.cl/server/api/core/bitstreams/19af41bd-5eca-4722-9635-959f6b53d06e/content#page=12), PDF pp. 12 and 31), give 5–7 mm at Puerto Chacabuco (PC) and 5 mm at Puerto Aisén or Aysén (PA) during the 16-hour fall of 8–9 August. Preserve 0.5–0.7 and 0.5 cm. The 7 mm account on p. 30 and [Naranjo (1991), first page](https://www.andeangeology.cl/index.php/revista1/article/download/V18n2-a09/2699) describe Chacabuco again. [BGVN 16(7)](https://doi.org/10.5479/si.GVP.BGVN199107-358057) also gives the range.

Named localities use [GeoNames CL and AR](https://download.geonames.org/export/dump/) (CC BY 4.0, checked 23 December 2026). WGS84 offsets from 72.97° W, 45.90° S put populated places 3950166 and 3874997 at 49.6 and 59.3 km, bearings 14° and 21.5°. Their 12.1 km separation agrees approximately with 13 km in the text. The location test substitutes harbour feature 11525670 at 72.83333° W for the settlement.

The [northeast review](fissure.md) now retains the 10 cm layer just beyond 10 km NE at a sector proxy. The photo about 10 km north in Fig. 23 has no thickness of its own. Fig. 24 is contoured. The 25 and 35 cm scenarios depend on different winds. Light fall at Coihaique on 10 August lacks a thickness. [Kratzmann et al. (2010), p. 347](https://doi.org/10.1016/j.jvolgeores.2009.11.021) could no longer examine in situ phase I fallout. The [thesis](https://doi.org/10.23860/diss-2317), ch. 2, describes wind fractionation of the analysed basaltic sample. None supplies another station. Later episodes including fine ash at Bahía Murta on 11 October lack a separable August thickness. Exclude lava, bombs, currents and lahars.

**Time of the interim readings.** Boletín 44, pp. 19–20, gives 3, 2, 2, 1.5 and <1 cm at Villa Cerro Castillo, Puerto Sánchez, Chile Chico, Río Tranquilo and Puerto Guadal. At 10:30 Chilean time on 13 August 1991 (14:30 UTC), event 2 was still in progress. [Kratzmann et al. (2010)](https://doi.org/10.1016/j.jvolgeores.2009.11.021), pp. 339–340, 349, 351 and Fig. 2, associate II-A with event 2. Satellite observations show plume detachment at 15:30 UTC and the event 3 restart at 20:00 UTC. An early II-A contribution is plausible. Event 1 may have contributed and the share of II-A already deposited is uncertain. None measures the final thickness of II-A. Preserve all five partial readings as ambiguous and keep the later station readings in the principal survey.

**Northern leads.** Boletín 44, pp. 12 and 15, describes more than 5 m of dark tephra above ice exposed in crevasses near the head of ventisquero Huemules and east of the fissure. Seek the exact sections and a separation of airborne material from the near-vent deposits. The >2.5 m account at 10 km (pp. 20, 32) also mentions ballistic blocks. Neither supplies a located primary thickness.

For 12–15 August, the five 13 August reports as of 10:30 local time (Boletín 44, pp. 19–20) precede the [Table 2 totals](../../sources/hudson-1991/Naranjo-T2.csv), p. 22. The [crosswalk](../../sources/hudson-1991/related-reports.csv) links each to the selected later observation. Preserve the Puerto Guadal ceiling of 1 cm only at that time. Puerto Sánchez has 2 cm early and 1 cm later, consistent with different positions or loss. Nine of ten Table 2 localities supply mapped readings. Use the field point B06 at 9 cm east of Chile Chico once, testing the town account of 12 cm separately. Keep both Puerto Ibáñez circles with one shared 1.5 cm label unresolved. Seven other [Banks and Iven circles](figures/README.md) have unique labels.

## Recovering the southeast beds

[Kratzmann et al. §4 and Fig. 10](https://doi.org/10.1016/j.jvolgeores.2009.11.021), pp. 347–348, and the [2009 thesis](https://doi.org/10.23860/diss-2317), pp. 141–143 and Fig. 3.10 on p. 169, describe interbedded fine ash and lapilli. Appendix A and Table 1.S1 resolve field identities but supply no internal contact heights. See the [71-location review](localities.csv), [numbered diagrams, keys and eight close-ups](figures/README.md#kratzmann-sections), [column coordinates](../../sources/hudson-1991/Kratzmann-F10.csv) and [total checks](log-check.csv). No isopach was sampled.

Read solid correlated contacts in order A/B, B/C, C/late. The table gives native pixel y downward. A dash keeps that boundary unresolved. L27 remains one package. On L28 and L29 preserve C with later beds, on L33 preserve B through late. The authors locate the C maximum at L29, where the C/D tie is dashed. Keep D with overlying material everywhere because the upper correlation is uncertain and erosion possible. Stars are clast measurements. The packages need not each represent one plume.

| Log | Fig. 10 y | Fig. 3.10 y | Disjoint packages from base, cm |
|---|---|---|---|
| L27 | – / – / – | – / – / – | 22.5 |
| L28 | 956.5 / 887.5 / – | 1685 / 1602.5 / – | 20 + 5 + 22.5 |
| L29 | 942.5 / 882.5 / – | 1669 / 1598 / – | 21 + 4.5 + 28.5 |
| L30 | 1037.5 / 819 / 623.5 | 1781.5 / 1522.5 / 1293 | 14 + 16 + 15 + 26 |
| L31 | 932.5 / 643.5 / 542.5 | 1659.5 / 1319 / 1199 | 22 + 21.5 + 7.5 + 33 |
| L17 | 1108.5 / 863.5 / 768.5 | 1868.5 / 1578 / 1467 | 8.5 + 18.5 + 7 + 20 |
| L32 | 1095.5 / 925.5 / 873.5 | 1855 / 1653 / 1591.5 | 9.5 + 13 + 3.5 + 14 |
| L33 | 1105.5 / – / – | 1867 / – / – | 9 + 24.5 |

In Fig. 10 the scale runs from y 1226 to 149 over 80 cm. Round each cumulative height to the nearest 0.5 cm before differencing. A two-pixel pick shift is 0.15 cm per edge. The clockwise-oriented thesis figure has 80 cm over 1273 pixels and its own base for each log. The largest difference in unrounded contact height is 0.14 cm. This is one reader checking two printings of the same diagram. All eight totals survive exactly.

## Chilean field corrections and cores

Revisited the 73 pits and 40 lake drives in [Lawson, Cutler & Hiles (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1), including the [original notes and GPS fixes](../../sources/hudson-1991/terrestrial_measurements.csv), with [Streeter et al. (2024), §§2–4](https://doi.org/10.3389/feart.2024.1433960). Count the header as row 1.

* **LLP_W02, row 9.** Sides 1 and 4 explicitly include 10 mm of fine grey basal ash each. The four sides (65, 44, 55, 40 mm) average 51 mm including that ash and 46 mm without it. Use 4.6–5.1 cm. The association with CH1971 at W01, W04 and W05 makes the older age plausible but leaves the W02 contact undated. Presence of a basal layer alone, as at LM_G04, cannot establish that it was included in a reported thickness.
* **LS_G04, row 29.** The observer identified reworking in a hollow between outcrops. Drop the 5.1 cm mean. There is no separable primary thickness or reliable direction of bias.
* **CCL1_S01–03, rows 44–46.** Paired faces give 45/42, 20/15 and 40/35 mm of fine basal material within 105/97, 35/35 and 77/80 mm. The coarse remainders are 60/55, 15/20 and 37/45 mm. Retain each package once. These textures alone cannot identify I or particular II units. Keep the [earlier arithmetic corrections](README.md) at CCL2_G01 and LM04 (10.6 and 16.9 cm).

Before the [Magdalena review](#laguna-magdalena-grass-and-shrub-pits), this left 63 land positions and 33 [drives](../../sources/hudson-1991/lake_core_measurements.csv) from January 2020. Preservation, focusing and organic inclusions vary. Retain the prior exclusions of four drives without a bed, two mixed and one still lacking a thickness constraint. LS06 mass alone lacks the density needed here. [Fagel et al. (2021), §3.1 and Figs. 2–4](https://doi.org/10.1016/j.quascirev.2021.107134) place [Jeinimeni E1](../../sources/hudson-1991/Fagel-E1.csv) at 4.5–5.0 cm down LJe14B, a 0.5 cm bed. E2 belongs to 1971. Keep the eruption-level assignments unresolved even where II is the likely dominant source.

### Whole local beds checked on 24 December 2026

**59 former unknowns now have whole-section evidence.** At that review, 100 undifferentiated records still lack a pulse assignment. Contact evidence answers a different question from identifying the contributors to a bed.

* **31 lake columns.** [Streeter et al., §§2.3–2.4 and 3.2, Figs. 4C and 4H](https://doi.org/10.3389/feart.2024.1433960) describe recoring where the underlying contact was invisible, typically recovering 5–15 cm of substrate. The coherent bed lies 0.5–2 cm beneath the sediment surface. Four radial readings measure one layer. The [drive log](../../sources/hudson-1991/lake_core_measurements.csv) supports this interpretation at LS02–04, LS05a, LLP01–02, LLP03a, LLP04–06, LM03–05 and six each at CCL1, CCL2 and CCL3. For blank notes the inference rests on the published recovery protocol and recorded readings. CCL1_01 has a single extruded measurement between dense clay and organic cover. LM06a was initially judged partial because of diffuse contacts. The repeat-core review below supersedes that decision. Keep mixed LM01a and LM02 excluded.
* **Seven land sections.** In the [pit notes](../../sources/hudson-1991/terrestrial_measurements.csv), LLP_G04 and LLP_G06 have distinct beds under vegetation with sharp bases. At LLP_W01 organic material covers the ash and soil separates it from older tephra. LM_W04 has sharp upper and lower contacts, although overland transport remains a concern. LS_G01–03 have a distinct layer in grass and moss above a separate fine layer, lenses or flecks attributed tentatively to 1971. These readings refer to the local layer. The contact assessment cannot rule out focusing or secondary contributions.
* **One Jeinimeni core.** The [E1 interval](../../sources/hudson-1991/Fagel-E1.csv) is bounded in the LJe14B log. Use its 4.5–5.0 cm contacts once. The 7.4–7.9 cm E2 bed is older. The [Spanish account of H2](https://revista.geologica.org.ar/raga/article/download/1809/1789) also concerns a different eruption.

* **Twelve pasture pits.** The [original field notes](../../sources/hudson-1991/terrestrial_measurements.csv) at CCL1_G01 and CCL2_G01 extend explicitly to G01–G06 in their respective blocks. In both pastures the 1991 bed is even under a dense grass root mat, with a diffuse top. The sharp bases are on brown fibres (CCL1) and grey clay (CCL2). A diffuse upper contact adds uncertainty without demonstrating truncation. Keep the earlier arithmetic correction at CCL2_G01.
* **Eight more Laguna Serena pits.** [Streeter et al. §2.4 and Fig. 4E](https://doi.org/10.3389/feart.2024.1433960) describe selection of stable surfaces and excavation through the bed into substrate. LS_W01–06 each have four face readings, cover by litter, grasses or forbs, and a separate observation on deeper 1971 ash. W01, W02 and W04 lack that older bed. It occurs in patches at W03 and W05 (5–15 and 5–10 mm) and continuously at W06 (7–10 mm). W03's fine basal sample concerns material taken for analysis. W02 and the similar W04 have a slope caveat. At grassy LS_G05 and LS_G06 an almost continuous older layer (8–10 and 8–18 mm) lies below. Exclude the older ash throughout. Keep the reworked LS_G04 out. These decisions describe the surviving full local bed and do not establish which pulses supplied it.

The 41 further [coverage judgments](README.md#local-section-coverage) comprise 36 land logs, LM06a, SD2–4 and PM. Recheck substrate and cover before further assignments. `python -m benchmarks.phase_sources --verify-companions` replays the changes. No phases, positions, endpoints or survey measurements changed.

### Southern shrub sections and the Magdalena repeat core

The 26 December 2026 review changes **18 section flags** from partial to complete. These are inferences about the local bed. No new pulse assignments, sites or thickness changes follow.

[Streeter et al. (2024), §§2.4, 3.2–3.3 and Figs. 4I–J, 5B](https://doi.org/10.3389/feart.2024.1433960) distinguish exposed ash **between** shrubs from the stable sites the crew measured. They avoided the exposed patches, selected surfaces with signs of stability and excavated through the bed to the substrate. Dry sediment often prevented cutting a turf block. The two readings on the exposed face measure the layer at two points. They do not represent separate pulses. The 18 site means in [Lawson et al., terrestrial register](../../sources/hudson-1991/terrestrial_measurements.csv) reproduce the published southern shrub sample (88.44 mm, sample SD 26.80 mm, reported as 88 ± 27 mm). This checks the population to which that protocol applies.

| Register rows and sites | Local evidence and decision |
|---|---|
| 44–49, CCL1_S01–06, 12 January 2020 | Grass, moss and stabilising crust amid exposed patches. S01–03 include both fine basal and coarse upper layers in the two face readings. S04 records a single coarse bed and S05–06 explicitly match it. Retain all six as whole local beds. |
| 56–61, CCL2_S01–06, 13 January | The group note extends the shrub, grass and moss setting and face protocol to all six sites. S01 lies beneath a shrub on a gentle slope, S02–03 refer to the same conditions, S04 lies under a taller shrub and S05 beside shorter ones. Infer complete at S01–05. Keep S06 partial. Its 40° slope departs from the selection protocol and its 130 and 95 mm readings give the largest face difference in the group. Loss or trapping on that slope is unresolved. |
| 69–74, CCL3_S01–06, 14 January | The note explicitly covers all six faces, generally in moss. S01 records soil, litter and grass at the surface at the base of a shrub. There is no report of an exposed ash surface at that face. Infer whole local beds under the group protocol. Keep the meadow separate. The diffuse G01, disturbance at G02 and possible flooding or wash at G03–04 preclude transferring the shrub decision. |

At [Laguna Magdalena, rows 22–23](../../sources/hudson-1991/lake_core_measurements.csv), LM06 yielded no layer. In the adjacent LM06a drive, the crew saw a layer beneath thick reddish organic cover and described its contacts as diffuse. [Sections 2.3 and 3.2](https://doi.org/10.3389/feart.2024.1433960) specify repeat coring when the basal contact was invisible and four readings around the tube. The 98, 85, 75 and 104 mm readings average 90.5 mm, rounded to 91 mm in the log. Both boundaries were discernible even though their exact placement was uncertain. Retain one complete local bed at LM06a alone.

These decisions leave room for transport, compaction and some post-depositional loss. The field team could not consistently correlate the internal texture changes across sites. No bed is split or assigned to a specific August fall.

The [Boletín 44 scan](https://bibliotecadigital.ciren.cl/server/api/core/bitstreams/19af41bd-5eca-4722-9635-959f6b53d06e/content) and the earlier northern and southern ledgers remain the basis for the August chronology. Searches for Hudson 1991, Santa Cruz, espesor de cenizas, Scasso, distal fallout and Patagonian lake cores recovered the [St Andrews measurements](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1) used here. Publisher and repository checks did not recover the missing [Scasso et al. station key](https://doi.org/10.1007/BF00304107) or a new station-specific marine thickness.

## Three Argentine field areas

[Saba & de Lamo (1994), Mastozoología Neotropical 1, 113–122](https://mn.sarem.org.ar/article/dynamic-responses-of-mammals-to-the-eruption-of-volcan-hudson/), [pp. 114–116 and Fig. 1](https://mn.sarem.org.ar/wp-content/uploads/SAREM-SBMz_MastNeotrop_1-2_03_Saba.pdf#page=3), describe four 50 × 2 m wildlife strips per area. The authors report local ash deposition and a distinct intermound layer. Use one preserved reading per area. They visited on 10–13 December 1991, 25–28 February 1993 and 29 November–3 December 1993. The text gives no specific date for each depth. Mound trapping, deflation or later infill could bias either endpoint relative to fresh fall. The ranges describe local variation, with no guarantee that initial thickness lies inside them. Test omission below.

| Site | Field constraint | Position and alternatives |
|---|---|---|
| SD2 | Jeinimeni alluvial plain, 19 cm on mounds and 27 cm between them. This is much thicker than the nearby 8–9 cm reports. | Use the crossing between Chile Chico and Los Antiguos, Paso Río Jeinemeini, 46°33′ S 71°40′ W in the [8 August 1997 bilateral register, PDF p. 5](https://www.pasosfronterizos.gov.cl/media/2018/04/acuerdo-complementarioentre-el-gobierno-de-arg-coordinaci%C3%B3n-de-cierre-y-apertura-d-epasos-fronterizos.pdf#page=5). Compare river mouth 3853518. |
| SD3 | East-facing slope in a glacial valley. The layer between mounds is 3 cm. The 8 cm describes mound height. | Follow the stated 54 km south from Perito Moreno (3841475) toward Estancia La Vizcaína (3847162, 59.4 km away at 181.2°). This places the site north of the ranch at 47.076143° S, 70.940815° W. Reject the eastern namesake 3847163. Test the ranch and a road approach. |
| SD4 | Estancia La Frisia, 4 cm between mounds and 11 cm on them. The contrast reverses relative to SD2. | Ranch 3851171 is about 72 km straight from Bajo Caracoles (3865028), compared with 80 km in the text. Test 80 km at 69.39° from town. The ranch extends support to 268 km from Hudson. |

Fig. 1 checks relative locations. All three coordinates approximate field areas. For the SD3 road alternative use the RN40 locality 44.4 km south of town at 46.91256° S, 70.72208° W in [Breitman et al. (2014), appendix](https://sedici.unlp.edu.ar/bitstream/handle/10915/57408/Documento_completo__.pdf?sequence=1#page=27), then 9.6 km toward the ranch (46.982991° S, 70.795043° W). The Saba PDF SHA-256 is `3f73314e57ec70a26173c179710641d4ae7f370eb73bde958cf6fea04c43e75a`. Only observations and citations are reproduced.

Control site 1 on a plateau 20 km from Río Mayo had no evidence of ash and no detection threshold. Trap areas A and B near Los Antiguos lack individual thicknesses. [Pearson (1994), pp. 104–105](https://mn.sarem.org.ar/wp-content/uploads/SAREM-SBMz_MastNeotrop_1-2_02_Pearson.pdf#page=2) describes redistribution. The regional 5–15 cm cannot be assigned separately to the stations west of Perito Moreno or at La Aurora.

## Search limits on 23 December 2026

Reopened the [299-record ledger](localities.csv), [prior searches](SEARCH.md), [source inventory](../../sources/hudson-1991/README.md) and [Argentine decisions](argentina/README.md). Followed Hudson, Cerro Hudson, CH1991, Aisén/Aysén, Chile Chico, Los Antiguos, Jeinimeni, Tres Cerros and Santa Cruz with *espesor de cenizas*, *caída*, *agosto 1991*, *estancias*, field sections, mammals, plume, lake cores, marine sediments and boreholes. The first-fall evidence comes from Spanish-language reports. The additional southeast readings come from field ecology.

The [original Scasso paper](scasso.md) became available after this earlier search. Publisher and repository previews and the paper collection did not yield a full readable station key. [Scasso & Carey (2005), p. 6](https://lajsba.sedimentologia.org.ar/lajsba/article/download/73/12-1) support nine layers totalling 8 cm at Los Antiguos. Follow-up leads through Arias, Bitschene & Mendía, Oliva & Clifton (1993) and Serret (1992) yielded no further recoverable station-depth pairs. Regional maxima, Craig B.2 farm estimates without unique coordinates, roof loads, shelters and drifts cannot substitute for open-field thicknesses. The [2020 transect, p. 12](https://presentations.copernicus.org/EGU21/EGU21-209_presentation.pdf#page=12) gives one shared 22–60 mm span for S01, S07 and S11. Test that envelope only as a sensitivity. Keep the 3–4 cm Perito Moreno town range undivided.

The Atlantic coastal endpoints still lack site-specific depths. Searches for the Falklands, offshore Atlantic, ODP/IODP and Antarctic records yielded no securely correlated August 1991 bed with a local thickness. Older Hudson markers, atmospheric detections and chemistry alone cannot supply one. No marine hole or drill position entered this edition.

## Map and prediction checks for the earlier 127-site edition

[Rebuild the expanded field](../../README.md) and replay `python -m benchmarks.phase_sources --verify-companions`. The [registry](../../datasets.json) records the expanded input and map digests. Use the registered slug to reproduce the signed field. Both Angular Reach models were rerun with accelerated numerics, standard splits and no parameter tuning. All five signed gap-thinning holdout rows reproduced. The 123-entry signed site index also reproduced exactly. Review covered the overview, near-vent sheet, two catchments, 17 detail sheets and both model maps at all three scales.

Whole-Earth integrals in km³ of bulk ash follow. Q25 and Q75 integrate pointwise surfaces. Neither method supplies a joint volume interval. The last three columns compare the preferred thickness–area extrapolations for each survey.

| Survey and model | Q25 | Median | Q75 | Exponential | Power | Weibull |
|---|---:|---:|---:|---:|---:|---:|
| Signed II, gap thinning | 1.832 | 3.758 | 9.151 | 3.174 | 4.498 | 4.498 |
| Signed II, transport trend | 1.972 | 4.129 | 10.25 | 3.548 | 4.928 | 4.928 |
| Both falls, gap thinning | 3.006 | 5.456 | 12.48 | 3.581 | 6.383 | 6.383 |
| Both falls, transport trend | 3.052 | 5.553 | 12.69 | 3.670 | 6.644 | 6.644 |

Transport trend uses the site-bracket screen for II and the survey-majority screen for both falls. Applying only the site brackets to both falls gives 4.753, 14.231 and 14.231 km³. The latter two extrapolations diverge on the infinite plane and the Weibull scale is unidentified. Equal values do not establish independent agreement.

For transport trend the area above 1 cm increases from about 32,720 to 68,401 km². In the expanded map 73.5% of the integral falls outside the station convex hull, 37.6% inside 35.8 km and 32.6% beyond 268 km. These overlap. The signed equivalents are 87.8%, 56.6% and 18.4%, with an outer limit of 175.3 km. Adding the two northern points narrows the largest angular gap from 302.1° to 204.9° clockwise from 169.1°. Its share declines from 46.4% to 12.6% for transport trend and from 44.5% to 11.6% for gap thinning. About 1.49 km³ of the expanded transport field is below 1 cm beyond the survey. The change in volume cannot be assigned to Phase I.

| Transport trend holdout | Measured beds | Log loss | 95% coverage | Minimum exceedance loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Signed geographic | 122 | 0.842 | 91.9% | — | 3.184 (1) |
| Expanded geographic | 96 | 0.697 | 94.9% | 1.753 (27) | 3.527 (4) |
| Signed outer | 30 | 0.721 | 90.0% | — | 2.783 (1) |
| Expanded outer | 24 | 0.809 | 95.8% | 1.482 (5) | 3.963 (3) |
| Expanded quadrants | 96 | 3.295 | 100% | 1.785 (27) | 4.862 (4) |

Each populated fold has equal weight. Lower loss is better. Measured log thickness, minimum exceedance and interval probability are separate outcomes. Geographic loss falls while outer loss rises, with different cases, targets and splits. Geographic fold 1 covers only 16 of 19 measurements. Signed II has no eligible quadrant split. In the expanded quadrant test the southeast predictions train on just two northern minima. Their broad intervals cover all 96 measurements at 95% and none at 50%. Gap thinning gives geographic loss 0.858 → 0.722 and outer loss 0.725 → 0.808 on the same respective editions. Expanded geographic minimum and interval losses are 1.770 and 3.495.

### Geological limits of the transport map

Both expanded maps resolve five nested displayed loops with no inward turns of 20° or outward turns of 90° at the 2% chord scale. The northern sites lie beyond the 2 cm line. Median values of 0.67 and 0.42 cm at PC and PA miss the latter minimum. Neither map resolves a distinct northern lobe. The 2 cm line encloses 122 of 127 positions and reaches 295 km at 123°. The 4 cm line reaches 164 km, short of La Frisia (2.38 cm modelled against 4–11 cm). SD3 agrees at 3.06 cm and Perito Moreno at 3.62 cm falls inside its interval.

The 8 cm loop reaches 85.5 km and misses 28 of 41 thicker measured beds and three of 12 minima. It includes 27 thinner measurements. Predictions of 9.16 cm at LLP_W02 and 4.93 cm on the Jeinimeni plain miss the ranges in opposite directions. Lake Jeinimeni E1 gives just 0.5 cm against 2.53 cm modelled. The 16 and 32 cm loops extend 59 and 43 km along the southeast axis. The model smooths the proximal maximum to 38 cm at L31 against 84 cm recorded. No station fixes the peak under the caldera ice or a possible secondary maximum near 500 km.

### Which observations control the result?

The following local diagnostics refit transport trend without changing the published choices or tuning to withheld data. For each alternative integrate the median with two scrambled Sobol sets of 2,048 points (seeds 81173 and 31991), uniform azimuth and uniform log(1 + radius / 50 km) over the same equal-area Earth domain with the radial Jacobian. This quick screen gives 5.55 km³ on the retained survey. Use the full integrals above for the reported maps. Reach is the last sampled kilometre at or above 1 cm on a fixed ray to 700 km.

| Evidence varied | Approximate median integrals, km³, in stated order |
|---|---|
| Omit PC, PA or both | 14.96, 8.53, 7.08 |
| PC at 7 mm or at the harbour | 5.76, 5.56 |
| Omit SD2, SD3 or SD4 | 5.55, 5.63, 4.33 |
| Omit SD3 and SD4 or all three areas | 4.19, 4.15 |
| Intermounds only at SD2 and SD4, or 4 cm minimum at SD4 alone | 5.13, 5.11 |
| SD2 river mouth, SD3 road, SD3 ranch, SD4 at 80 km | 5.55, 5.41, 5.62, 5.65 |
| Omit the 2020 Chilean campaign, omit just its cores or treat all 95 readings as minima | 4.49, 5.46, 5.53 |
| Omit LLP_W02, restore its 5.1 cm mean or restore both historical pit readings | 5.55, 5.54, 5.56 |
| Omit L31, Jeinimeni E1, Los Antiguos or Perito Moreno | 5.49, 5.31, 5.57, 5.61 |
| Puerto Sánchez at 2 cm, Chile Chico at 12 cm or shared Argentine span at all three stops | 5.54, 5.50, 5.64 |

With all retained sites, reach toward PC (14°), Perito Moreno (116.69°), La Frisia (124°) and the valley (131°) is 44, 379, 394 and 385 km. Without SD4 it falls to 42, 279, 288 and 280 km. Without PC the 116.69° and 124° rays reach the search limit. The strong cross-directional response to losing one port cautions against assigning the long southeast tail to either fall. The most useful additional evidence would be more measured northern sites, the strip coordinates and the original Scasso distal station logs.

## Laguna Serena LS01, Hudson

The [Lawson et al. field register](https://research-portal.st-andrews.ac.uk/p/file/document/300147972/lake_core_measurements.csv) ([dataset](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1), row 2) reports no field thickness for LS01 on 7 January 2020. A sample was taken and the observer mentions possible recovery from a photograph. [Streeter's 2023 LS01 registration](https://doi.org/10.58052/IERTS0001) has the identical name, date and GPS fix (46.24360° S, 72.092686° W). The listed 55 mm maximum sample depth supports an **inferred 5.5 cm** ash thickness when checked against [Streeter et al. (2024), §§2.3, 3.3, Table 2 and Fig. 5A](https://doi.org/10.3389/feart.2024.1433960).

* The registry describes a 30 cm Universal Corer. At all seven controls with a numerical thickness in Table 2, the registered sample span matches the ash bed in mm. In order, IGSNs [IERTS0003](https://doi.org/10.58052/IERTS0003) through [IERTS0009](https://doi.org/10.58052/IERTS0009) are LLP06 74, LM01a 96, LM02 85, LM03 121, CCL1_01 80 − 10 = 70, CCL2_03 141 and CCL3_06 74. The field notes at CCL1_01 describe ~1 cm cover. Only that control has an explicit upper depth. The others report the bed thickness in the maximum-depth field. LM01a and LM02 remain excluded for mixing.
* In the [published plot](https://www.frontiersin.org/files/Articles/1433960/xml-images/feart-12-1433960-g005.webp), green circles in panel A are individual lake thicknesses. The 936 × 1925 raster gives (x, y) ≈ (706.5, 543) from the upper left for the unaccounted-for Laguna Serena circle between y = 561 (50 mm) and 469 (75 mm), or ~54.9 mm. LS02 49, LS03 73, LS04 86 and LS05a 68 mm give 69.0 ± 15.34 mm. Including 55 mm yields 66.2 ± 14.69 mm, matching the published 66 ± 15 mm. Across the northern lake cores it restores n = 17, median 86 mm and range 43–168 mm using the source means. This checks the attribution, independently of catalog exclusions or arithmetic corrections.
* [LS06](https://doi.org/10.58052/IERTS0002), 6.7 m away, explicitly lacks a thickness in both the registration and Table 2. LS05 has no bed. The nearest included drive LS04 is 20.8 m from LS01. Keep the LS01 fix and a single undifferentiated bed. Infer complete local coverage from the protocol requiring a visible basal contact and collection between the visual boundaries. Section 3.2 reports 0.5–2 cm of cover and the coring protocol typically recovers 5–15 cm of substrate. No individual LS01 contact log or pulse split is available.


The [revised archive register](archive-serena.json) removes LS01 from the occurrence-only list. The [previous survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/hudson-1991-two-falls-reported.csv) permits an omission check.

### Effect of LS01

The old and new surveys differ by this reading alone. Regional-flanks median volume increases from 5.3109 to 5.3165 km³. Geographic log loss for measured beds moves from 0.721 to 0.719. Outer coverage is 23/24 in both editions. The modeled 9.10 cm at LS01 exceeds the inferred 5.5 cm. This agreement in catalogue-scale metrics provides no independent validation of the local estimate.

### Laguna Magdalena woodland edge

[Lawson et al. (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1), [terrestrial measurements](../../sources/hudson-1991/terrestrial_measurements.csv), row 22, record LM_W03 on a roughly 40° slope at the woodland edge on 10 January 2020. As at CCL2_S06, this departs from the locally flat sampling criterion in [Streeter et al. (2024), §2.4](https://doi.org/10.3389/feart.2024.1433960). The note does not document bounding contacts or a stable patch here. The sharp contacts at LM_W04 apply only to that pit. Downgrade section coverage at LM_W03 to partial because retention is uncertain. No erosion rate or thickness adjustment is implied. Preserve the measured mean of 105, 95, 110 and 105 mm, rounded to 10.4 cm. The two August falls remain unresolved.

## Laguna Magdalena grass and shrub pits

On 10 January 2020 the crew measured six pits in this group. The [original locality ledger](localities.csv) rejected LM_G05 and LM_G06 because soil was present. A second reading of [Lawson et al. (2024)](https://doi.org/10.17630/c8d9774d-e669-433e-9da7-53038c5c81d1), [terrestrial register rows 18–19](../../sources/hudson-1991/terrestrial_measurements.csv), distinguishes the **discrete coarse tephra layer** from the indistinct material at other mixed sites. Keep these two readings as qualified proxies for local fallout. No separate soil thickness is available to subtract.

| Section | Longitude, latitude | Four faces in mm | Pit mean and accepted thickness |
|---|---|---|---|
| H91-T-LM_G05 | −72.08992, −46.23738 | 50, 48, 24, 31 | 153/4 = 38.25 mm → 38 mm → **3.8 cm** |
| H91-T-LM_G06 | −72.08992, −46.23755 | 44, 48, 43, 57 | 192/4 = 48 mm → **4.8 cm** |

* **Field evidence.** G05 is in short grass. The note compares its grass to LM01, then explicitly describes a thick, distinct coarse tephra layer mixed with soil. G06 is shrubby with some grass and the observer compares its tephra directly to G05. [Streeter et al. (2024), §§2.4, 3.2, 3.5 and 4.1](https://doi.org/10.3389/feart.2024.1433960) selected stable ground, excavated through the layer into substrate and found a single discrete CH1991 bed. Each pit was about 20 × 20 cm. The protocol used four readings when a coherent root mat and soil held the faces together, two where loose sediment prevented this. Infer complete local coverage at both pits from the four faces and excavation through the bed. The register marks both pits unsampled. No photograph of their individual contacts was located. Fig. 4D–E illustrates the method.
* **Redistribution and attribution.** Section 4.1 reports strong winds from 16 August 1991. The authors infer partial reworking of many deposits over weeks to months, with no terrestrial structures diagnostic of prolonged remobilisation. In §3.5 the 367 glass shards from 20 locations overlap phase II, a survey-wide check that cannot identify individual pulses at these two unsampled pits. Neither record describes a drift, exposed residual patch, steep slope, missing contact or older basal unit. Thickness can still be inflated by soil or trapping, or reduced by deflation or compaction. G05 varies twofold across the pit. These effects preclude assigning a direction of bias. Use the published rounded means once each without density correction. Retain unknown phase attribution and undifferentiated distal scope. No internal pulse split or overlap with 1971 is documented.
* **Identity check.** Preserve the original GPS entries, assuming WGS84. The sites lie 77.73 and 77.74 km from the vent, on bearings 119.16° and 119.17°. The southern pair of white land symbols at Magdalena in [Fig. 3, left](https://www.frontiersin.org/files/Articles/1433960/xml-images/feart-12-1433960-g003.webp) are aligned north–south about 7 pixels apart on a 250 m bar of about 98 pixels. Their separation agrees with 18.9 m on WGS84. This checks the relative geometry only. The printed ticks displace the terrestrial cluster by tens of metres. Keep the surveyed coordinates. G04, the nearest previously admitted pit, lies 45.5 and 61.8 m away respectively. Separate numbered pits with separate readings count once each even within a cluster, as with CCL2_S01 and S03 at 1.9 m separation. Four faces at one pit are replicates. Neither the proximity nor the similar 4.3 cm G04 reading supplies independent regional coverage.
* **Survey cross-check.** In [Fig. 5A](https://www.frontiersin.org/files/Articles/1433960/xml-images/feart-12-1433960-g005.webp) the purple Magdalena group spans about 38–61 mm. The six register means (47, 45, 61, 43, 38, 48 mm) give 47.0 ± 7.72 mm (sample SD), consistent with the plotted mean and whiskers. The plot checks the group, with overlapping symbols and no per-pit labels. Use the table for row identity and thickness. The pooled northern sample sizes in §3.3 do not identify omitted pits.
* **Remaining exclusions.** The notes on LLP_G01, G02 and G05 and LM_G01–03 describe mixing or indistinct beds without the positive evidence for a discrete coarse layer at LM_G05. The G03 laboratory sample identifies grains without separating the mixed host thickness. Keep CCL3_G02 discarded and LS_G04 excluded for recorded reworking. The anomalously low densities and organic content at LM01a and LM02 remain [separate concerns](README.md#preservation-in-january-2020). Of 73 land records, 65 now supply measurements or intervals. The [archive](archive-magdalena.json) removes the two restored records from the 78 Serena probes and adds the two [Cochrane leads](COCHRANE.md) and [Bosques Petrificados](SEARCH.md#magdalena-and-santa-cruz), giving 79 unfitted sites. The prior [130-site edition](aysen-provenance.json) omits just these two pits from the principal survey.

The earlier 130-to-132-site survey update gave 3.17136 km³, previously 3.17184. See the [current survey](../../../eruptions/hudson-1991/README.md) for revised results. Geographic-block measured log loss rises from 0.572 to 0.589 while outer loss falls from 1.027 to 1.019. Outer 95% coverage stays at 19 of 25 measurements. Both pits map near 6.93 cm. Soil admixture and stripping may affect both readings together. In exploratory SPS refits at 1,440 angles and 385 radial samples, the bulk estimate is 3.1711 km³ with both, 3.1716 without either, 3.1530 without G05 and 3.1539 without G06.
