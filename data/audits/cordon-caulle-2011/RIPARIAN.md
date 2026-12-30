# Nahuel Huapi stream banks, 16 April 2014

**Later survey review.** The [Pireco basin audit](PIRECO.md) reopens marks a–d with the larger-scale Fig. 2.5 and the seven-year interpretation. Use the four new locations and the three earlier dated profiles once each.

## Previous reconstruction · 26 December 2026

The [survey before the forest additions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/cordon-caulle-2011-pre-forest-reported.csv) has 101 stations. See the [current reconstruction](FOREST.md). Angular Reach with regional flanks gives a median-map bulk volume of **2.351 km³**, compared with [2.546 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/90f99598a9c0328b48850ee67721c5dcff86613b/eruptions/cordon-caulle-2011/results/angular-reach+regional-flanks/report.json) on the previous survey. [Archived case](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/cordon-caulle-2011/README.md) · [Holdout results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/cordon-caulle-2011/results/angular-reach+regional-flanks/report.json)

**Sensitivity to the five ports.** Keeping just the three stream profiles alongside the previous survey gives 2.497 km³. Including the ports changes both the spatial coverage and the mix of limits and intervals. Puerto Traful has about 5 cm against a fitted median of 4.94 cm. The median at Puerto San Martín is 0.54 cm against 0.2–0.4 cm at the landing. Puerto San Carlos gives 3.5–4 cm against 2.36 cm. These three readings do not identify individual phases.

Pireco has 43 cm against 22.27 cm. Sample positions along the reach and local preservation could contribute to this difference. The 2 cm contour encloses 92 of 101 sites. The 130° western gap remains. Only nine measured depths contribute to the geographic check. Their average nominal 95% coverage is **56%**. Only one of two outer measurements falls inside its interval.

The tables give negative log loss by observation type and nominal 95% coverage for measurements. Lower loss is better. Coverage averages the individual fold percentages. Counts refer to held-out observations. A dash marks an unavailable score. The outer split uses distance. Added `PC-S23-CNB`, `PC-S23-PSC`.

**Revised survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.742 (9) | 56.2% | 1.618 (88) | 0.138 (2) | 3.057 (2) |
| Quadrants | 1.995 (9) | 100.0% | 2.813 (88) | 0.467 (2) | 3.026 (2) |
| Outer distance band | 2.175 (2) | 50.0% | 2.678 (22) | 0.044 (1) | 3.940 (1) |

**Previous survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 2.198 (5) | 37.5% | 1.642 (88) | — | — |
| Quadrants | 2.105 (5) | 87.5% | 2.825 (88) | — | — |
| Outer distance band | 2.334 (2) | 50.0% | 2.850 (22) | — | — |

The [five lake ports](PORTS.md) provide separate evidence in this edition.

## Source and decision, 26 December 2026

[Díaz Villanueva, Carrillo & Modenutti (2023)](https://doi.org/10.1016/j.limno.2023.126055)
identify the 2011 Puyehue–Cordón Caulle deposit at six streams. In the
[archived preprint](https://hdl.handle.net/11336/233954), pp. 4–5 and 10,
Fig. 1 and Table 1, the authors report **tephra layer depth (cm)** in
exposed riparian soils, with five readings per reach. They distinguished
the bed by abrupt changes in lithology and grain size. Table 1 gives one
depth per reach. Keep that number once. The authors sampled sand and
biofilms in the channel separately. Those samples contain remobilized
material and cannot supply bed thicknesses.

[Carrillo (2019)](https://hdl.handle.net/11336/83740), Universidad Nacional
del Comahue doctoral thesis, pp. 46–53, 59–62, Figs. 2.1–2.5 and Tables
2.1–2.3, gives the bank ruler protocol and the larger sampling network.
The bank depths at Pireco, La Estacada and Ragintuco agree exactly with
the dated survey and the listed elevations agree across the two tables.
The article gives a generic elevation of 750–800 m in the text. Use the
individual Table 1 entries for identification.

Treat each of those three positive depths as a measurement of the whole
local bed. This is an inference from the soil exposure, description of
abrupt changes, measurements of the layer itself, and survey after the
eruption and before the 22 April 2015 Calbuco fall. Neither paper provides
an individual stratigraphic log proving an intact upper contact at every
replicate. Bank erosion and local redistribution remain possible. No
phase separation was reported, so retain `undifferentiated_distal` and
`PhaseAttribution=unknown` even for these inferred complete sections.
No bank reading is added to an adjacent road section.

## Station inventory and crosswalk

The letters and small red pointers are Fig. 2.2, p. 47. The column in
centimetres is the thesis Table 2.3. The integer codes in the last
column are the 2023 Table 1 site numbers. Coordinates here are figure
readings in the units defined below.

| Mark | Reach | x | y | cm | Decision |
|---|---|---:|---:|---:|---|
| a | Puyehue | 557.000 | 234.625 | 40 | Only visited Jan and Apr 2018. No dated pre-Calbuco profile or isolated PCC contacts. |
| b | Pantojo | 577.625 | 254.625 | 24 | Same 2018-only sampling as a. |
| c | Pereyra II | 604.000 | 246.125 | 12 | Visits start Oct 2014. Hold with d. |
| d | Pereyra I | 626.250 | 255.000 | 20 | Site 1 gives conflicting ties to c and d. |
| e | Pireco | 647.125 | 240.500 | 43 | Site 2, 817 m, PC-DV14-2. |
| f | Totoral | 678.375 | 235.250 | 40 | Jan 2014–Apr 2015 series. No date for the single thickness. |
| g | La Estacada | 820.125 | 342.250 | 12 | Site 3, 793 m, PC-DV14-3. |
| h | Ragintuco | 838.500 | 365.750 | 10 | Site 4, 786 m, PC-DV14-4. |
| i | Goye | 806.625 | 562.375 | 0 | Site 5. No detection limit. |
| j | Casa de Piedra | 853.750 | 594.250 | 0 | Site 6. No detection limit. |

* Table 2.2 shows only Pereyra I sampled in April 2014. Its 20 cm agrees
  with the 2023 paper's Pereyra, but that paper lists 32 km, 997 m,
  10.2 km² and 55 L/s. Those match Pereyra II in Tables 2.1 and 2.3,
  against 34.2 km, 917 m, 32.6 km² and at least 200 L/s at Pereyra I.
  Fig. 2.5 on p. 51 separates these two sites. The 20 cm cannot be
  transferred to II or added to its 12 cm. A dated register could
  settle the mismatch.
* The thesis reports a **bank** reading at Totoral and complete cover
  of the active bed in Fig. 2.3b. The latter is a cover fraction. The
  thesis Table 2.2 includes visits before and after the Calbuco fall.
  Without an identified date for the 40 cm or a description of the
  contacts there, leave the Totoral result pending. The older and
  younger falls also need separation at the two 2018-only reaches.
* [Carrillo et al.](https://hdl.handle.net/11336/91080) describe La
  Estacada and Ragintuco together as having a 10 cm layer. The two
  reach-specific tables above resolve this rounded group description.
  A repeat visit, a photo or a paper reusing the survey adds no site.

## Recovering the bank locations

The two primary tables report stream names, vent distances and
elevations. Neither supplies station coordinates. The thesis and the
CONICET records above were checked for site lists and associated files.
The article's Fig. 1 uses large number labels. The smaller station marks
in the thesis locate the individual reaches. Revisit these estimates
if a dated coordinate register is published. No thickness comes from a
map, an ash plume, or a contour.

Source file `CONICET_Digital_Nro.db79ceca-3899-4d03-9852-bb8aab2417aa_A.pdf`,
SHA-256 `f956087ccdb93750200fca487b0b572b96ecdf2b14adb03388fe9372cf53923e`.
Render PDF page 49 (printed p. 47) with
`pdftoppm -singlefile -png -f 49 -l 49 -scale-to 4760 input.pdf big22`.
The full page is 792 × 612 pt, unrotated, with the media and crop boxes
coincident. Use the 4760 × 3679 raster, upper left origin, x right and y
down. Pixel centres start at (0.5, 0.5). **Divide both axes by four**
for every number below and in the inventory. Read the centre of the
red station symbol's bounding box, excluding the letter. The triangles
span about four such units, around half a kilometre. They are offset
from the blue stream traces, especially h. Do not snap them to bridges.

[Argentina IGN WFS](https://wms.ign.gob.ar/geoserver/ign/ows?service=WFS&version=1.1.0&request=GetCapabilities)
on 26 December 2026 provided independent shoreline and river features.
Request `GetFeature` with WFS 1.0.0, `srsName=EPSG:4326`,
`bbox=-72.15,-41.2,-71.1,-40.5,EPSG:4326`, `outputFormat=application/json`
and each of `ign:areas_de_aguas_continentales_perenne` and
`ign:lineas_de_aguas_continentales_perenne`. The map does not state
a datum or projection. Fit a local affine transform by unweighted least
squares to the first eight controls in WGS84, then compare the remaining
four. Distances use 84.5 and 111 km per degree in longitude and latitude.

| Feature | x | y | Lon | Lat | Fit error m | Check error m |
|---|---:|---:|---:|---:|---:|---:|
| Nahuel Huapi west tip, gid 42909 | 629 | 483 | -71.825637 | -41.019974 | 82 | |
| Southern tip, 42909 | 698 | 596 | -71.696201 | -41.149910 | 162 | |
| Eastern tip, 41384 | 1042 | 545 | -71.151627 | -41.053310 | 254 | |
| Bariloche southern shore, 41384 | 941 | 604 | -71.309441 | -41.132340 | 234 | |
| Northern tip, 41333 | 718 | 214.75 | -71.722540 | -40.690392 | 108 | |
| Western inlet bend, 41333 | 694.5 | 297.5 | -71.7474465 | -40.7920707 | 99 | |
| Totoral north tip, 41505 | 675.5 | 192 | -71.7907818 | -40.6645954 | 313 | |
| La Estacada mouth, 853461 | 822.5 | 348.5 | -71.539150 | -40.840050 | 358 | |
| Río del Medio o Ragintuco mouth, 818120 | 834 | 363 | -71.519450 | -40.854280 | | 445 |
| Headwater lake, 41504/41361 | 634.5 | 184.5 | -71.857000 | -40.663000 | | 311 |
| Rincón western head, 41333 | 670 | 251 | -71.796294 | -40.7418822 | | 500 |
| Totoral south tip, 41362 | 677 | 221 | -71.7871745 | -40.6970934 | | 453 |

```
lon = -72.90336599368 + 0.001601001738468*x + 0.0001478540989895*y
lat = -40.50497831511 + 0.0001019621107834*x - 0.001200052088473*y
```

Each unit represents about 135 m (34 m per raster pixel). The largest
check error is at the northwest arm. Pireco lies just west of the
northern calibration network and close to the independent headwater lake
check. The westernmost excluded sites a–d are farther outside that
network. The overlay shows why shoreline fit alone is insufficient
to position a road cut. At e, (647.125, 240.500) gives
(−71.831759, −40.727609). Inverting the rounded pair
(−71.8318, −40.7276) places the point back on the symbol at
(647.100, 240.491). The corresponding reverse overlays for g and h
are (820.149, 342.273) and (838.530, 365.751). Allow roughly 1 km
for each mapped reach, including pointer placement. The nearest IGN
vertices on the named rivers are 0.26 km from e (gid 845730), 0.39 km
from g (853461) and 0.88 km from h (818120). These are approximate
reach locations. Four decimal places are for replay.

The closest earlier [Pistolesi et al.](https://doi.org/10.1007/s00445-014-0898-3)
stations are PC-CC7MV (0.86 km from e, 29.3 cm minimum),
PC-GPS162 (3.22 km from g, 3.2 cm minimum), and PC-026 and
PC-GPS162 (0.75 and 0.92 km from h, 9 and 3.2 cm minima).
The positional envelopes overlap at e and h. The 2014 measurements
describe replicated stream-bank profiles with distinct sampling support.
No common field identifier or copied reading links those profiles to a
Pistolesi trench. Keep the two surveys separate. They may still sample
the same neighbourhood.
