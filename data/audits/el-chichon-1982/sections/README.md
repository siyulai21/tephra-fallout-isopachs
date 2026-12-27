# Reading the El Chichón sections

[Field decisions](../PHASES.md) · [Station ledger](logs.csv) · [Phase rows](../../../inputs/el-chichon-1982-phases.csv) · [Replay](../../../../benchmarks/phase_sources.py)

A station number belongs to its survey. The section labels in the figures are the keys in `logs.csv`. A separate review number counts data rows from 01. Blue marks a transfer, red a withheld reading or a log without a usable bed, orange a profile proxy or conflicting reading, and teal a geographic control. The original station numbers remain visible on the map. Rings identify the locations of the sections with thickness evidence. An unringed dot on the regional survey map alone gives no bed thickness.

## Original figures and checks

| Source | Unmarked | Marked | Detail |
|---|---|---|---|
| Scolamacchia & Macías, Fig. 1b | [Survey map](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/el-chichon-1982/sections/stations.png) | [Station numbers](stations-key.png) | Location by section ID |
| Fig. 4a–c | [Foldout](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/el-chichon-1982/sections/east.png) | [01–31](east-key.png) | [01–09](logs-01.png) · [10–18](logs-10.png) · [19–27](logs-19.png) · [28–31](logs-28.png) |
| Fig. 4d–e | [South and crater](south.png) | [32–49](south-key.png) | [32–40](logs-32.png) · [41–49](logs-41.png) |
| Table 2 | [Contacts](contacts.png) | [72, 26, 73](contacts-key.png) | [Notes aligned to section and map](contacts-cards.png) |
| Scolamacchia Ruffino, Fig. 3.21 | [Thesis](https://hdl.handle.net/20.500.14330/TES01000345305) | Original numbered columns | Links below open each source page. No thesis artwork redistributed. |
| Sánchez-Rubio, Figs. 1, 3 | [March profiles](march.png) | [I–III](march-key.png) | [Measured dots](outlying-cards.png) |
| Nooren et al., Fig. 2b | [Delta](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/el-chichon-1982/sections/delta.png) | [Pozpetr and controls](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/el-chichon-1982/sections/delta-key.png) | [Core identifier](outlying-cards.png) |

The readings were checked on 23 December 2026 by rereading the plotted labels at larger scale and comparing the Spanish profiles with the journal sections. This is a same-reader check. In the index, A means the single printed A1/2 or A1–2 package. All thicknesses are in cm. A dash means no usable number. The last column separates uncertain first readings from the decision after enlargement. The [ledger](logs.csv) gives individual exclusions and map picks. Only values labelled as fall enter the register. The profiles do not share a vertical scale.

## Location checks

All pixels count right and down from the upper left, starting at zero, with centres estimated in the printed symbols. Reproduce the journal map with Poppler `pdftoppm -scale-to 4320` on PDF page 3. The ledger uses one third of the 3339 × 4320 page. Multiply both coordinates by three and subtract (365,350) for the crop. The 1982 crater is (492.6,427). Take the bearing clockwise from north as `atan2(x − 492.6, 427 − y)`. Carry the *printed* section distance along that bearing on WGS84 from (−93.228°, 17.360°). For example 107 at (577.2,429.6) gives 91.76° and 3.6 km, hence (−93.194144°, 17.358998°). Use the historical Esquípula Guayabal polygon at (611,463) for the trench group. Do not use the resettled town. Trailing decimals are for deterministic replay.

The frame ticks imply about 34 and 26 m per reduced pixel on different axes. The scale bar suggests 38. Five independently located settlement centres suggest about 32. The last column checks a uniform 32 m per pixel projection without fitting to any one settlement. The symbols span several pixels and the town is larger still.

| INEGI 2020 locality | x, y | Map / geographic bearing | Offset (m) |
|---|---|---|---:|
| 070680005 Viejo Nicapa | 557, 216 | 17.0° / 15.2° | 338 |
| 070680021 Tectuapan | 720, 144 | 38.8° / 37.5° | 441 |
| 070250001 Chapultenango | 819, 497 | 102.1° / 101.8° | 82 |
| 070250003 Guadalupe Victoria | 715, 566 | 122.0° / 120.4° | 252 |
| 070330017 Vicente Guerrero | 558, 660 | 164.3° / 165.0° | 150 |

[INEGI, ITER 2020, Chiapas](https://www.inegi.org.mx/contenidos/programas/ccpv/2020/datosabiertos/iter/iter_07_cpv2020_csv.zip) supplies town proxies for Nicapa, Tectuapan and Ostuacán (070620001). Use the west sign on the full longitude. Town positions are 7.31, 11.97 and 12.65 km from the vent. Section dots span about 0.2 km. Across the 48 transferred journal-frame positions, the median difference between uniform-scale and printed range is 0.51 km, reaching 1.74 km at 44. Section 4 uses the shared 3–4 symbol and the 5 m offset as an approximate radial increment. The pair of 3b logs uses one bearing and different ranges. Neither offset resolves a field coordinate to metres.

For 5, 45b, 45c and 45d use only the profile order and distance fraction between the mapped endpoints on BB′. Use 27 (558,405.5) to 18 (648,386.9) and 45 to 42, respectively. This interpolates a bearing, never a thickness. For section 125 use [thesis Fig. 3.1](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=73) at 1016 × 1400, cropped from (195,250), crater (180,235), point (348,96). Its 50.4° bearing and 7 km place it at (−93.177243°, 17.400313°). A 1.064 factor brings this frame to the scale of the journal figure for the alternative location test.

## March and delta checks

In Sánchez-Rubio's native page images (2552 × 3508) use origins (1210,1720) for Fig. 1 and (1320,850) for Fig. 3. The stacked copy starts 170 px lower on the map and places the graph at y = 1020. The author identifies three field measurements on p. 49. The enlarged dot centres at (293,376), (373,403) and (523,427) read about 19.5, 12.5 and 6.2 cm. Recheck with the 0, 10, 20 and 100 cm ticks at y ≈ 451, 413, 375 and 67. Allow a four-pixel radius for symbol and baseline placement. Rounding (451 − y ± 4) / 3.85 outward gives 18–21, 11–14 and 5–8 cm. The axis spans 25 km from x ≈ 90 to 1053. Use 5.2 km and the Fig. 1 direction from (317,782) to (346,628) for I, giving (−93.218943°, 17.406173°). The map calls its scale approximate. The named town dots (418,562) and (654,517) at graph distances of about 7.3 and 11.2 km use the town positions above. The thinning curve, inferred maximum and Fig. 4 contours provide no other stations.

Nooren et al. (2017), p. 531, Fig. 2b shows Pozpetr south of 336 and north of PP1 along the profile. The deposit comes from the 2009 description. The 2017 map supplies only location. At PDF page 3 rendered to height 7500, take origin (2400,2030), or (1200,220) within the delta crop. The black dot is (941,545), distinct from the overlapping labels and the other core dots. Table A2 on p. 548 supplies the following controls.

| Site | x, y | Longitude, latitude | Residual (m) |
|---|---|---|---:|
| 112 | 867, 95 | −92.594, 18.595 | 37 |
| 252 | 855, 285 | −92.575, 18.549 | 12 |
| 426 | 820, 190 | −92.595, 18.568 | 45 |
| 443 | 301, 108 | −92.733, 18.530 | 13 |
| 444 | 312, 148 | −92.726, 18.522 | 36 |
| 445 | 322, 181 | −92.719, 18.515 | 52 |
| 440 | 102, 297 | −92.761, 18.463 | 47 |
| 432 | 74, 459 | −92.749, 18.422 | 13 |

`pozpetr_position` fits a similarity from (x − 941, 545 − y) to local east and north in metres around (−92.52°, 18.5°). Scale is 28.91 m/px and rotation 24.86°. The offset gives (−92.523818°, 18.496825°). Omitting 112 predicts that control within 56 m. Omitting both 112 and the crowded 426 leaves the core within 25 m of this solution. The dot itself spans roughly 450 m. The printed latitude in 2009 has 72 seconds. Interpreting both endings as decimal minutes gives a point 165 m away, carrying surplus seconds gives 880 m. Use the centre on the later map and test both alternatives.

## Reading index

| Key | Source | Log | Range km | Label position x, y | Fall in cm | Review |
|---|---|---|---:|---|---|---|
| [01](logs-01.png) | 4a | 1 | 1.3 | 436, 1012 | — | No fall value on reread |
| [02](logs-01.png) | 4a | 1b | 2.3 | 616, 732 | C 2 | Same on reread |
| [03](logs-01.png) | 4a | 19 | 2.9 | 832, 888 | — | No fall value on reread |
| [04](logs-01.png) | 4a | 3 | 3.2 | 1028, 688 | — | 5 in both profiles. Photo caption contradicts. |
| [05](logs-01.png) | 4a | 4 | 3.205 | 1268, 816 | C 5 | Same on reread |
| [06](logs-01.png) | 4a | 107 | 3.6 | 1496, 768 | B 5  C 2 | 2 in both. 5 elsewhere in section. |
| [07](logs-01.png) | 4a | 3b | 3.68 | 1716, 896 | C 5 | Same on reread |
| [08](logs-01.png) | 4a | 3b | 3.7 | 1928, 1092 | A 5  B 4 | 5 and 4. Kept apart from 07. |
| [09](logs-01.png) | 4a | 90 | 4.7 | 1772, 1480 | B 9 | Same on reread |
| [10](logs-10.png) | 4a | 20 | 4.9 | 2004, 1460 | A 5 | Same on reread |
| [11](logs-10.png) | 4b | 109 | 1.3 | 2388, 460 | C 4 | Same on reread |
| [12](logs-10.png) | 4b | 27 | 1.7 | 2616, 584 | — | No fall value on reread |
| [13](logs-10.png) | 4b | 18 | 4.7 | 2876, 808 | A 8 | Same on reread |
| [14](logs-10.png) | 4b | 67 | 4.8 | 3124, 704 | B 5  C 5 | Same on reread |
| [15](logs-10.png) | 4b | 68 | 5.3 | 3368, 736 | A 4 | Same on reread |
| [16](logs-10.png) | 4b | 69 | 5.8 | 3592, 772 | A 2 | 2 twice. Distance differs in HH′. |
| [17](logs-10.png) | 4b | 45 | 6.5 | 3812, 804 | A 5 | Same on reread |
| [18](logs-10.png) | 4b | 45b | 6.7 | 4024, 796 | A 5 | Same on reread |
| [19](logs-19.png) | 4b | 45c | 7.5 | 3536, 1112 | A 5 | Same on reread |
| [20](logs-19.png) | 4b | 45d | 7.7 | 3764, 1116 | A 5 | Same on reread |
| [21](logs-19.png) | 4b | 42 | 8.5 | 4012, 1100 | A 5  B 2 | Same on reread |
| [22](logs-19.png) | 4c | 75b | 1.8 | 2416, 1928 | — | No fall value on reread |
| [23](logs-19.png) | 4c | 75 | 2.5 | 2656, 1672 | — | C symbol only in both. |
| [24](logs-19.png) | 4c | 76 | 3.5 | 2912, 1900 | A 19 | Same on reread |
| [25](logs-19.png) | 4c | 53 | 3.7 | 3176, 1908 | A 19 | Same on reread |
| [26](logs-19.png) | 4c | 52 | 3.9 | 3408, 1900 | A 15    /    retain ≥13 | 15 twice in profiles. Table gives 13. Retain ≥13. |
| [27](logs-19.png) | 4c | 51 | 4.5 | 3640, 1928 | A 14 | Same on reread |
| [28](logs-28.png) | 4c | 50 | 5 | 3904, 1920 | A 13 | Same on reread |
| [29](logs-28.png) | 4c | 47 | 6 | 3364, 2220 | A 13 | Same on reread |
| [30](logs-28.png) | 4c | 48 | 6.3 | 3640, 2220 | A 13 | Same on reread |
| [31](logs-28.png) | 4c | 28 | 7.5 | 3940, 2220 | A 12 | Same on reread |
| [32](logs-32.png) | 4d | 120 | 1.5 | 560, 656 | — | No fall value on reread |
| [33](logs-32.png) | 4d | 99 | 2.2 | 752, 668 | — | No fall value on reread |
| [34](logs-32.png) | 4d | 100 | 2.3 | 988, 660 | C 4 | Same on reread |
| [35](logs-32.png) | 4d | 80 | 2.4 | 1252, 656 | — | No fall value on reread |
| [36](logs-32.png) | 4d | 150 | 6 | 1652, 800 | A 6 | Same as 35a. |
| [37](logs-32.png) | 4d | 149 | 7.5 | 1880, 800 | A 6 | Same as 35b. |
| [38](logs-32.png) | 4e | 62 | 0.2 | 432, 1776 | — | No fall value on reread |
| [39](logs-32.png) | 4e | 63b | 0.3 | 680, 1740 | — | No fall value on reread |
| [40](logs-32.png) | 4e | 65 | 0.6 | 984, 1704 | — | No fall value on reread |
| [41](logs-41.png) | 4e | 30 | 0.5 | 1316, 1712 | — | No fall value on reread |
| [42](logs-41.png) | 4e | 32 | 0.5 | 1680, 1820 | — | No fall value on reread |
| [43](logs-41.png) | 4e | 100J | 1.3 | 2016, 1816 | B 2 | Same on reread |
| [44](logs-41.png) | 4e | 61 | 0.1 | 484, 2620 | — | No fall value on reread |
| [45](logs-41.png) | 4e | 46 | 0.2 | 760, 2576 | — | No fall value on reread |
| [46](logs-41.png) | 4e | 120 | 0.5 | 1104, 2660 | — | No fall value on reread |
| [47](logs-41.png) | 4e | 108 | 0.02 | 1368, 2576 | — | No fall value on reread |
| [48](logs-41.png) | 4e | 120b | 0.4 | 1664, 2600 | — | No fall value on reread |
| [49](logs-41.png) | 4e | 29 | 0.6 | 1960, 2580 | — | No fall value on reread |
| [50](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=113) | 3.21B | 5 | 3.9 | BB′ | A 4 | Same on reread |
| [51](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=117) | 3.21D | 82 | 3.7 | HH′ | B 8 | Same on reread |
| [52](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=117) | 3.21D | 83 | 3.8 | HH′ | C 5 | 3 or 5 on small copy. 5 enlarged. |
| [53](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=117) | 3.21D | 84 | 3.7 | II′ | B 1 | B 1. C label near 150, no secure dimension. |
| [54](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=117) | 3.21D | 103b | 3.75 | II′ | C 2 | Crowded 2 confirmed above S2. |
| [55](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=117) | 3.21D | 104 | 3.5 | LL′ | A 5  B 0.5 | Same on reread |
| [56](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=117) | 3.21D | 105 | 4 | LL′ | C 5 | 3 or 5 on small copy. 5 enlarged. |
| [57](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=117) | 3.21D | 106 | 4.3 | LL′ | A 5 | Same on reread |
| [58](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=117) | 3.21D | 125 | 7 | LL′ | A 5 | Same on reread |
| [59](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=117) | 3.21D | 44 | 8 | LL′ | A 2 | 7 or 2 initially. 2 beside the lower bed. |
| [60](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=117) | 3.21D | 43 | 9.5 | LL′ | A 2 | 7 or 2 initially. 2 crossed by leader. |
| [61](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=121) | 3.21F | 97 | 1.3 | MM′ | — | No fall value on reread |
| [62](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=121) | 3.21F | 95 | 2.3 | MM′ | — | No fall value on reread |
| [63](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=121) | 3.21F | 98 | 2.5 | MM′ | — | No fall value on reread |
| [64](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=121) | 3.21F | 6 | 8.5 | AA′ | A 6  B 3 | B 3 visible on enlargement above S1. |
| [65](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=122) | 3.21G | 102 | 2.5 | EE′ | — | No fall value on reread |
| [66](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=122) | 3.21G | 113 | 4.5 | EE′ | A 5 | Same on reread |
| [67](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=122) | 3.21G | 114 | 4.7 | EE′ | A 5  B 5 | Same on reread |
| [68](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=122) | 3.21G | 15 | 4.8 | EE′ | A 5 | Same on reread |
| [69](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=122) | 3.21G | 111 | 5.5 | EE′ | A 4 | Same on reread |
| [70](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=122) | 3.21G | 110 | 6 | EE′ | A 3 | Same on reread |
| [71](https://tesiunamdocumentos.dgb.unam.mx/ptd2005/03095/0345305/0345305.pdf#page=122) | 3.21G | 13 | 6.3 | EE′ | A 3 | Same on reread |
| [72](contacts-cards.png) | Table 2 | 10 | 6.3 | S1-0 notes | A 9 | 9, eroded. Same on reread. |
| [73](contacts-cards.png) | Table 2 | 54 | 4.5 | S1-1 notes | A 18 | 18, confirmed under S1-1. |

Log positions are centre picks near the relevant bed or package, in the full page render. For the thesis the printed section key, panel and transect replace pixel positions. Read the named columns in the linked plates. The table-only rows refer to the Notes column at right. The unnumbered 13 cm mentioned at 3.7 km below S1-1 cannot securely be assigned to the 3b, 53, 82 or 84 log.

## Editions and permissions

- [Scolamacchia & Macías (2005)](https://rmcg.geociencias.unam.mx/index.php/rmcg/article/view/852), *Revista Mexicana de Ciencias Geológicas* 22, 159–180, [publisher PDF](https://rmcg.geociencias.unam.mx/index.php/rmcg/article/download/852/859/3441), SHA-256 `4bd354cafca2278a9e8e7d06b960dfcee9045312c24df9e6ba86bb0f48a8b1e5`. Pages 3, 6, 9, 10 at longest edges 4320, 3000, 4200, 3100. Poppler applies the 90° foldout rotation. Integer crop boxes, exclusive right and bottom, are (365,350,3070,2600), (140,180,2180,2770), (128,125,4172,2616), (215,255,2225,2924).
- [Sánchez-Rubio](https://rmcg.geociencias.unam.mx/index.php/rmcg/article/view/1346), volume 6(1), printed 1985, pp. 48–51. [Publisher PDF](https://rmcg.geociencias.unam.mx/index.php/rmcg/article/download/1346/1161/4925), SHA-256 `f73bc1ea886f20147c5cec1fd195e29bdc92de87024a555a1847f937cc33100d`. Native scans via `pdfimages -png`, boxes (1210,1890,2350,2910) and (1320,850,2440,1490). Both journal articles carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Nooren et al. (2017)](https://doi.org/10.5194/esurf-5-529-2017), [PDF](https://esurf.copernicus.org/articles/5/529/2017/esurf-5-529-2017.pdf), SHA-256 `93d06262b8f1d39ad4454f103ab1224280ffc879d77e8354f97506792d979b14`. Box (1200,1810,4500,2990), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Changes to the licensed figures include cropping, greyscale or palette reduction, joining panels and adding review marks and captions on the marked copies and cards.
- [Scolamacchia Ruffino (2005), UNAM](https://hdl.handle.net/20.500.14330/TES01000345305), `0345305.pdf`, SHA-256 `209028ec41f3451209a7ab10252b626cd5ffbc234627737d4b031250b882978b`. Printed pp. 59, 96, 99–100, 103 and 106–108. Check the published lettering and contacts on the linked original before changing a reading.
