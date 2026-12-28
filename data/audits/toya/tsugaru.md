# Tōya on the Tsugaru, Shimokita and Akita terraces

Two independent coastal surveys provide 23 candidate **local beds**, with 21 additions and two possible repeats held back. Each shows the white or yellow fine ash as a discrete layer in terrace sediment or cover, with enclosing material above and below. Infer complete recovery at the described bed scale and leave the eruptive phases undifferentiated. This local inference is least secure in slope deposits at Ōma and in water-laid sand at Kanita 13. The sensitivity checks below isolate group estimates and graph-only readings. Compaction, redistribution and schematic drawing remain possible. The original redraw in [the station plot](terrace-control.png) and [the ledger](terrace-register.csv) use the printed locality numbers. No thickness comes from the distribution curves in Miyauchi Fig. 1 or the schematic Azuma Fig. 3.

## Azuma, 1995

[変動地形からみた津軽半島の地形発達史](https://doi.org/10.4116/jaqua.34.75), pp. 77–80. [Fig. 7 and locality key](https://www.jstage.jst.go.jp/article/jaqua1957/34/2/34_2_75/_pdf/-char/ja#page=6) tie individual sections to [Figs. 4–6](https://www.jstage.jst.go.jp/article/jaqua1957/34/2/34_2_75/_pdf/-char/ja#page=4). The publisher PDF has SHA-256 cd0908d527106cdcd09093d8651af90327ab9138c50c6a6d16fd0126ac8c2032. Glass indices 1.496 at 4 and 7 and 1.498 at 18 support the author's correlation. Legend 2 is Tōya. Omit the pumice triangles (3), weathered ash (1), dune deposits (4) and water-laid sand (6). Read the V-marked bands alone. Page 77 gives about 20 cm across surfaces. Use each calibrated column in preference to applying that summary everywhere.

Of 32 stations, use 1, 4, 7, 10, 13–16 and 20–22. Hamana 9 and Ōsawanai 17–18 are possible repeats of T035 and T036. The latter pair includes an east-side cut, but the earlier generic locality doesn't identify which one. Retain the earlier data once pending field ties. In 2, 3, 5, 6, 8, 11, 12, 19 and 23–32 no secure separate V-marked interval can be read. The thin blank space in 11 is insufficient by itself. At 13 the band separates two parts of the water-laid sand. The river-left section 22 differs from nearby 13 and 4 in having the ash directly on gravel. T037 names 郷沢, whereas 14 is a separately named 小館野 cut 2.39 km from the T037 point. A repeat is possible at district accuracy. Test omission of 14. The adjacent exposure at 23 instead shows silt. Do not infer a zero.

Use PyMuPDF, PDF page 6, first and only embedded image, 4140 × 6020 px. Crop (414, 692, 3850, 3973) by Pillow, origin top left, positive right and down. The log coordinates in the ledger are relative to this crop. The three independent bars give approximately 101 px/m (5 m ≈ 505, 4 m ≈ 400, 5 m ≈ 505). Allow 99–103 px/m and three pixels per contact for the heavy stroke. For d = BaseY − TopY use floor[100(d−6)/103] to ceil[100(d+6)/99] cm. For a reading check, average row indices with at least 92% black across the central 72 px within ±5 rows of each hand pick. At 7 the resulting rows are 396.6 and 412.5 px, consistent with 397 and 413. Use the V marks for identification and the bounding lines for the contacts.

For map checks use page 4's 4140 × 6020 image. Crop the northern, eastern and western panels to (840,720,2700,1720), (400,2200,1480,4900), (1750,2100,3240,3970) respectively and reduce dimensions by two. Four named districts use [GSI Address Search](https://msearch.gsi.go.jp/address-search/AddressSearch?q=青森県外ヶ浜町三厩元宇鉄) directly. The other queries are 青森県五所川原市金木町嘉瀬, 青森県つがる市車力 and 青森県つがる市木造亀ケ岡. These positions are district proxies, including the cut south of Kamegaoka at 21. Allow several kilometres.

## Miyauchi, 1988

[東北日本北部における後期更新世海成面の対比と編年](https://doi.org/10.4157/grj1984a.61.5_404), pp. 404–422. [Fig. 8, p. 411](https://www.jstage.jst.go.jp/article/grj1984a/61/5/61_5_404/_pdf/-char/ja#page=8) distinguishes Tōya fine ash (key 7) from other fine ash (6), scoria (8) and pumice (9). PDF SHA-256 1d533f38227c36a4bf14a333288e64ef89b0af3653ca88f2908db78950b99a91. Take individual measurements and grouped descriptions only where the author names the logs together and each log has a matching interval or keyed band. Numbers shared within a group have dependent reporting precision.

* 1, Tagadai, about 12 cm in mud, may duplicate MI18-01. The [inset](https://www.jstage.jst.go.jp/article/grj1984a/61/5/61_5_404/_pdf/-char/ja#page=2) and GSI 八戸市多賀台 at 141.441055° E, 40.583836° N put this close to that site. Hold pending a cut-level match. 2–3, 7–8 and 10–12 have no quantified Tōya. Matsumae 9 at about 20 cm is consistent with T012. Exclude separate MtP and Aso-4.
* 4–6. [Page 408](https://www.jstage.jst.go.jp/article/grj1984a/61/5/61_5_404/_pdf/-char/ja#page=5) gives 12–20 cm at these very logs. Ash in slope cover or at base of the tephra package, including distinct pumice lenses. G18-18 is a town proxy with 15 cm between loam and gravel. Of the three, 5 is closest to that proxy. 4 has pumice above and below, 6 has mud beneath the ash and sand below that. Hold 5 for possible overlap and test dropping both retained Ōma logs.
* 13. W surface tephras contain separate FkP and Tōya bands over a buried soil. 14–15 and 18–19. Pages 410 and 414 explicitly link about 15 and 10 cm respectively to these pairs. 15 has only a thin marker at the base of the cover, so its value relies on the text. T040 is a district proxy for 12 cm at Higashino. Hold 15 as a possible repeat and test dropping 14 as well. 16–17 and 20–21 lack a secure Tōya band.
* 22. Use only the discrete keyed interval in weathered ash tied by the section correlation to 23. 23–24 have about 15 cm per p. 415, basal in the tephras over a terrace succession. 25 shows a marker directly over gravel with no readable width. 26, 28–30 have no usable interval. The text on p. 416 links about 10 cm to 27, at the foot of the tephra cover by the 100 m shoreline. 31–32 show submarine deposition in the Anden Formation with an expanded second depth scale. T044 already covers the Anden coast. Retain these as checks only.

The separate field symbols are 0.81 km apart for MY88-04 and 05. Between 14 and 15 the separation is about 0.73 km. The earlier town and district proxies cannot locate a particular face. Test omission of MY88-04, 06, 13 and 14 together. The nearest prior positions and distances in the ledger compare all 99 original entries using 111.2 km per degree latitude and the local cosine factor for longitude.

Use the sole embedded 4109 × 6046 px scan on each PDF page. Crop with each rectangle below after multiplying its four bounds by 4109/543 and truncating to integers. Resize to the dimensions given, Pillow default. Log and map picks are in the reduced crops, top-left origin. For Fig. 8 the 0–5 m bar near x 411 spans rows 753–1063. Allow 60–64 px/m and one pixel at each contact. Logs 13 and 22 each span 7 px. Round 100(7−2)/64 down and 100(7+2)/60 up to get 7–15 cm. These are reading limits only.

| PDF page | Fig. | crop | resized px |
|---|---|---|---|
| 6 | 6 | 110 70 420 413 | 1162 × 1286 |
| 8 | 8 | 40 40 466 380 | 1597 × 1275 |
| 10 | 10 | 30 70 480 410 | 1687 × 1275 |
| 11 | 11 | 110 300 360 630 | 937 × 1237 |
| 12 | 12 | 40 350 490 650 | 1687 × 1125 |

## Approximate geographical locations

Map-derived positions use the printed north direction and distance bar, anchored on [GSI standard maps](https://maps.gsi.go.jp/) in Web Mercator. For source pair (x,y), add scale times (x−X,y−Y) to (gx,gy) on 256 px GSI tiles with the NW tile u,v at zoom z. Convert to decimal degrees by standard inverse slippy-map projection. These are approximate positions. Allow about 1 km at the detailed Miyauchi panels and several kilometres at the Tsugaru panels. These anchors do not establish independent registration accuracy. At MY88-04, for example, (518,703) gives (376.36,481.27) on the Ōma mosaic. The separate Benten Island symbol around (269,79) projects near (318,336) vs (323,332) on GSI, a discrepancy of about 0.18 km. In the Fukaura panel the cape near (60,1184) projects to about (590,636) vs (595,638) on GSI, about 0.16 km. AZ95-04 lands within 0.4 km of the GSI locality for 青森県外ヶ浜町蟹田大平山元. Several exposures lie beyond these controls.

| Panel | Feature | z u v | X Y | gx gy | scale |
|---|---|---|---|---|---|
| AN | Takano cape | 11 1822 765 | 874 189 | 401 289 | 0.422 |
| AE | Kanita mouth | 11 1823 766 | 356 503 | 279 385 | 0.457 |
| MO | Ōma cape | 12 3650 1526 | 289 204 | 323 365 | 0.233 |
| MF | Cape off Fukaura | 12 3637 1539 | 621 666 | 717 518 | 0.227 |
| MH | Mizusawa mouth | 12 3640 1544 | 140 620 | 294 542 | 0.229 |
| MK | Kitaura bay | 12 3637 1550 | 770 414 | 405 332 | 0.229 |

Search on 28 December 2026 UTC used CiNii, J-STAGE and GSI for 洞爺火山灰, 洞爺テフラ, 洞爺 火山灰 段丘, Toya ash, 白タフ and place names. Neither paper supplied a tabulated survey of exposure coordinates or individual thicknesses for the graph-only beds. The papers use historical terrace chronology. Stratigraphy supports the marker assignments independently of the historical age estimates. A station register would supersede the panel estimates. The [Nopporo abstract](https://doi.org/10.15080/agcjchikyukagaku.70.1_5) identifies TU-1, TU-2 and RC but the PDF downloads truncated before recovery of the borehole logs. Check those contacts separately. Spfa-1 searches included 支笏降下軽石, 十勝 軽石 降下 and 三陸沖 KH94-3 LM-8. No new defensible section is proposed for that eruption in this search. Neither publisher scans nor GSI tiles are offered for redistribution.

## Sensitivity to location and bed interpretation

The [whole-section field](../../../eruptions/toya/README.md) moves from 37.81 to **37.54 km³**. Measured block error falls from 1.201 to 1.060 and outer-quarter error from 0.511 to 0.427. Upper-bound block error rises from 0.136 to 0.186. Refit with `evidence.reconstruct` after omitting each group below. The 21 new records come from two publications, with dependent precision within the paired descriptions.

| Omitted from the phase register | Volume (km³) |
|---|---:|
| Eleven Azuma columns | 38.30 |
| Ten Miyauchi columns | 37.04 |
| MY88-04, 06, 13 and 14 near earlier district proxies | 37.48 |
| MY88-04, 06, 14, 18, 19, 23 and 24 with shared descriptions | 37.35 |

The source survey on a 1,440-bearing, 385-radius grid gives 37.24 km³. Dropping Ōma 4 and 6 gives 37.27, Kanita 13 alone 37.25, AZ95-14 with MY88-14 37.37 and the two scaled Miyauchi beds 37.04. Converting all 15 new intervals to measurements at their low or high endpoints gives 39.17 or 36.48 respectively. These are alternative refits. They do not form a confidence interval or assume independent station errors.
