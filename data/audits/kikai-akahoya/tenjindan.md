# Kōya pumice and Akahoya ash at two excavations in Ōsumi

[Readings](tenjindan.csv) · [Report hashes](tenjindan-sources.csv) · [Receipt](osumi-provenance.json)

The wall drawings add 49 readings at 25 sections. Each vertical contributes one opening fall interval (or surviving minimum) and, where identifiable, one later ash interval. Each pair shares its section and position. The opening package spans A0 through A4b without resolving the pulses. Like the nearby [trench profiles](excavations.md), we assign the overlying primary Akahoya ash to D by stratigraphic position. This interpretation depends on preservation of the local sequence. The historical 189-site Unit A survey has a different scope. These are additions to the section register used for the whole deposit and joint maps.

## How to reproduce a reading

The reports give the individual contacts graphically. Use the linked PDF leaf, render with `pdftoppm -f "$leaf" -l "$leaf" -scale-to 2376 -singlefile -png report.pdf leaf` and rotate 90° clockwise. Count x right and y down from the top left, starting at zero. At 1∶80 the 4 m and 3 m bars span approximately 400 and 300 pixels respectively. The tables give the centres of the ink lines and the resulting intervals in cm. For a retained vertical span of d pixels in n pieces, allow two pixels per contact and 1% scale uncertainty. Round the lower end down from (d − 4n)/1.01 and the upper end up from (d + 4n)/0.99. At a truncated bed retain only the lower endpoint. This allows for line placement and scale. Mixing, erosion, shared drawing errors and local relief add geological uncertainty.

To inspect a pick privately, set X, TOP, BASE and ID from one span. For split ash repeat for the second span.

```sh
convert leaf.png -rotate 90 -stroke red -strokewidth 2 -draw "line $X,$TOP $X,$BASE" -fill black -undercolor white -stroke none -pointsize 18 -annotate "+$X+$((TOP-8))" "$ID" "$ID.png"
convert "$ID.png" -crop "240x180+$((X-120))+$((TOP-65))" +repage "$ID-detail.png"
```

Treat the grids as Japanese plane rectangular zone II (EPSG 6670). Transform easting and northing in metres to WGS84. Decimals distinguish plotted cuts. Neighbouring sections on a face have correlated positional and preservation errors. Check the influence of each excavation and a single pair per site.

## Nagayoshi Tenjindan 永吉天神段, Ōsaki

Kagoshima Cultural Foundation (2019), report 22, locality 3. This locality is distinct from the earlier trenches in report 8. [Pages 17–18](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-3-0022.pdf#page=25) identify IVb as Kōya fall pumice. The 3–5 mm value is grain size. Trace IVb under yellow-orange IVa ash and exclude younger soil including Ikeda pumice in IIIb. At eight covered verticals both outer contacts are visible. At CD6, cultivation (I) directly overlies IVb and the IVa lens ends nearby. Count only the surviving pumice, conditional on no local enrichment. Skip cut or unresolved reaches on walls 2, 3 and 5, roots and the mixed IVb/V patch in grid 9 on wall 4. Use the second grid 10 exposure once. Mixed or humic material ([leaf 51](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-3-0022.pdf#page=51), [68](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-3-0022.pdf#page=68)) records Akahoya material without a separate primary thickness. Deeper VII is the Satsuma marker and XI contains secondary Shirasu.

Use [note 15](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-3-0022.pdf#page=6), [Fig. 6](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-3-0022.pdf#page=29) and the insets. Follow the [Satsuma grid registration](../sakurajima-satsuma/osumi.md) at these x positions. From the top left of A1, u increases across the numbers and v down the letters in 10 m units. E = −1968.47544 + 28.57(0.3430343u − 0.0677456481v), N = −172474.626 + 28.57(−0.0677456481u − 0.3430343v). Allow about 2 m, or 5 m for the short NB6 wall proxy. Prefix the code with `KA-NT`. Contacts run from the IVa roof to the IVa/IVb interface and IVb base.

| Code | Page · figure · wall | x | y contacts | u, v | Opening cm | Ash cm |
|---|---|---:|---|---|---:|---:|
| CD4 | [22 · 7 · 1](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-3-0022.pdf#page=30) | 1280 | 396, 430, 445 | 3.745, 3 | 10–20 | 29–39 |
| CD5 | [22 · 7 · 1](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-3-0022.pdf#page=30) | 590 | 867, 896, 909 | 4.819, 3 | 8–18 | 24–34 |
| CD6 | [22 · 7 · 1](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-3-0022.pdf#page=30) | 1710 | -, 790, 805 | 5.939, 3 | ≥10 | — |
| FG10 | [25 · 10 · 4](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-3-0022.pdf#page=33) | 510 | 757, 771, 783 | 9.798, 6 | 7–17 | 9–19 |
| FG11 | [25 · 10 · 4](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-3-0022.pdf#page=33) | 1500 | 971, 990, 1004 | 10.788, 6 | 9–19 | 14–24 |
| D5 | [26 · 11 · 6](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-3-0022.pdf#page=34) | 1420 | 326, 355, 369 | 5, 3.110 | 9–19 | 24–34 |
| C5 | [26 · 11 · 6](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-3-0022.pdf#page=34) | 1855 | 339, 362, 375 | 5, 2.675 | 8–18 | 18–28 |
| B5 | [26 · 11 · 6](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-3-0022.pdf#page=34) | 791 | 797, 818, 830 | 5, 1.999 | 7–17 | 16–26 |
| NB6 | [26 · 11 · 7](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-3-0022.pdf#page=34) | 1830 | 778, 808, 825 | 5.35, 1.4 | 12–22 | 25–35 |

## Kubotamaki 久保田牧, Kanoya

Kagoshima Prefectural Archaeological Center (2024), report 224. [Pages 23–25, Table 7 and photo 1](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=39) show Kōya pumice VIIc and ash VIIb interrupted by earthquake-related sand injection (噴砂) during deposition. [Page 75](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=91) identifies VIIa as redeposited Akahoya. Exclude VIIa. The ash interval adds only the two VIIb strips at one vertical, excluding intervening sand. For J8 this is (372 − 366) + (397 − 388) = 15 pixels, or 6–24 cm with four contacts. The 16 pixels of VIIc give 11–21 cm. The gross 70 cm entry, repeated in [report 232, Table 11](https://www.jomon-no-mori.jp/wp-content/uploads/2025/03/H46001-2-0232.pdf#page=39), includes sand. A separate 15–40 cm sand range cannot correct that total.

All 16 sections are partial because the reworked cap can hide loss at the top of VIIb. The preserved strips constrain local fallout only if injection displaced rather than duplicated the ash and the remaining bands have no local enrichment. Omit sand feeders, pits, repeated crossings, unclear contacts and sections ending within VII. In particular wall 2 crosses the northern group, wall 4 has discontinuous contacts, and part of wall 6 near h33 has a barely separable lower ash. Younger Ikeda pumice (Vb), Ono scoria (Vc), Satsuma pumice in X and the marker at neighbouring Tachizuka (XI) are separate occurrences. Mixed pit fills in these excavations, including [report 224, leaf 53](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=53) and [report 232](https://www.jomon-no-mori.jp/wp-content/uploads/2025/03/H46001-2-0232.pdf), supply no additional primary thickness.

[Report 232 (2025), p. 19, Fig. 4](https://www.jomon-no-mori.jp/wp-content/uploads/2025/03/H46001-2-0232.pdf#page=34) fixes X = −185600 at the bottom of row 8 and Y = −10400 at B/C. Use the wall insets and 10 m cell centres. Let i run from zero for A through 25 for Z, then 26 for a. E = −10420 + 10(i + 0.5), N = −185520 − 10(row − 0.5). Allow approximately 10 m, increasing to 15 m on bends. The abstract position for 203-414 (31°19′29″ N, 130°53′33″ E) locates the excavation as a whole. Prefix the case-sensitive cell with `KA-KBM-`. Contacts in order are the VIIb roof, sand roof and base, top of VIIc and base of VIIc.

| Cell | Page · figure · wall | x | y contacts | Opening cm | Net ash cm |
|---|---|---:|---|---:|---:|
| J8 | [27 · 2 · 1](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=43) | 680 | 366, 372, 388, 397, 413 | 11–21 | 6–24 |
| J9 | [27 · 2 · 1](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=43) | 1070 | 664, 672, 694, 708, 720 | 7–17 | 13–31 |
| J10 | [27 · 2 · 1](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=43) | 1830 | 658, 668, 689, 700, 716 | 11–21 | 12–30 |
| c28 | [30 · 5 · 3](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=46) | 516 | 417, 432, 446, 458, 473 | 10–20 | 18–36 |
| b27 | [30 · 5 · 3](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=46) | 1848 | 386, 401, 417, 427, 438 | 6–16 | 16–34 |
| b26 | [30 · 5 · 3](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=46) | 890 | 771, 783, 793, 803, 817 | 9–19 | 13–31 |
| b25 | [30 · 5 · 3](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=46) | 1860 | 758, 776, 788, 798, 816 | 13–23 | 19–37 |
| a24 | [30 · 5 · 3](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=46) | 1650 | 1153, 1164, 1177, 1188, 1208 | 15–25 | 13–31 |
| a22 | [31 · 6 · 3](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=47) | 1840 | 358, 376, 391, 403, 418 | 10–20 | 21–39 |
| Z21 | [31 · 6 · 3](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=47) | 760 | 759, 776, 789, 799, 812 | 8–18 | 18–36 |
| Y19 | [31 · 6 · 3](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=47) | 1800 | 1234, 1246, 1258, 1271, 1282 | 6–16 | 16–34 |
| X18 | [32 · 7 · 3](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=48) | 1430 | 364, 375, 392, 402, 416 | 9–19 | 12–30 |
| b24 | [35 · 10 · 5](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=51) | 578 | 695, 707, 718, 725, 740 | 10–20 | 10–28 |
| c24 | [35 · 10 · 5](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=51) | 1840 | 690, 699, 724, 734, 749 | 10–20 | 10–28 |
| f33 | [36 · 11 · 6](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=52) | 850 | 410, 417, 445, 453, 475 | 17–27 | 6–24 |
| g33 | [36 · 11 · 6](https://www.jomon-no-mori.jp/wp-content/uploads/2024/05/H46001-2-0224.pdf#page=52) | 1800 | 428, 439, 447, 453, 470 | 12–22 | 8–26 |

## 鳴野原 A, Kawanabe

The previously inaccessible [report 156 (2011), pp. 11–12, Fig. 4](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0156.pdf#page=20) shows IIIc near the top of wall 1 at T1 (approximately 130.418823° E, 31.420121° N, [Satsuma site P14-NHAT1](../sakurajima-satsuma/osumi.md)). At x 550, y 230–248, roughly 13–23 cm of pumice-bearing material lies above IV. IIIa and IIIb include humic or archaeological deposits and the limit with IIIb is uncertain. [Leaves 64–69](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0156.pdf#page=64) include Akahoya pumice in mixed fill M2. Retain the occurrence here. Neither the tentative IIIc identification nor its preservation establishes a dependable local primary thickness.
