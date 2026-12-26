# P14 at Uenohara and Tōji Taguchi A

## Earlier reconstruction before the [Nakao correction](nakao.md) · 26 December 2026

The [Uenohara survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/90f99598a9c0328b48850ee67721c5dcff86613b/eruptions/sakurajima-satsuma/results/angular-reach+regional-flanks/README.md) has 77 stations. Angular Reach with regional flanks gives a median-map bulk volume of **7.931 km³**, compared with [7.909 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e4827944417b22aa250871d175fcd3b98713c28c/eruptions/sakurajima-satsuma/results/angular-reach+regional-flanks/report.json) on the previous survey. [Three-scale map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/90f99598a9c0328b48850ee67721c5dcff86613b/eruptions/sakurajima-satsuma/results/angular-reach+regional-flanks/deposit.png) · [Holdout results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/90f99598a9c0328b48850ee67721c5dcff86613b/eruptions/sakurajima-satsuma/results/angular-reach+regional-flanks/report.json)

The median at Uenohara is 25.40 cm against a 12 cm minimum. F-6 has 2.53 cm on the map against 4 cm logged. With the F-6 correction and B-16 exclusion fixed, removing only E-7 changes the independent median integral from 7.929 to 7.933 km³ (two scrambles of 4,096 points). The 8 cm outline leaves four stations outside. The southern offshore bend has little direct control.

The tables give negative log loss by observation type and nominal 95% coverage for measurements. Lower loss is better. Coverage averages the individual fold percentages. Counts refer to held-out observations. A dash marks an unavailable score. The outer split uses distance. Added `GSJ-1A-18`. Removed `GSJ-1D-26`.

**Revised survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.054 (62) | 98.7% | 1.686 (6) | 0.209 (2) | 2.515 (7) |
| Quadrants | 1.046 (62) | 96.7% | 1.909 (6) | 0.516 (2) | 2.331 (7) |
| Outer distance band | 1.100 (17) | 100.0% | 0.309 (1) | — | 2.971 (2) |

**Previous survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.063 (62) | 98.6% | 1.782 (5) | 0.458 (3) | 2.485 (7) |
| Quadrants | 1.040 (62) | 96.7% | 1.925 (5) | 0.543 (3) | 2.353 (7) |
| Outer distance band | 1.119 (16) | 100.0% | 0.326 (1) | 0.478 (1) | 3.068 (2) |

The revised survey has 77 sites. It admits one measured exposure minimum, drops one insecure correlation and relocates one existing bed. The [earlier selection](selection.csv) and its replay retain the earlier decisions. The same excavations also provide independent evidence for [Kikai](../kikai-akahoya/README.md) and [Aira](../aira-osumi/PHASES.md). All lengths below are centimetres unless stated otherwise.

## Uenohara, E-7 south wall

[Kagoshima Prefectural Archaeological Center (1997), report 23](https://doi.org/10.24484/sitereports.22907), pp. 20–21 and Figs. 4–5, locates E-7 near the southern edge of area 1. Below dark brown soil 9, yellow ash 10 is Sz-S. The dashed excavation floor ends **within** the ash. The register had an occurrence at this site without a thickness. Use **at least 12 cm**, partial exposure, at `GSJ-1B-12`. GSJ 737 D44 and E44 give the registered site position (130.80173° E, 31.712545° N), a proxy for this wall.

To repeat the reading, render PDF page 22 using `pdftoppm -f 22 -l 22 -scale-to 2100 -singlefile -gray 22907.pdf | convert - -rotate 90 -crop 1600x518+260+674 +repage e7.png`. Coordinates start at the top left. Across x 334–340, the upper contact falls at y 351–354 and the excavation dashes at 376–378. Allow 21 clear pixels against 173 pixels per metre (bar x 1044–1216). Rounding 100 × 21 / 173 down gives 12. The appendix, pp. 68–69, Fig. 1, identifies P14 in sample 7 from a shorter exposure on this wall. It also lacks the base. Count this horizon once.

For **K-Ah**, the appendix column records the full 5b interval from fine ash through accretionary lapilli. Omit mixed 5a. At PDF page 71 rendered upright with `-scale-to 2180 -gray`, x 322–417, contacts lie at y 994–995 and 1150–1151. Ticks at y 586–587, 940–941 and 1296–1298 give 354–356 pixels per 50 cm. Allowing 154–158 pixels gives **21–23 cm** rounded outwards. This is one intact local marker.

## Reject the mixed horizon at Yamanokuchi Ipponmatsu

[Site report 51495](https://doi.org/10.24484/sitereports.51495), PDF pp. 25–26, qualifies the field label P14 in unit 24. The analytical description for B-16 reads *Sz-S？混層*. Another Sakurajima ash near A-Ito is possible. The authors recommend glass and orthopyroxene refractive indices. The test on B-18 concerns Ito in unit 25. Clasts in 23 do not establish an intact bed either. The thickness of this host provides no secure constraint on primary P14. Remove **GSJ-1D-26** (previously a 10 cm ceiling from W105) from both active inputs and the phase register. Liquefaction also compromises the K-Ah evidence here.

## Excavation means in Kagoshima

[Report 173 (2012)](https://doi.org/10.24484/sitereports.22656) gives site means. Retain the GSJ coordinates as excavation proxies. Use one record per marker at each locality.

| GSJ ID and table | P14 | K-Ah |
|---|---|---|
| 1A-16 宮ヶ原, p. 20, Table 2 | IX averages 40 between P13-bearing VIII and clay X where preserved | Vc averages 5. Omit the overlying 20 and 15. |
| 1A-21 野方前段 B, p. 168, Table 2 | VIII averages 24 between VII and IX | Vc averages 12. Omit the overlying 20 and 10. |
| 1A-24 柿木段, p. 206, Table 1 | VIIb lacks a numerical thickness | VIb averages 40 below 40 of secondary VIa. |

The 8 cm cultivated layer II at 1A-21 contains scattered An’ei pumice. Its full thickness would misrepresent P2.

## Tōji Taguchi A, Itsuki

[Kumamoto Board of Education (2002), report 206, 頭地田口Ａ遺跡](https://doi.org/10.24484/sitereports.15599), pp. 187–189, identifies separate beds by section and sample.

* **P14.** Move `GSJ-1F-02` to F-6 (Fig. 6). Log 4, sample 13 has 4 cm of ash between soils. Glass and orthopyroxene support Sz-S. Exclude 8 cm of soil. The general 5–15 cm description on p. 14 adds no second point.
* **Aira.** At the H-16 east wall, log 1, sample 6 gives 17 cm of coarse Ōsumi ash. Sample 5 gives 6 cm of fine ash tentatively described as fall associated with the Tsumaya current. Keep the two adjacent airfalls separate as AT1 and ambiguous `A-Tm_fall`. The latter assignment does not establish an AT2 current veneer. Exclude the 63 cm poorly sorted, charcoal-bearing Ito current deposit. No post-current fall is established. Together the two measured beds give one **23 cm minimum** on local fallout.
* **K-Ah.** Use the primary marker 3b. Exclude the redeposited 3a and mixed I-7 and H-8 evidence. The source does not isolate opening Unit A. Keep these markers in the phase register only.

| K-Ah section | Thickness | Evidence |
|---|---|---|
| H-16 | ≥17 | Log 1, 2 pumice + 15 fine ash to the cut |
| G-14 | 24 | Log 2, north wall, 2 + 22 beneath soil. The 10–30 on p. 15 describes the same grid locality. |
| G-16 | ≥20 | Log 3 lacks the base |
| F-6 | ≥7 | Log 4 lacks the top |
| B-6 | about 20 | p. 14, 3b only |
| D-3 | 18–21 | Fig. 5, panel 2, y 660–661 to 705–706 |
| D-7 | 18–21 | Fig. 5, panel 3, y 1137–1138 to 1181–1183 |
| A-7 | 17–19 | Fig. 5, panel 5, y 1949–1950 to 1991 |
| E-8 | ≥20 | Fig. 5, panel 8, y 1167 to 1216–1217. Grading on p. 15 limits the surviving exposure. |

For Fig. 5 render PDF page 22 upright at `-scale-to 2715`. Read 3b at x 690 in panels 2, 3 and 5, x 1450 in panel 8. Use the 2 m bar at x 1131–1593 with a tolerance of 456–464 pixels and round the bounds outward. Allow for line width. For E-8 allow another pixel of uncertainty on the short exposed span. The floor of 200 × 48 / 464 gives a 20 cm lower limit.

For positions use Fig. 6, printed p. 13, PDF page 23 at `-scale-to 2700`. From the labelled grid use easting = −16000 − (y − 1180)/6.12 and northing = −66900 − (x − 870)/6.12 in metres. Assume the historical Tokyo datum, Japan Plane Rectangular II (EPSG 30162), and transform easting and northing to WGS84 with PROJ, Tokyo to WGS 84 (108). These are 10 m grid proxies, generally cell centres, with G-14 on the north wall. Allow about 10–15 m under this datum assumption.

| Cell | Pixel x, y | Cell | Pixel x, y | Cell | Pixel x, y |
|---|---|---|---|---|---|
| B-6 | 795, 1472 | D-3 | 876, 1676 | D-7 | 941, 1378 |
| A-7 | 762, 1339 | E-8 | 1013, 1332 | F-6 | 1033, 1524 |
| H-16 | 1282, 953 | G-16 | 1224, 940 | G-14 | 1167, 1053 |

## Profile estimates in GSJ 737

The [GSJ release](https://www.gsj.jp/data/openfile/no0737/gsj_openfile_report_737.zip) includes a guide (§§2–3 and site notes) and the [workbook](../../sources/sakurajima-satsuma/gsj-737.xlsx). Match P14 in W to sites in D/E. When numerical text was unavailable the compilers read representative profiles. The revised references identify ruler estimates at 1A-03 and 1A-08, WebPlotDigitizer readings at 1A-01, 04, 06, 12, 18 and 1B-21, 22, 23, and trench 8 at 1B-04. The two means above complete the 13 reference refinements. Preserve the published ranges and ceilings. These are profile readings and carry no additional phase information.

| Source | SHA-256 |
|---|---|
| 22907 | `ec979be8735eca21caa598d9eb17822316d8eb47afe40493f66e694a72c12647` |
| 51495 | `8bd32e701c8b46a14768530751e063c4b54b6996798b9bdb36331fecf4ee050d` |
| 22656 | `79695e9958df7b8046690fab65e28ca68f4f619bb63100ec79277cbfdf1d0865` |
| 15599 | `2df795ea0f3e1058dde43ee85bae4b5a7ff5fef71a56dd50284832c53c92c32b` |
| GSJ 737 archive | `50e22f37a7e7620fab683ec354fd32bee043a2ee1f5015d951049947923efe13` |
| GSJ guide | `bc6d5648f712649913f302e3dd6ea62f76cac7a1393f3d94ace4f07df7a0b746` |
