# Satsuma and Akahoya in the road cuts of eastern Ōsumi

30 December 2026 · [Satsuma observations](../sources/sakurajima-satsuma/osumi.csv) · [Kikai observations](kikai-akahoya/futagozuka.csv) · [Source hashes](sakurajima-satsuma/excavation-reports.csv)

These are two eruptions. Seven Shimohara walls preserve both markers at the same vertical. Use the same plan position for each pair, with separate eruption IDs. Do not sum across walls, between eruptions or with the reference column. Position and preservation errors within a site may be shared.

## Which beds count

* [Shimohara 下原, report 198 (2019)](https://www.jomon-no-mori.jp/wp-content/uploads/2019/05/H46001-2-0198.pdf#page=34), Shibushi, Ariake, Isakida, Area 1. Fig. 3 and p. 27 name V as Akahoya and VIII as Sakurajima P14. See also the V discussion on p. 98. Read the scaled sections on pp. 20–21 and 25–26, Figs. 4–5 and 9–10. At 4T–9T and on the north cut, follow VIII below VII and above IX. The road and dating discussions on pp. 88 and 91 call VII Satsuma below VIb. Avoid transferring that numbering across the site. Leave out the ambiguous profiles in Figs. 6–8, material cut by pits and any open VIII floor. At 10T and on the south and west walls take V alone. On the south cut the lens thins out to the left. On the west wall V is the narrow band immediately below IV.
* [Yamanokuchi 山ノ口, report 188 (2017)](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0188.pdf#page=23), Shibushi. Page 12 identifies VI as Akahoya and IX as Satsuma, the latter occurring in patches. Figs. 4–5, pp. 13–14, show locally continuous IX bounded by VIII and X. Read only within those stretches. At E31 the thin bed continues to the left of the root. The IX in D30–32 approaches the line width allowance. The base in D39–37 is open. In that last cut take only the VI lens under V and over VII in Fig. 6, p. 15. Skip isolated fragments, VIb pockets and fills. GSJ 737 1A-18 W19 already records 12 cm at the separate D26–25 west wall. Leave it once and do not add the schematic Fig. 3 or displaced trench fragments.
* [Miyawaki 宮脇, report 28 (2020)](https://www.jomon-no-mori.jp/wp-content/uploads/2020/04/H46001-3-0028.pdf#page=26), Ōsaki, site 88. Page 15 `2 gives IX, 薩摩火山灰, 平均厚15cm. Use that **reported mean** once as P14-MIY88. The log continues from VIII through IX into Xa and describes stable IX above older disturbance. Check Figs. 4–6, excluding the mixed Xa′ and Xb′ zones. Use the abstract position, PDF p. 7, 31°27′00″ N 131°00′12″ E, a site proxy shared with the existing KA-MIY88 pair. No second Kikai entry.

For P14 infer the local marker is preserved where both contacts span the selected vertical. Soil incorporation, compaction or loss between patches could break that inference. No subunit widths follow. For Kikai the local ash alone cannot establish whether the opening pumice was present. Retain the range for the observed bed and a partial section. Only its lower endpoint constrains the whole if there was no enrichment. Keep the previous survey. No wall resolves a regional phase. Use `unknown` for phase attribution.

## Reproducing the intervals

Read one vertical away from labels, roots, modern cuts and broken contacts on each named wall. The entries below use PDF pages counted from one and pixels from zero, top left, x right and y down. Render with PyMuPDF at four pixels per point, 90° clockwise, grayscale. At x take the midpoint of each contact stroke (at least three of five adjacent columns at or below 158). Check each against its printed label. The 5 m bars span about 709 px at 1:80 in 198 and 567 px at 1:100 in 188. For span d and bar B use `floor(500(d−6)/(B+3))` to `ceil(500(d+6)/(B−3))` cm, allowing three pixels at either contact and three across the bar. These envelopes cover line placement only. A dash means no accepted reading.

| ID after KA- or P14- | PDF · wall | x | plan | Kikai y → cm | P14 y → cm |
|---|---|---:|---|---|---|
| SHM04 | 35 · 4T south | 1600 | 2790, 789 | 471.5–503.5 → 18–27 | 586–609 → 11–21 |
| SHM05 | 35 · 5T south | 940 | 2685, 792 | 989.5–1012 → 11–21 | 1080–1131 → 31–41 |
| SHM06 | 35 · 6T south | 1940 | 2557, 811 | 1119.5–1146 → 14–24 | 1190–1215.5 → 13–23 |
| SHM07 | 35 · 7T west | 1170 | 2536, 779 | 1767–1785 → 8–17 | 1835–1873 → 22–32 |
| SHM08 | 36 · 8T north | 730 | 2682, 1913 | 443.5–462 → 8–18 | 506.5–551.5 → 27–37 |
| SHM09 | 36 · 9T east | 750 | 2738, 1932 | 922–940.5 → 8–18 | 1002–1033.5 → 17–27 |
| SHM10 | 36 · 10T west and north | 1510 | 2431, 1944 | 455.5–478 → 11–21 | — |
| SHMN | 40 · V20–T18 north | 2480 | 2460, 840 | 377–392.5 → 6–16 | 453.5–489.5 → 21–30 |
| SHMS | 40 · Y16–Z19 south | 1870 | 2537, 1034 | 1407–1434.5 → 15–24 | — |
| SHMW | 41 · W–Y16 west | 2260 | 2710, 393 | 1795–1808.5 → 5–14 | — |
| YMD20 | 24 · D19–21 east | 2460 | 20.3, 0 | — | 566.5–596 → 20–32 |
| YMD27 | 24 · D28–27 west | 1540 | 27.1, 0 | — | 1188.5–1223 → 25–36 |
| YME20 | 25 · E19–20 west | 2460 | 19.6, 1 | — | 597.5–624 → 17–29 |
| YME31 | 25 · E31 south | 2600 | 31, 1 | — | 1146–1157.5 → 4–16 |
| YMD38 | 26 · D39–37 west | 1600 | 38, 0 | 1929.5–1950.5 → 13–24 | — |

## Plan locations

For SHM the plan pair is an approximate point (u,v) on the thick wall mark in that page’s inset. On PDF pages 35, 36, 40 and 41 the upper left corners of cells Q21, Q21, S21 and V20 are about (2398,275), (2398,1516), (2299,776) and (2505,290). For corner (x,y) of row r (A=1) and column c use row `r−0.5+(v−y)/45.36` and column `c+0.5−(u−x)/45.36`. The 10 m grid runs south and west with increasing letters and numbers. Use A at B51 as the cell proxy and check B at B52 (pp. 16–17, Fig. 2). Transform easting `6480+10(51−column)` and northing `−164030−10(row−2)` from Japan zone II (assume EPSG:6670) to WGS84. Allow about 10–20 m, including the choice of cell origin. Within a wall these positions are approximate.

The abstract on PDF p. 9 gives Area 1 as 31°30′26″ N 131°02′34″ E, about 3 km southwest. Area 2 also disagrees, while Area 3 is consistent with the grid. The grid puts U18 at the road junction and B51 along the construction line, consistent with Fig. 2 and the [GSI map](https://cyberjapandata.gsi.go.jp/xyz/std/16/56628/26716.png) and adjacent tiles. A Tokyo datum assumption displaces the alignment about 430 m to the northwest. Prefer the field control. The nearest earlier P14 and Kikai stations are over 2.7 and 3.2 km away respectively.

For YM the plan pair gives grid number and offset in letters from D (E=1). Use p. 10, the plan in Fig. 6 and the wall ticks. Treat the site proxy of GSJ 1A-18 (131.047777 E, 31.533333 N, abstract PDF p. 7) as D25.5. Advance 10 m per number from 25.5 at approximately 145° true, then 10 m per letter at 55°, WGS84 geodesics. These describe relative positions along a road cut. The stake origin is uncertain by order 150 m. D20 and E20 belong to separate parallel cuts in the inset with different local stratigraphy. The positions cannot resolve metre-scale gradients. For both excavations test removal and thinning to one observation per site.

## Search scope

Screened available text from 123 Kagoshima reports against the [prefectural index](https://www.jomon-no-mori.jp/bunkazai-center/list/) using 薩摩火山灰, 桜島薩摩, サツマ, Sz-S and P14 variants, then checked contacts, other falls and overlaps against GSJ 737 and the existing registers. OCR and missing plates limit coverage. Foundation reports 3, 6 and 18 at Tenjindan overlap prior work. Do not use cultivated surface thickness for P2. Report 39 at Komaki describes disrupted deposits. Prefectural report 141 gave no secure extra width. Revisit the uncorrelated VII sections with site-specific glass data. Only factual readings and interpretations are retained. The original illustrations remain at the publishers.
