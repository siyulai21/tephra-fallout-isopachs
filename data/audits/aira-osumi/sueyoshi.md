# Ōsumi fall in Sueyoshi and Aira-Tn in western Honshu

[Station readings](sueyoshi.csv) · [Phase register](../../inputs/aira-osumi-phases.csv) · [Survey](../../inputs/aira-osumi-iyo-reported.csv) · [Receipt](iyo-provenance.json) · [Previous field review](hakoi.md) · 30 December 2026 UTC

The 30 new sections supply **20 opening-fall constraints and 10 distal beds**. The [prior edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/bc668d4cfdefa149d81eab314831263e3f8a2b1a/data/audits/aira-osumi) had 280 survey locations. Eighteen positive AT1 readings add whole-event minima, and two provisional AT1 ceilings stay in the phase register alone. The ten distal records contribute three measurements, five intervals and two conditional ceilings. This gives **308 survey locations** with 90 measurements, 27 ranges, 180 minima and 11 ceilings. The 362 phase rows cover **330 sections**, 117 complete and 213 partial. The station sheet follows the existing opening-vent convention. The three analysis files use the [Ito origin](../vent-locations.md#aira).

## Reading the Sueyoshi field map

[Original figure crop](sueyoshi-original.png) · [Numbered field map](sueyoshi-map.png) · [All 20 enlarged readings](sueyoshi-cards.png) · [Full report at Fig. 48](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_15090_1994_D.pdf#page=82)

Saito, Sato & Yokoyama (1994), *Geology of the Sueyoshi district*, Geological Survey of Japan 15-090, pp. 73–75, §IV.4.1, describe a rhyolitic fall, commonly coarsening upwards, beneath the Ito pyroclastic flow. Fig. 48 plots individual Ōsumi thicknesses in metres. No station table was found in the report or on the [sheet page](https://www.gsj.jp/Map/JP/docs/5man_doc/15/15_090.htm). Distinguish the solid circular stations from the two town squares, regularly spaced bedrock stipple, river arrows and boundaries. Fig. 49 concerns the current deposit. The 7 cm value on p. 74 is a maximum clast diameter.

Read each dot once. Multiply metres by 100. Ten plain labels give local AT1 thicknesses at their printed precision. Eight trailing plus signs indicate minima. The report does not supply a sign key. The marks following 5 and 6 are separate horizontal strokes in the same position as the plus signs, with no vertical stroke or link to the dot. Interpret them tentatively as upper limits on the **opening bed alone**. Omit 15 and 19 together if the minus convention is rejected. Every SY94 section is partial because the map isolates AT1. No point partitions AT2, AT3 or AT4. The authors distinguish fresh drapes beneath Ito from discoloured remnants in the hills and describe some downslope movement on steep ground. The map gives no contact or slope flags by station.

The numbers below are ours, ordered north to south on the image. Coordinates are source pixels from the upper left of the original crop, increasing right and down. The final column gives the closest earlier station and WGS84 geodesic distance in metres. Full geographic coordinates accompany each row in the station sheet.

| SY94 | x, y | Printed m | AT1 cm | Closest earlier site, m |
|---|---|---|---|---|
| 01 | 1284, 156 | 2.6 | 260 | R030, 4,123 |
| 02 | 433, 299 | 2.5 | 250 | KPM-TAKA, 4,312 |
| 03 | 468, 306 | 2.5 | 250 | KPM-TAKA, 3,739 |
| 04 | 484, 457 | 1.5+ | ≥150 | KPM-TAKA, 3,420 |
| 05 | 1115, 541 | 2.8 | 280 | R031, 4,569 |
| 06 | 731, 543 | 1 | 100 | KPM-TAKA, 2,633 |
| 07 | 883, 622 | 1.3+ | ≥130 | G015, 3,891 |
| 08 | 1413, 625 | 1+ | ≥100 | R031, 532 |
| 09 | 638, 695 | 2+ | ≥200 | G015, 2,043 |
| 10 | 1472, 743 | 2 | 200 | R031, 2,360 |
| 11 | 1456, 799 | 2 | 200 | R031, 3,002 |
| 12 | 624, 949 | 4.5 | 450 | G015, 2,929 |
| 13 | 911, 957 | 2+ | ≥200 | G015, 4,145 |
| 14 | 1353, 966 | 3 | 300 | G037, 407 |
| 15 | 362, 973 | 5− | ≤500 | K83-19, 975 |
| 16 | 1451, 996 | 2 | 200 | G037, 1,693 |
| 17 | 970, 1069 | 2.5+ | ≥250 | G001, 6,059 |
| 18 | 870, 1076 | 2+ | ≥200 | G001, 5,192 |
| 19 | 674, 1149 | 6− | ≤600 | G032, 3,536 |
| 20 | 1376, 1167 | 2.5+ | ≥250 | SH65-KIT, 2,897 |

**Registration.** Render PDF page 82 with Poppler `pdftoppm -f 82 -l 82 -scale-to 2420 -singlefile -gray` and retain 1540 × 1275 px at offset (417,260) on the displayed page. Page 1 and the [district sheet](https://www.gsj.jp/data/50KGM/JPG/GSJ_MAP_G050_15090_1994_200dpi.jpg) give 131°00′–131°15′ E and 31°30′–31°40′ N. Match that extent to the map frame, with NW, NE, SW, SE corners at (32,24), (1491,33), (26,1164), (1480,1172). For east and south fractions a, b solve

```
(x,y) = (32,24) + a (1459,9) + b (−6,1140) + ab (−5,−1)
longitude = 131 + a/4       latitude = 31 + (4 − b)/6
```

Iterate the linear solve four times, subtracting the current cross term at each step from an initial zero. Assume the historic Tokyo datum and transform EPSG:4301 to 4326 with PROJ, Tokyo to WGS 84 (108), in longitude, latitude order. Point 07 gives (131.146615, 31.579967) before conversion and (131.144260, 31.583470) after. The datum assumption alone shifts it 448 m. Decimal places preserve the calculation.

The four fitted corners close by construction. The independent 5 km bar from (42,1203) to (346,1205) gives 4.97 km. The Sueyoshi square (162,135) lands at 131.020036 E, 31.654048 N, 96 m from the current [Soo city centre](https://maps.gsi.go.jp/#15/31.653610/131.019165/). Matsuyama (284,662) lands at 131.041492 E, 31.577110 N. A typical 10 px symbol spans about 160 m. Allow several hundred metres for cartographic generalization, symbol placement and the common frame, with an additional roughly 450 m common shift if the datum inference fails.

**Crosswalk.** Compare the new dots with [earlier GSJ, museum and Kobayashi observations](README.md). Pairs 02/03 and 10/11 have identical values but distinct dots 581 and 944 m apart. The p. 73 notes on pre-Ōsumi deposits provide independent context. At 久保, 500 m west of the settlement at 245 m elevation, about 2–5 m of Ōsumi covers more than 3 m of older material. A point 500 m west of the modern [Kubo label](https://maps.gsi.go.jp/#14/31.630802/131.081314/) is within about 360 m of 03. At [Hirono](https://maps.gsi.go.jp/#14/31.567713/131.245251/), about 160 m from 10, roughly 2 m of Ōsumi covers 1.2 m of weathered older white pumice. Neither prose account establishes another face. Retain the individual map readings and preserve the broader Kubo range here.

The closest approaches to earlier data are 08/R031 (≥100 versus 180 cm), 14/G037 (300 versus 230 cm) and 15/K83-19 (≤500 versus 370 cm). No common field identifier or unequivocal station tie was found. The first two offsets are comparable to the registration allowance. Omit 08 and 14 together to test possible reuse. Omit all SY94 rows together to test shared placement, slope and sign assumptions.

## Ten undivided distal AT beds

[Kyoto original map](kyoto-gsj-original.png) · [Numbered map](kyoto-gsj-map.png) · [Imaishi log](kyoto-gsj-log.png) · [Map and contact enlargements](kyoto-gsj-cards.png)

Imoto, Shimizu, Musashino & Ishida (1989), *Geology of the Kyoto-Seihokubu district*, GSJ 11-027, [Fig. 23, p. 46](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_11027_1989_D.pdf#page=53), locate the urban sites. The authors give the bed widths in the adjacent field descriptions, except for the scaled Imaishi log. Use one local layer per site. Unknown phase contributions remain undivided. Infer complete retained beds where authors describe both enclosing strata or an isolated bed with a width. The two local maxima are partial and bound preserved ash only if the measured lens retains the original local fall. With net loss, discard those ceilings. Water sorting, talus movement, compaction and lateral variability could also change the other widths.

| AT-GSJ | Location and evidence | Adopted cm |
|---|---|---|
| KAG | [pp. 48–49](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_11027_1989_D.pdf#page=55), right bank of Tenjin River, Kinugasa Kagamiishi. Poorly sorted airfall 1.5 m above base of 4 m angular gravel. Glass index 1.499–1.501. Separate younger K-Ah has a similar width. | ≤30 |
| MIB · 04 | p. 49, former Mibu tram depot. Maximum in clay lens within gravel at 3 m depth. Glass index 1.499–1.501. Exclude the 20 cm K-Ah lens nearby on p. 51. | ≤15 |
| MAR · 02 | p. 49, archaeological boring at NW corner of Marutamachi–Shichihonmatsu. Graded bed, coarse 4 cm plus fine 8 cm. Glass index 1.499–1.501. Exclude the overlying 70 cm of ashy mud. | 12 |
| DAI · 01 | p. 49, Daishōgun roadworks, about 1 m down. Sorted ash between gravels. Assume settling through water, with later redistribution possible. | ≈15 |
| SHI · 03 | pp. 49–50, Shimadzu factory SW of Nishioji–Oike. Lower portion of 1 m mud beneath 50 cm each of fill and gravel. Glass index 1.498–1.505, mode near 1.500. | 5–20 |
| IMA | [pp. 53–54, Fig. 28](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_11027_1989_D.pdf#page=61), terrace west of Imaishi. Former Hozu ash in gravel about 5 m down. Probable AT, bubble-wall glass 1.499–1.501. | 15–22 |
| SOG | p. 53, Kyoto Gakuen University gate cut, Sogadani right bank. AT beneath 10 cm interbedded white clay and fine sand, above 2 m gravel. Water-laid succession dips 3–5° west. | 15–20 |
| KOS | [pp. 58, 60–62](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_11027_1989_D.pdf#page=65), Fig. 33 site 06, Tables 8–10, 871228-06. Southern Koshihata valley wall. Heavy minerals and Curie temperatures support AT. Authors infer windfall from lack of sorting under fluvial gravel. | ≈15 |
| TAT | [Kurimoto, Matsuura & Yoshikawa (1993), GSJ 11-025](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_11025_1993_D.pdf), pp. 73–74, Fig. 49, Table 6. Tatsumi talus in Sasayama. Glass-rich yellowish white layer. ICP major and trace composition agrees with marine and terrestrial AT. | 25–30 |
| ZEN | [Wakita et al. (2013), GSJ 11-040](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_11040_2013_D.pdf), p. 75, after Ogura (1995), 第四紀 27. Zenjōji, Ujitawara, talus equivalent to the low terrace. This is a reported field interval in a secondary source. The original Ogura paper remains unverified. | 5–12 |

**Imaishi reading.** Render NW Kyoto PDF page 61 with the same Poppler settings at 3300 px long side and crop 650 × 1211 at (1260,714). At x 285, the labelled bed lies between y 424 and 437. The scale at x 69 runs from y 787 to 1137 for 500 cm. Thus 13 × 500/350 = 18.57 cm. One pixel either way on each edge gives 11 × 500/352 to 15 × 500/348 = 15.63–21.56 cm. Round outwards. The upper contact is (424 − 83) × 5/350 = 4.87 m below the drawn surface, consistent with the text. This range measures figure reading uncertainty only. Omit IMA if schematic exaggeration or the tentative tie is a concern.

**Urban registration.** Render page 53 at 2200 px long side. The map crop starts at (220,100) and spans 1700 × 1320 px. Use full-page coordinates on the cards. The circled crosses at (1174,959), (1312,1012), (1186,1192) and (1385,1296) correspond to DAI, MAR, SHI and MIB in that order. The V symbol above MIB denotes K-Ah. Use the intersection of 135°45′ E and 35° N near (1420,1312), the 308 px bar for 2 km and small corrections for the tilt of the printed grid. For u = x − 1420 and v = 1312 − y, take E = (u + 0.008v)/154 and N = (v − 0.004u)/154 in kilometres. Convert to (135.75 + E/91.28, 35 + N/110.94), then transform Tokyo to WGS84 as above. The GSI district points 大将軍東鷹司町, 西ノ京桑原町 and 壬生坊城町 are within 180, 295 and 164 m of DAI, SHI and MIB respectively. Allow about 500 m. All ten sites lie at least 3.34 km from earlier positions. The four urban borings and cuts share registration uncertainty.

**Locality proxies.** For the remaining six sites use the first point returned by [GSI address search](https://msearch.gsi.go.jp/address-search/AddressSearch?q=京都市北区衣笠鏡石町). Textual district and landmark descriptions constrain these locations more reliably than reading the crowded northern Kyoto symbols. These are geographic proxies, with order 1 km uncertainty, potentially larger for dispersed villages. The search strings in station order are KAG 京都市北区衣笠鏡石町, IMA 亀岡市保津町今石, SOG 亀岡市曽我部町南条大谷, KOS 京都市右京区嵯峨越畑南之町 (returned 南ノ町), TAT 兵庫県丹波篠山市今田町辰巳 and ZEN 京都府綴喜郡宇治田原町禅定寺.

## Other material checked

CiNii searches included 大隅降下軽石 層厚, 垂水 火砕流 姶良, 入戸 火砕流 降下火山灰, 姶良Tn火山灰 段丘, ボーリング, 遺跡 and 湿原. Korean and English searches included 아이라 화산재 울릉분지 and Aira-Tn tephra core thickness. OpenAlex rate-limited requests. The accessible results yielded no additional directly measured split AT2, AT3 or AT4 constraints. Do not transfer the thickness of a pyroclastic current to airborne ash or partition undifferentiated fallout by grain size.

The Tonoda fault section (11-027, p. 65, Fig. 39) lacks a reliable independent bed width. Other Sasayama terrace descriptions lack a clear independent station tie. The SE Kyoto occurrences at Ōishi and Ishiyama give no transferable widths. In [11-064](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_11064_2001_D.pdf), p. 90, the 7.5–7.2 m Daifuku interval lacks a secure AT correlation. A hammer in [11-081](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_11081_2004_D.pdf), Fig. 8.2, supplies no calibrated width. [15-060](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_15060_1991_D.pdf) reports clast dimensions, and [15-100](https://www.gsj.jp/data/50KGM/PDF/GSJ_MAP_G050_15100_2005_D.pdf) gives no additional individually located metre-scale Ōsumi reading verified here.

## Influence of the opening fall

At the [published settings](../../../eruptions/aira-osumi/README.md), Single grows from 281.75 to 309.87 km³, including 95.32 to 114.31 km³ in the tail. Its farthest 4 cm vertex moves from about 1,180 km at 65° to 1,226 km at 68° clockwise from north. Joint changes little (289.07 to 289.31 km³, 4 cm reach 1,101 to 1,107 km). It can place local AT1 evidence in the opening component. The distant combined ash cannot separate AT3 from AT4. Even after the additions about 73% of mapped AT4 volume lies beyond its join.

| Diagnostic omission | Single km³ | Joint km³ |
|---|---:|---:|
| The 20 Sueyoshi marks | 280.93 | 288.63 |
| Just SY94-08 and 14 | 309.51 | 289.02 |
| The ten distal sections | 309.31 | 289.78 |

The shared treatment of the map sheet matters more than the two nearest candidate pairs. Measured block mean absolute log error declines from 0.890 to 0.829 for Single and 0.848 to 0.822 for Joint. Outer-quarter errors rise from 0.526 to 0.567 and 0.522 to 0.560. The test population changes. On the 58 common measured sections in the updated outer split, Single moves from 0.571 to 0.567. The longer offshore reach remains uncertain.

## Reuse

Figures here were created by editing Saito, Sato & Yokoyama (1994) Fig. 48 and Imoto et al. (1989) Figs. 23 and 28, Geological Survey of Japan, AIST, from the report URLs above. The monochrome originals are crops. The numbered plates and reading cards add rings, labels, contact marks, enlargement and our interpretations. GSJ did not produce these annotations. [GSJ download guidance](https://www.gsj.jp/Map/JP/download.html) · [GSJ terms, §1 and §7(c)](https://www.gsj.jp/en/license/index.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only GSJ figure extracts are reproduced. GSI maps are linked for place checks. Source and figure checksums are in the receipt.
