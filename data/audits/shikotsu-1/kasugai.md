# Four southern Ishikari and Hidaka sections and two package identifications

[Survey](../../inputs/shikotsu-1-taiki-reported.csv) · [Section register](../../inputs/shikotsu-1-phases.csv) · [Source and input hashes](taiki-provenance.json) · [Preceding edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c9a11629cc3e0855c632070e1bdc6baacbb625e3/eruptions/shikotsu-1)

## Nitapporo · S091

[Okada (1973), pp. 363–365, Fig. 1 and Table 1](https://www.jstage.jst.go.jp/article/geosoc1893/79/5/79_5_363/_pdf/#page=3) brackets three beds as Spfa 1. The basal dark ash Sh 1 i-1 is 1 cm. The pinkish ash i-2 is 1–2 cm. White to brown pumice i-3 is 300–420 cm. The adjacent contacts give **302–423 cm** once for the package. The wavy ash layers and small faults at the exposure contribute uncertainty beyond this sum. The upper sandy loam Sh 3 is secondary. The 2–20 cm loam below i-1 precedes this fall. Spfa 2 and deeper beds are older. The author's 11–12 m around the locality includes the older falls and intervening loams. Do not carry that thickness into the Spfa1 register or apply it to nearby S093–095 without evidence identifying those faces.

The [original GIS range](localities.csv) is the only 300–420 cm reading, matches i-3 exactly and lies 2.5 km east of Hayakita station (141.81414° E, 42.76528° N). Fig. 1 puts the sampling locality east to northeast of Hayakita at roughly that distance by the 2 km bar. Retain the published position with 2 km allowance. The source key is absent. Treat this link as provisional and infer complete local preservation between the loams. The [earlier comparison](imai.md#further-search) considered C80-182, S041, S050 and S051. These have nearby positions but different thicknesses or minima. Do not add an independent Okada station. Test the original 300–420 as undifferentiated if the GSJ entry already includes ash or came from a different exposure.

## Kasugai's field sections

[Kasugai et al. (1980), pp. 4–9, Figs. 1–3 and Table 2](https://www.jstage.jst.go.jp/article/agcjchikyukagaku/34/1/34_KJ00005302981/_pdf/-char/ja#page=5) distinguish the upper Spfa1 pumice from Spfa2 below a thin humic loam. Follow the basal ties in Fig. 2. Exclude En-a, Yo.Ps-1 and older fall units, including the separate Hpfa at Toyosato. Fig. 1 numbers 36 localities. Fig. 2 has 17 sections. Table 2 reports a general maximum of 450 cm and sampling heights above the base. No station table of local Spfa1 widths or coordinates was found. Fig. 3 focuses on the mineral samples and uses a different scale. The same source also gives [five older Tōya records](../toya/hokkaido.md#five-aafa2-intervals).

Render the [numbered original](https://www.jstage.jst.go.jp/article/agcjchikyukagaku/34/1/34_KJ00005302981/_pdf/-char/ja#page=5) in Poppler with `pdftoppm -singlefile -f 5 -l 5 -scale-to 4080 -gray` and rotate clockwise 90°. Read from upper left of the resulting 4080 × 2884 raster. For close-ups crop 65 px either side of x, from y=340 through 1280. The 100 cm ruler spans y=919.5–1108 at x=3376. For separation d use floor(100(d−6)/194.5) through ceil(100(d+6)/182.5) cm, allowing 3 px per tick and bed edge. For a wavy cut start inside the remaining pumice and use the floor alone. Numerical intervals reflect drawing uncertainty. The print does not establish uniform lateral preservation.

| Column | x | Top to base y | Spfa1 cm | Decision |
|---|---:|---:|---:|---|
| 2 Shinkawa | 838 | 927–1135 | 103–118 | Possible S046 |
| 3 Shinkawa gravel pit | 993 | 935–1210.5 | 138–155 | Hold near S147 |
| 5 Horoka | 1147 | 687–972.5 | 143–160 | K80-05 |
| 16 Shin-ei | 1768 | 487–523 | ≥15 | Upper tie uncertain |
| 17 Hongō | 1927 | 460–507.5 | ≥21 | Clipped, possible S089 |
| 20 Ueno | 2083 | 461–694.5 | ≥116 | Possible C80-188 |
| 21 Karumai | 2237 | 540–837 | ≥149 | Possible Y96-KR |
| 22 Shikanuma pit | 2395 | 581–954 | ≥188 | Possible S056 |
| 23 Shikanuma railway | 2550 | 551–885.5 | ≥168 | K80-23 |
| 24 Ninomiya | 2707 | 669.5–1032.5 | 183–203 | K80-24 |
| 29 Shiomi | 2860 | 739–1004.5 | 133–149 | Possible S070 |
| 31 Monbetsu | 3017 | 844–995.5 | ≥74 | Possible IM60-31 |
| 32 Toyosato | 3179 | 858–1020.5 | ≥80 | K80-32 |

Columns 8, 10, 13 and 35 do not resolve Spfa1 in Fig. 2. Fig. 3 at 13 shows S1 with a scale break. The 380 annotation and sample heights do not unambiguously isolate the full thickness. Station 13 lies about 500 m west of Hayakita station close to S094. Fig. 3 at 21 adds the overlying Td succession to a mineral diagram. Its apparent full S1 thickness differs from the open reading. Fig. 3 at 32 starts inside S1 and 22 starts in S2. Keep the shorter exposed interval at 32 as a conservative minimum. At 14 and 15 the authors describe pumice directly under the flow on p. 8. The remaining map crosses have no further keyed width here.

## Site decisions

* **S046.** [Soya and Satoh (1980), Fig. 8, station 304](../../sources/shikotsu-1/chitose/chitose-west.png) gives 110 cm between two units labelled 40. Its [registered position](chitose.md) is 0.20 km from the 112 cm GSJ feature. Kasugai's Shinkawa 2 confirms similar pumice thickness above separate Spfa2 in this district. Retain 112 with a provisional package assignment. The two Shinkawa crosses in Fig. 1 cannot be matched individually to S046 and S147 by thickness alone. S147's 157 cm is close to the second reading and the geographic order is uncertain. Keep both GSJ sites once.
* **K80-05.** The eastern rail cut at Horoka has both contacts, immediately below the thin break under En-a. The nearby 350? at S097 (0.88 km) and 240 at S149 (1.19 km) differ from this bounded column. The 135 cm Kyōwa exposure C80-311 lies farther south.
* **K80-23.** Fig. 1 distinguishes the former railway cut from pit 22. The two successions differ also below Spfa1, including the thickness of Spfa2L and the peat below Mpfa3. The two locations are proxies within 0.8 km of the lone S056 minimum. Retain one additional open record, the smaller floor of the two at the railway. If S056 is the railway itself this may still duplicate one face. Withhold the pit pending an exact identification.
* **K80-24.** The source identifies the section 500 m west of Ninomiya school on p. 7. Both contacts lie against loam. S043 lies 0.43 km from the locality proxy but reports 305 cm. S011 has >400? at 2.2 km. Retain the independently bounded 183–203 cm provisionally. Shiomi 29 along the highway may revisit [HK-23](outcrops.md), with cover subsequently removed. Keep the latter minimum. The clipped tops in Hongō, Ueno, Karumai and Monbetsu cannot distinguish them from nearby sections.
* **K80-32.** The locality west of the former Toyosato station is separate from the northwestern Monbetsu section. S180 is 2.4 km west. The [Chitose 105](chitose.md) position is extrapolated inland by several km. A repeat of that face remains possible.

Use [GSI standard tiles](https://maps.gsi.go.jp/) as district proxies with about 3 km uncertainty. Join 256 px tiles from origin (a,b) at zoom z. Read (x,y) from upper left and convert by inverse Web Mercator. K80-05 uses the railway east of the 幌加 label. K80-24 uses the rise by 二宮, since the old school position was unresolved. K80-32 uses the coastal strip by 豊郷. The GSI AddressSearch query 豊郷駅 returns a district centroid inland. Reuse the [Tōya railway proxy](../toya/hokkaido.md#five-aafa2-intervals) at 23. No exact cut locations are implied.

| ID | z | a,b | x,y | °E, °N |
|---|---:|---|---|---|
| K80-05 | 14 | 14643,6024 | 712,312 | 141.806717, 42.920732 |
| K80-23 | 15 | 29297,12084 | 1260,632 | 141.920528, 42.630170 |
| K80-24 | 15 | 29302,12087 | 323,438 | 141.935248, 42.612043 |
| K80-32 | 14 | 14658,6052 | 582,248 | 142.125149, 42.472603 |

## Further checks · 1 January 2027 UTC

CiNii Research searches included 支笏 第1 テフラ 海底, Spfa-1 海底コア 海洋 テフラ, 支笏 軽石 新川 千歳, えりも火山砂, 汐見三区 テフラ and 支笏降下 軽石 日高. Followed the [prior borehole review](boreholes.md) and the Chitose and Nitapporo exposures back to the primary logs. [KH94-3 LM-8](https://doi.org/10.4116/jaqua.39.107) and the [Tottabetsu glacier](https://doi.org/10.4157/grj1984a.73.6_498) yielded no additional independent primary interval. The most useful next evidence would be an exposure key for the GSJ points. Omit the four K80 sections together to test independence and use only floors at 05 and 24 to test surface loss.
