# Shikotsu beds in the 1996 outcrop guide

The [revised survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/087d0e69beea28c2211b87bc95275f6eda10cbf6/data/inputs/shikotsu-1-outcrops-reported.csv) retains **306 sites**. Eleven anonymous GSJ entries now have field names. Five positions change. At Cape Ranpoge and Kyōgoku the 15 cm readings are measurements of the pumice **below** Spfl. Each supplies a minimum for the full eruption. The [fitting table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/087d0e69beea28c2211b87bc95275f6eda10cbf6/data/inputs/shikotsu-1-outcrops-fitting.csv) uses 15 cm at each and preserves its lower-limit field. The [phase table](../../inputs/shikotsu-1-phases.csv) has 317 rows at 309 sections, 246 complete and 63 partial.

[Field changes](outcrops.csv) · [New receipt](outcrops-provenance.json) · [Previous Chitose receipt](chitose-provenance.json) · [Earlier GSJ ledger](localities.csv) · [Other fall phases](PHASES.md)

## Finding the original sections

The [1996 inventory](https://quaternary.jp/links/books/inventory_of_quaternary_outcrops/) explains a run of 13 entries in the [GSJ LVI 2 point layer](../../sources/shikotsu-1/README.md). The GSJ file does not identify these authors individually. Each position from S060 to S072 reproduces the corresponding guide header to the printed second, in the same order, **including** the page with the misplaced illustration. The [change table](outcrops.csv) records the printed locality coordinates in degrees, minutes and seconds east and north. For S066 it gives the corrected source entry. GSJ supplies every numerical thickness. The logs supply bed assignments and context. Bibi S060 and Shuen S062 were previously identified. Keep the Bibi minimum and the disturbed Shuen occurrence only.

### One drawing on the wrong page

[小疇 尚, HK-16](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html#hk-16) describes the 200 m road cutting at Shimosahoro (下佐幌), elevation 169 m. The [section on p. 116](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p137_233.png) actually labels 日勝道路. Its 2 m profile of disturbed granite and Tarumai beds matches the Nisshō Road account on [p. 117, HK-17](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html#hk-17). The [two 7–8 m sections on p. 117](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p138_235.png) have a Shimosahoro caption and a legend identifying **5** as Spfa-1. Their ash-filled wedges below En-a match the HK-16 description. The [Shimosahoro map](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p137_232.png) and [mountain road map](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p138_234.png) stay with their respective texts.

Both captions are visible in the [publisher’s scan, leaves 137–138](https://quaternary.jp/books/Inventory_of_Quaternary_Outcrops_-Tephras_in_Japan-_JAQUA.pdf#page=137). The reversal predates the electronic transcription. The original JPEG streams (`/Im0`, before decoding) have SHA-256 digests `85473238b76727b87e9bb5c57d12abeb4f091bae52c873356436a88a3f605493` and `a7c9bf2ecd09846030b4c11331e40ab64c4641b1b06aee49fd8cb6f5c704a3df` respectively.

Move **S066** from 142°47′50″ E, 42°57′30″ N to the HK-16 site, about **12.5 km** northeast. Identify the logged pumice package with confidence. The author describes roughly 2 m wedge dimensions, which cannot by themselves measure airfall. Use the original compiler's 20–200 cm interval only as a conditional range on the local average.

[Hirakawa, WS-7-2, p. 28](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html#ws-7-2) shows a different [roughly 45 m profile](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p49_66.png) at Sakae, Memuro (**S061**). Here the displaced ash rises almost to En-a. Retain its own GSJ 20–200 cm interval. The two numerical ranges originate in GSJ, without corresponding bracket values in the guide. Both cuts expose the affected interval and the surrounding beds over multiple folds. Infer complete local coverage only if freezing redistributed the deposit within that reach, the sections represent the local surface and the compiler's range brackets its mean at comparable packing. A single wedge or pinched segment cannot support either endpoint. Loss or gain across the cut, unrepresentative sectioning or vertical mixing could invalidate both. Omit the pair together to remove that assumption. The discontinuous 0–20 cm at Shuen still supplies no lower contact through the pinch-outs or reliable bound on retained original fall.

### A steep face and a lost exposure

**S063.** [Okumura, WS-9-4, pp. 38–39](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html#ws-9-4) lists Raiun (来運), 144°38′50″ E, 43°51′ N. The text explicitly says the steep Loc. 1 was inaccessible for detailed logging. [Figure 2](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p59_86.png) belongs to the lost Loc. 2 south of Kawakami Bridge (川上橋). Figure 4 names the same face. The Spfa-1 bed at x 50–94, y 349–358 on the 339 × 747 px column, against about 227 px for 5 m, checks the GSJ 20 cm. Exclude younger KP I and the intervening soil.

Use the **Kawakami Bridge locality** in [Machida et al. (1987), Table 1, 3m](https://doi.org/10.4116/jaqua.26.2_129) as a proxy. [T025](../toya/localities.csv) gives 144°39.0′ E, 43°51.8′ N. Only the place is used. Its trace of older Tōya supplies no thickness here. In [Fig. 1](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p59_85.png) arrows 1 and 2 at about (181,281) and (244,87) point to sites north-northeast of one another. The proxy is 1.5 km north-northeast of Loc. 1 in the common historical frame. Moving from the old GIS point to the adopted proxy gives 1.76 km. Allow roughly 0.7 km for the locality and historical datum. The nearest other section, S213, is 9.3 km away.

### Pumice below flows

* **S071.** [Yamagata, HK-25, pp. 126–127](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html#hk-25) places [Fig. 3A](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p148_254.png) on the minor road north of the highway, at the western base of Cape Ranpoge. Only **A** exposes Spfa-1. The pumice lies below the current deposit with wood and pipes and above soil on older Kt-1. The coastal B log starts within the older Kuttara sequence.
* **S072.** [星住（宇野）リベカ, HK-26, p. 128](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html#hk-26) distinguishes [thin Spfa-1 from Spfl](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p149_256.png) beneath the younger Yōtei group. The roughly 1.5 m spacing below Yo-3 is unrelated to the pumice thickness.
* Both logs isolate the pre-flow bed, with no measured later ash. Follow the [earlier basal beds](PHASES.md#other-logs-and-offshore-checks). Retain the 15 cm from each GSJ record as a complete bed within a partial section. These are rounded source values. Graphic widths of about 16 px at 404 px per 5 m and 9 px at 211 px per 5 m give roughly 20 cm at each. The difference from 15 cm is about four and two pixels respectively. Prefer the compiler readings to precision inferred from a narrow patterned symbol. Neither section resolves named A, B or terminal F increments.

## Position checks

For historical map coordinates with independent controls, assume Tokyo datum. Use longitude then latitude with GDAL 3.10.3, `gdaltransform -s_srs EPSG:4301 -t_srs EPSG:4326`. The guide does not specify datum. Retain the literal GSJ coordinates elsewhere, with several hundred metres of possible offset. The GSI checks use [standard tiles](https://maps.gsi.go.jp/) and the [elevation service](https://cyberjapandata2.gsi.go.jp/general/dem/scripts/getelevation.php?lon=142.9156&lat=43.0303&outtype=JSON). Coordinates increase right and down in 256 px tiles from the stated upper-left tile. No observation comes from a contour.

| Section | Historical decimal °E, °N | Adopted °E, °N | GSI check |
|---|---|---|---|
| S063 | 144.65, 43.86333333 | 144.6459, 43.8658 | At z14 from 14774/5965, (255,263) is on the terrace south of 川上橋. The transformed Loc. 1 is near (223,479). |
| S066 | 142.91944444, 43.02777778 | 142.9156, 43.0303 | At z14 from 14695/6017, (319,359) is on the 七号 road west of 人舞. DEM 165.9 m versus 169 m printed. The former position gives 603.6 m. Nearest station S128 is 5.7 km away. |
| S067 | 143.13083333, 42.56888889 | 143.1270, 42.5714 | At z14 from 14705/6046, (222,222) follows the road above 拓進. The literal position lay 0.42 km away. |
| S069 | 141.82055556, 42.72833333 | 141.8168, 42.7308 | At z13 from 7322/3018, (287,128) lies north of the road bend east of the railway, as in HK-22. |

Allow about 0.5 km at S066, S067 and S069. The latter two [road and terrace logs](../toya/outcrops.md#two-terrace-sections) also yield Tōya observations. GSI elevations at their coordinates (206 and 34 m) differ from the printed 240 and 20 m. The roads and landform settings support area positions. These are not surveyed walls. S136 and S135 lie 0.19 and 0.60 km from S069, with markedly different values (520 and 800 cm). Keep the separately catalogued GSJ records given the named 350 cm log. Shared workings remain possible. Keep the 435 cm map candidate Y00-048 outside the survey.

### Cape Ranpoge registration

The [original numbered map](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p147_252.png) is 471 × 433 px. Use it for the missing location of A. The guide's only coordinates, 141°10′10″ E and 42°26′15″ N, fall offshore if read literally. In Tokyo datum they convert to 141.16576° E, 42.43999° N, at the point near B. Neither locates A. Inspect the road fork and arrow at x 205–300, y 215–300, and B at x 250–360, y 335–420.

Fit a similarity by least squares to the original image and the [GSI mosaic](https://maps.gsi.go.jp/#16/42.4454/141.1608/) at z16 from tile 58464/24216. Use four columns and five rows of tiles. The six controls pair (x,y) in the original with (X,Y) in the mosaic.

| Feature | x,y | X,Y |
|---|---|---|
| Cape benchmark | 333,394 | 596,985 |
| School | 372,165 | 698,403 |
| Highway junction | 247,281 | 373,699 |
| North end of branch | 253,237 | 402,596 |
| Road bend above river | 290,141 | 488,353 |
| Tomiura station | 170,356 | 198,887 |

Use X = 2.499004 x + 0.009917 y − 236.909 and Y = −0.009917 x + 2.499004 y + 1.013. The A arrow tip (251,265) becomes (393.0,660.8). Inverse Web Mercator gives **141.1608° E, 42.4454° N**, a 1.13 km move. The fitted residuals span 3–10 px. Independent checks at the northern junction (393,92) and river crossing approach (435,146) miss (750,228) and (825,398) by about 4 and 45 px. The larger offset is about 80 m. Allow 150 m including symbol width and road changes.

The closest [Yamagata map candidate](map-registration.csv) remains Y00-014 at about 1.53 km and 17 cm. Keep it out. Y00-011 and -012 now lie 3.39 and 2.62 km away, within the earlier 3.5 km screening radius. The two 12 cm marks form a separate western pair on that map. Retain that pair given the closer, more compatible 014 mark east of both. The map cannot exclude overlap completely.

## Other matched sections and limits

* [WS-16-1](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html#ws-16-1) and [HK-8](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html#hk-8) locate S064 and S065. The upper Onnenai 15 cm in prose is Aso-4. Retain the GSJ 20 and 10 cm for Spfa-1. As at S063 the bounded distal horizons establish no source split.
* HK-18 and HK-20 support S067 and S068. The 40 cm records concern a locally disturbed upper terrace succession and the port cliff respectively. The latter excludes the separate square on the Biraotori map. Use complete local beds as inferred from the inventory. HK-22 labels S069 explicitly as pumice fall in the left key above Kt-1 and below En-a. The right-hand name opposite Kt-1 cannot supply a second Spfa-1. [HK-23, p. 124](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html#hk-23) explicitly calls S070 pumice fall and reports removal of overlying beds. Retain its 120 cm minimum. S073 is 2.87 km away.
* Searches on 27 December 2026 used 支笏第1, 降下軽石, 下佐幌, 日勝道路, 川上橋, 蘭法華, Spfa-1 and Spfl in the [Japanese transcription](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html), field drawings, [GSJ rows](localities.csv) and English inventory. WS-6-1 shows disturbed ash, HK-1 refers to the Tonbetsu Plain in discussing Spfa-1, and WS-16-2 does not quantify an isolated bed in the clay. None provides a further transferable thickness. [Aoike et al.](https://www.palaeo-soc-japan.jp/publications/87%20Aoike%20et%20al.pdf), Table 3 and pp. 70–72 again confirm T11, with no new bed split. Retain the [lake, borehole and offshore decisions](PHASES.md#distal-ash-at-konan-and-in-the-sea-of-okhotsk). Original field notebooks or separate post-flow contacts would be needed to refine the unresolved assignments.

## Survey sensitivity · 27 December 2026

The published estimate shifts from 258.53 to 258.61 km³. The new S071 and S072 minima both enter at 15 cm. Their mapped values are 14.44 and 3.53 cm. Exploratory SPS estimates give 258.59 km³ with all records, 256.73 without this pair, 257.41 without the broad S061 and S066 ranges, and 256.87 without all five repositioned records. Geographic, quadrant and outer-band measured losses decrease from 1.195, 1.730 and 1.333 to 1.193, 1.728 and 1.330. Two observations move to minimum scoring.

See the [published holdouts](../../../eruptions/shikotsu-1/results/steered-phase-shapes/README.md). Lower log loss is better. Splits can change with the survey. For the local comparisons, omit the specified IDs from the current fitting data and refit Steered Phase Shapes. Use its native median with 1,440 angles, 385 radii and the segmented tail. Small numerical differences from the publication grid are expected.

## Karumai and Shoro

**Y96-KR, Karumai** · [Yamagata (1996), WS-16-3, p. 64](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html#ws-16-3) describes a terrace cliff observed in June 1987. The [column](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p85_136.png) explicitly keys the top unit as pumice fall. Its scalloped upper edge cuts the log. At x 295–320 the shortest visible Spfa 1 extends from y ≈385 to 485 above a soil and Kt-1. Use 200 cm for 223 px (y 679–902). Even with 4 px deducted from the bed and 2 added to the scale, 96 × 200 / 225 exceeds 85 cm. Round down to an **80 cm minimum**. Do not include Kt-1 or the older Spfa 6. Unknown upper loss, talus and poor exposure leave a partial section.

Match 42°39′48″ N, 141°54′ E to the locality of [Machida 6c](../Aso-4/occurrence-review/machida.md), within the last printed tenth of a minute. Use the S2 position at 141.896286° E, 42.665841° N as a terrace proxy with about 0.5 km allowance. S102 and S103 are 1.2 and 1.9 km away. The earlier 150+ cm C80-312 point lies about 2.7 km west with ±2 km registration uncertainty. Preserve the separate log, test omission, and seek a common road-cut identifier. The guide reports nearby sections at Genbu, Ninomiya and Toyoshiro without a second local width for this column.

**S059, Shōro** · [Machida, WS-6-1, p. 24](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/tephras_1996_ja.html#ws-6-1), [quarry map](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p45_58.png) and [terrace section](https://docs.ikgm.net/Tephras_in_Japan_1996_corrected/images/p45_59.png) match GSJ 59 after the one-degree latitude correction documented for 6g. Retain the GSJ 40–80 cm range. The undulating contact above Kt-8 and below Kc-Sr provides no secure split of distal ash sources. Do not add the younger Kc-Sr. Use the original GSJ position, allowing about half a kilometre for the historical datum.
