# Kagoshima excavation walls and site registers

The [source list](kanoya-sources.csv) identifies each Kagoshima Prefectural Archaeological Center report by number and SHA-256. PDF page numbers below count the cover. The local keys differ even within reports. Compare the labelled sections with the keys before following a contact. Bracket the vertically exposed ash, exclude independently identified humic caps and currents, and retain one reading per selected wall. There is no subdivision by eruptive pulse for the undifferentiated beds.

## Wall readings

Render in PyMuPDF to a long side of 2,376 pixels, greyscale. Keep report 132 upright (1,680 × 2,376), turn the other plates 90° clockwise (2,376 × 1,680). Count right and down from top left. The bar column gives its length in cm and endpoints in pixels. At each x use the difference d between the outer contacts of the specified unit. Divide the bar length times d by the pixel span. For the low end subtract 4 pixels from d and add 2 to the span. Reverse the adjustments for the high end. Use 6 and 4 pixels respectively for the coarser strokes of report 132. Round out to whole centimetres. These ranges cover reading error only.

|Section|Report, PDF, figure|Wall and unit|x|Contact y|Bar|cm|
|---|---|---|---:|---|---|---:|
|P14-NTAH10|128, 61, 13|H-10 VIa–d|450|1144, 1157, 1172, 1186, 1197|100 y1078–1158|59–74|
|P14-ICH4|130, 51, 10|2-2 C5–7 south VI|1060|348–365|200 x1872–2069|13–22|
|P14-NAK2|138, 24, 3|D4 north VI|1060|555–576|200 x1826–2096|12–19|
|P14-NAK4|138, 24, 3|I3 north VI|1040|1131–1164|200 x1826–2096|21–28|
|P14-NAK8|138, 25, 4|E11 north VI|730|803–818|200 x1742–2011|8–15|
|P14-WASH18|132, 37, 9|② D/E18 south VI|720|1903–1918|500 x1045–1453|10–26|
|P14-KTH1|132, 39, 11|H12 1T west VI|1240|1946–1973|250 x1263–1464|25–42|
|KA-OTSUBOBATA|135, 23, 8|C IIIb|354|1201–1209|500 x1597–2101|3–12|
|KA-KOZONO|135, 56, 32|A IIIb|435|249–259|400 x960–1366|5–14|

One additional wall uses the 2× PyMuPDF render of report 130 PDF p. 455 rotated clockwise (1,684 × 1,191). At locality 2 Fig. 4 on p. 431 expressly calls IIIb Akahoya. In Fig. 5 wall ① A1–3 NE at x=520, read y=224–240 above IVb, between the overturned patch and the root. The 5 m bar spans x=1039–1396. With the same 4 and 2 pixel allowances retain 16–29 cm. Cultivation reaches IIIb here (also PDF p. 469), so this is partial. Use the separate summary position for locality 2.

## Satsuma

Use [the Satsuma register](../../sources/sakurajima-satsuma/osumi.csv). Nitao (128, pp. 21, 26) preserves the entire sequence between V and VIIa at H-10. The minute-resolution site position needs about 2 km tolerance. PDF pp. 51 and 54 distinguish 仁田尾中 A/B (GSJ-1B-24). At Ichinohara locality 4 (130, pp. 26, 29) V and VII bracket VI. For the locality proxy correct the first latitude endpoint on PDF p. 9 from 30 to 31 degrees, consistent with Hioki, locality 2 and the other endpoint. Average 31°40′06″ and 31°39′59″ N and 130°19′42″ and 130°19′50″ E.

Nakao (138, pp. 4, 7–9) has discontinuous VI and levelling across the former ridge. Preserve three ranges, using only their lower limits for the survey, conditional on no local addition. Wall 4 is thicker than the general description of about 15 cm even in thick patches. The wall-specific VI using its own bar takes precedence. Test the three together. The 15 cm plateau description adds no independent station. GSJ-1B-28 from report 112 lies about 1.4 km north. From NW A1 at X −169120, Y −62560 m, use the inset and 20 m grid to offset east/south by 70/60, 50/160 and 210/80 m. Convert as Japan Plane II (EPSG 6670). Allow at least half a cell locally and several hundred metres for possible datum error.

In Kanoya (132, pp. 25–30), Washigasako VI forms a lens. Use its lower limit for the section. Kitaharanaka preserves a continuous VI between V and VII at the pick, clear of the cut around x=1150. Use the full interval. The abstract gives separate site positions under 12-240. The lower Utoue panels and the 5–10 cm comparison do not establish another intact bed. Keep the distinct Utoue of report 177 (12-485) separate. The below-ash mentions at Ishiki (132, PDF p. 23) and Hirataji (148, p. 4) have no paired contacts here. See also [the occurrence file](../sakurajima-satsuma/archive-sites.json).

## Akahoya

[Four beds](kanoya.csv) supplement the phase register. At Aburamen–Motodera (148, p. 8), take the approximate 40 cm of IIIb. The 20 cm of humic IIIa above and scattered Satsuma pumice below belong outside the reading. Local truncation mainly affects the higher soil. Treat the visible bed as complete at this site. At both Tanegashima sites the keys to Figs. 7 and 31 of report 135 assign the lower IIIb to primary deposition. Follow that unit on the walls, excluding secondary IIIa and any material in pits. Retain partial coverage because of possible erosion before redeposition. The schematic columns repeat the same geometry and are unsuitable for scaling. None of these observations separates Kōya fall pumice for the historical Unit A survey.

The [occurrence ledger](kanoya-occurrences.csv) includes disturbed remnants, mixed deposits and uncertain correlations. In report 132 unit III also contains Ikeda pumice locally. At locality 4 report 130 distinguishes the primary IIIc from the more extensive IIIb. The thickness of either entire III package would include unrelated sediment. Positions generally use the report synopsis with several hundred metres of datum and site uncertainty. Yamazaki Nomachi A uses Tokyo datum (EPSG 4301), 130°25′46″ E, 31°51′33″ N.

## Aira

The [Aira readings](../aira-osumi/tanegashima.csv) distinguish two Ōsumi fall pumice minima from two younger, undivided AT ash beds.

* **Kanoya.** The key in report 132 p. 25 puts Ōsumi pumice X below the Ito current IX. No lower contact is exposed. Use the clearest thickness down to the excavation edge at each site. Render upright to 1,415 × 2,000 pixels. Allow one extra pixel inside each edge of X and two extra at each end of the bar, then round down to 5 cm. At Washigasako, Fig. 11 upper ④ D-47 (PDF p. 39), x=925, IX/X at y=629–630, edge y=643, 5 m bar x=891–1233. This gives (643−630−2) × 500/346 = 15.9 cm, hence ≥15. At Kitaharanaka, Fig. 12 upper 7T south wall (PDF p. 40), x=216, IX/X at y=858–859, edge y=883–884, 2.5 m bar x=1070–1242. Use (883−859−2) × 250/176 = 31.25 cm, hence ≥30. The 5T and 8T exposures are shorter, 6T lacks an X label and the lower Utoue panels stop higher. Allow erosion by the current. Minima assume no local import or expansion. Use the same site positions as for Satsuma, although the walls differ.
* **Tanegashima.** Read the Japanese cm labels in the chapter keys of report 135, Figs. 7 and 31. Both show relatively intact X between IX and XIa, with 8 cm at Ōtsubobata locality 1 and 4 cm at Kozono. These are local bed measurements despite losses elsewhere. At Ōtsubobata, exclude mixed XId and Tane IV. Sample 2 from X on the south wall (pp. 83–84) has bubble glass at n 1.498–1.500 and orthopyroxene γ 1.730–1.735, supporting the identification. No individual sampling point is tied to the thickness. At Kozono, Fig. 32 B and C retain X despite disturbance elsewhere. The warning about poor preservation concerns Tane IV. No local composition or pulse assignment is assumed.
* **Positions.** Report 135 PDF p. 7 repeats an impossible mainland position. Follow note 5 on PDF p. 9 and convert Japan Plane II JGD2000 (EPSG 2444) to WGS84. Use interior grid proxies X/Y in metres, −280310/−6290 (Fig. 9) and −280190/−6180 (Fig. 34). The sites are about 163 m apart. Allow tens of metres within each excavation and test them together. GSJ 1C-09 cites the first excavation for another eruption using a position about 830 m SW. G022 is about 2 km west.
* **Mentions.** Report 135 pp. 8, 10 refers to Yokomine C (compare G019) and Tateki between AT and Tane IV. Report 132 Fig. 8 correlates Enokizaki A VIIIc, Nakano-nishi XII and Negihara XI. Report 128 PDF pp. 51, 56 mentions Maeyama and identifies Ito current IX at Nitao. Reports 133, 134, 137, 138, 148 and 187 also refer to shirasu or current deposits without isolating further measured airfall. See [the Aira occurrences](../aira-osumi/archive-excavations.json) for the mixed and tentative records.
