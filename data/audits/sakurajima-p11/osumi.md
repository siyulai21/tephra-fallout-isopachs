# Sueyoshi pumice on the Ōsumi Peninsula

## Kuyōoka, Odoriba and Yanagisako

The [register](../../inputs/sakurajima-p11-phases.csv) now has 175 rows at 167 sections (81 complete, 86 partial) and 164 survey positions. [Report 71, pp. 14–17](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0071.pdf#page=35) and [pp. 146–149](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0071.pdf#page=174) distinguish the P11 yellow-brown pumice VIb from pumice-bearing soil VIa above and VII below. Take one vertical per distinct 10 m grid cell on the lengthwise walls. Avoid cuts, displaced chips and duplicate transverse views, including Fig. 9. No internal division like that at [Kiriki](kiriki.md) is visible.

* **Kuyōoka 九養岡**. The bed breaks into lenses at the VIa–VII boundary. Measure the retained band only where both contacts are traceable. A surviving lens supplies a floor conditional on negligible concentration. The [archive](archive-sites.json) keeps D4, D8, D9 and D13 separately.
* **Odoriba 踊場**. Fig. 4 shows two laterally extensive stretches in F4 and F5 separated by a pinch near the grid boundary. Both have ordered soil contacts. Page 149 confirms good preservation of the Jōmon sequence despite stripping higher up. Use the measured intervals here, and test loss by taking only the lower endpoints. In Figs. 5–6 take minima on the discrete basal patches. The second view of F10 supplies the pick clear of the roots. F11 has no independent width.
* **Yanagisako 柳迫**. [Report 227, pp. 10–11, Table 2 and photo 4](https://www.jomon-no-mori.jp/wp-content/uploads/2025/03/H46001-2-0227.pdf#page=19) shows two consecutive soils containing P11 at K/J-11. IX and X each span 20 cm. The entire 40 cm host bounds retained fallout from above if all the pumice remains in these soils. No separate bed or subphase is specified. Tree throw locally disturbed higher Akahoya and parts of the site were stripped. Omit this ceiling if loss extends to IX–X. Use the [corrected longitude](../Sakurajima-historical/bunmei/kagoshima.md#positions-and-duplication) of KA-YANA.

Render report 71 with PyMuPDF in grayscale at 2376 px on the long edge with rotation reset, then rotate 90° clockwise. Count right and down from the upper left. Read the centres of the contact strokes below grey 160. Each 5 m scale spans about 475 px at Kuyōoka and 500 px at Odoriba. For width d and bar B round 500(d−4)/(B+2) down and 500(d+4)/(B−2) up to centimetres, allowing two pixels per contact and two on the scale. This covers digitization only.

| ID | PDF leaf / figure | x | Top–base, px | Band, cm | Survey, cm |
|---|---|---:|---|---:|---:|
| P11-KYOD5 | 35 / 6 | 1480 | 1093–1109 | 12–22 | ≥12 |
| P11-KYOD6 | 35 / 6 | 555 | 1382–1393 | 7–16 | ≥7 |
| P11-KYOD7 | 35 / 6 | 1730 | 1387.5–1403.5 | 12–22 | ≥12 |
| P11-KYOD10 | 36 / 7 | 1187 | 707.5–726 | 15–24 | ≥15 |
| P11-KYOD11 | 36 / 7 | 1980 | 719–732 | 9–18 | ≥9 |
| P11-KYOD12 | 36 / 7 | 855 | 1062.5–1077.5 | 11–21 | ≥11 |
| P11-KYOD14 | 37 / 8 | 868 | 527–539.5 | 8–18 | ≥8 |
| P11-KYOD15 | 37 / 8 | 1790 | 446–461.5 | 12–21 | ≥12 |
| P11-KYOD16 | 37 / 8 | 741 | 875.5–890 | 11–20 | ≥11 |
| P11-KYOD17 | 37 / 8 | 1960 | 886–905.5 | 16–25 | ≥16 |
| P11-ODOF4 | 174 / 4 | 1130 | 1186.5–1199.5 | 8–18 | interval |
| P11-ODOF5 | 174 / 4 | 1535 | 1194.5–1214 | 15–24 | interval |
| P11-ODOF6 | 175 / 5 | 1140 | 558.5–577.5 | 14–24 | ≥14 |
| P11-ODOF7 | 175 / 5 | 1490 | 543.5–559.5 | 11–21 | ≥11 |
| P11-ODOF8 | 175 / 5 | 1070 | 1244.5–1262.5 | 13–23 | ≥13 |
| P11-ODOF9 | 176 / 6 | 1230 | 455.5–472.5 | 12–22 | ≥12 |
| P11-ODOF10 | 176 / 6 | 822 | 1216–1231 | 10–20 | ≥10 |

Use the pre-2002 fieldwork as the basis for assuming Tokyo datum (EPSG 4301) at the three report 71 sites. Apply these approximate offsets to the transformed site positions. Allow common shifts of several hundred metres, test each cluster as a unit and avoid treating adjacent sections as independent spatial replicates.

* [Kuyōoka](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0071.pdf#page=17), 130°56′18″ E, 31°41′39″ N, gives D12 at 130.93599345, 31.69765343. From Fig. 4 increase grid numbers towards 312°, stepping −7.43145 m east and +6.69131 m north. Divide by 94,900 and 110,900 m per degree respectively.
* [Odoriba](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0071.pdf#page=166), 130°56′29″ E, 31°41′20″ N, gives F8 at 130.93904886, 31.69237630. Step 10 m north with each grid number per the Fig. 5 inset.
* [Takashino](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0071.pdf#page=287), p. 252, Fig. 3, records VIb beside J14. Use the P3-TKSJ14 position. Figs. 4–5 do not isolate a scaled VIb.

## Jōzuka and Inamura excavations

[Report 153-1, p. 27](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0153-1.pdf#page=44) separates blocky yellow P11 pumice (VIb) from sparse pumice in VIa. Use a single vertical in each selected grid section where a coherent lens rests on VII or VIIa. Treat even broad remnants as partial given the stripping, overturned soils and local roots. Keep the visible range and fit its lower endpoint conditional on no concentration. Avoid disturbed contacts and omit mixed, detached or overturned patches.

* [Jōzuka, pp. 52–54](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0153-1.pdf#page=69). Fig. 24 panel 1 spans B8–10. Take one lens left of the modern disturbance. B15 and B16 are separate picks in panel 2. Fig. 25 panels 3–7 include the E6–8, E10–11 and E13–14 profiles. Use the southeast wall once for E14. In Fig. 26 the B–D profile supplies C12 and D12. Use the upper VIb between Vb and VIIa in E12, and the F–G panel for the G12 stretch. The [archive](archive-sites.json) records F12 at the excavation limit and the overturned deposits from Figs. 12–13 separately.
* [Inamura, pp. 1–3](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0153-4.pdf#page=4). Fig. 3 gives distinct lenses at trench 10 east and trench 12 west. Take the latter left of the downcut. Keep the isolated pieces in trench 11 and admixed grains in trench 7 (Fig. 2, patches a and b) as occurrences only.

The [abstract](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0153-1.pdf#page=11) gives separate site positions for this shared 10 m grid. Use modern coordinates 130.958333, 31.611111 for B15–16 at Jōzuka and 130.960278, 31.610000 for D30 at Inamura. Use B15.5 as origin for Jōzuka, with B15 at that proxy and G12 at the F/G boundary, matching P15. Use the insets and Fig. 1 in 153-4. For each increasing number add (7.071, −7.071) m east and north and for each letter (−7.071, −7.071) m. Divide by 94,900 and 110,900 m per degree. Allow shared errors of at least 100 m within each excavation. These positions preserve section identity at adjacent cuts. Treat each site as a cluster.

Use PyMuPDF grayscale at 4 px/pt. Turn Jōzuka clockwise 90° and retain Inamura upright. Read stroke centres below grey 160, right and down from upper left. For Figs. 24–26 use the 500 cm bars spanning approximately 566, 567 and 565 px respectively. Fig. 3 has a 200 cm bar of 376.5 px. For band width d, scale length B and scale in centimetres S round S(d−6)/(B+3) down and S(d+6)/(B−3) up.

| ID | Grid | Figure (panel) | x | Top–base, px | Band, cm |
|---|---|---|---:|---|---:|
| P11-JZKB9 | B9 | 24 (1) | 1520 | 461–476.5 | 8–20 |
| P11-JZKB15 | B15 | 24 (2) | 1398 | 1587–1607.5 | 12–24 |
| P11-JZKB16 | B16 | 24 (2) | 2235 | 1615.5–1632 | 9–20 |
| P11-JZKE6 | E6 | 25 (3) | 623 | 405.5–420.5 | 7–19 |
| P11-JZKE7 | E7 | 25 (3) | 1560 | 403–425 | 14–25 |
| P11-JZKE8 | E8 | 25 (4) | 2040 | 402–432.5 | 21–33 |
| P11-JZKE10 | E10 | 25 (5) | 1230 | 866.5–889 | 14–26 |
| P11-JZKE11 | E11 | 25 (5) | 1660 | 881.5–904 | 14–26 |
| P11-JZKE13 | E13 | 25 (6) | 1030 | 1812.5–1837.5 | 16–28 |
| P11-JZKE14 | E14 | 25 (7) | 2290 | 1835.5–1861 | 17–28 |
| P11-JZKC12 | C12 | 26 (8) | 945 | 490–511.5 | 13–25 |
| P11-JZKD12 | D12 | 26 (8) | 1708 | 508–528.5 | 12–24 |
| P11-JZKE12 | E12 | 26 (9) | 1825 | 873.5–892 | 11–22 |
| P11-JZKG12 | G12 | 26 (10) | 920 | 1607.5–1631 | 15–27 |
| P11-JZKE19 | E19 | 26 (11) | 2080 | 1763.5–1785.5 | 14–25 |
| P11-JZKF19 | F19 | 26 (11) | 2633 | 1752.5–1774.5 | 14–25 |
| P11-INA10 | B34 | 3 (1) | 1075 | 656–697.5 | 18–26 |
| P11-INA12 | B29 | 3 (3) | 495 | 2406.5–2469.5 | 30–37 |

## Six additional walls

The [register](../../inputs/sakurajima-p11-phases.csv) had 139 rows at 131 sections (78 complete, 53 partial). The [survey](../../inputs/sakurajima-p11-reported.csv) had 128 positions. Two new intervals cover whole beds. Four lenses provide minima conditional on negligible local concentration. Check loss at both whole beds and omit the four remnants as a group if the overlying soil contributed material to them.

* **Yamanoda B 山ノ田遺跡B地点**. [Report 109, pp. 9–10, Fig. 2](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0109.pdf#page=22) assigns V on the E1–4 west wall to Sakurajima P-11 and gives 0.2–0.3 m, or **20–30 cm**. The folded drawing shows V between Akahoya IV and VI with P13 deeper down. Keep the authors’ range once despite local thinning. Cultivation affected I–III. The general table describes pumice mixed with soil, so a host ceiling of 30 cm is a weaker alternative. Use the [abstract](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0109.pdf#page=7) location 67-26-0 at 131°03′00″ E, 31°35′17″ N as a modern site proxy. The nearest earlier quantified site is over 3 km away. The other three excavations in Figs. 3–6 lack the same explicit attribution. The P11 labels on p. 185, Fig. 158 are postholes.
* **Sekiyama 関山**. The [earlier wall assessment](../soo-trenches.md#sekiyama--report-125) still applies to merged VIb. The [H28 house drawing, report 125, p. 104, Fig. 75](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0125.pdf#page=120) separately labels loose P11-rich unit 12, below 11 and above 13. Read 12 on B–B′ left of the cut. Do not include the upper mixed soil, fill or the 1–2 cm clast size. Follow the [Sekiyama grid](../soo-trenches.md#location-uncertainty) with 105 m at 020° and 25 m at 110° from the abstract position. The mixed pit fills on pp. 97–102 and 131 cannot extend the wall.
* **Chishanoki チシャノ木**. [Report 125, p. 145](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0125.pdf#page=162) assigns both excavations to the sequence in chapter IV. [Page 24](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0125.pdf#page=39) distinguishes basal primary pumice from secondary material above. Take isolated basal VIb remnants against VII where labelled separately beneath VIa. In [Fig. 3](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0125.pdf#page=165) use the left end of the combined 30–31 north wall before VII thins out. In [Fig. 6](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0125.pdf#page=168) take one vertical per south wall clear of roots, inside the long right-hand lens at 47 and the small double-peaked patch at 49. The [archive](archive-sites.json) retains overturned trench 34 and R–S23 pits 1–2 (pp. 163, 165, 215) as occurrences only. Figs. 4–5 do not separate additional VIb. Toriigawa occupies the western part of the same grid, outside these profiles.
* **Nakanosako 中之迫**. [Report 127, p. 194, Fig. 8](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0127.pdf#page=206) explicitly confirms orderly Vb and VIb despite stripping higher in the section. The authors refer to the [p. 103 key](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0127.pdf#page=115) identifying VIb as P11. Read the D4 stretch between the root and disturbance with both VIa and VII contacts. Exclude other strips labelled only VI and the schematic Fig. 7. [The diary, p. 187](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0127.pdf#page=199) ties D4 to this excavation. The [abstract](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0127.pdf#page=3) repeats 63-156 and 130°57′18″ E, 31°37′02″ N for Sugamuta and Nakanosako. Use one approximate position and test a common displacement of several hundred metres. No second section follows from that repeated entry. Karao remains an occurrence. Report 126, pp. 5–10, 16, 34 and 174 reconfirms Sekiyama-nishi VIb without another separate analytical bed.

For Chishanoki, [Figs. 1–2](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0125.pdf#page=163) and the trench insets show a 10 m grid. Use the [site 63-258 abstract](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0125.pdf#page=15) at 130°58′04″ E, 31°35′27″ N as a proxy for Q26, near the middle of the excavated strip. Columns increase east and letters south. Assign 30–31 to Q20, 47 to P32, 49 to O34 and 34 to Q23. Divide east and north offsets in metres by 94,800 and 110,900 respectively. The public grid reference on p. 145 lacks a clear tie to a specific corner. Allow a shared offset of at least 200 m. Treat the three adjacent trench minima as clustered.

Render the following PDF leaves with PyMuPDF at 4 px/pt in grayscale with page rotation reset. Turn the resulting 2380 × 3368 image clockwise 90° except at H28. From the upper left count right and down, using the centre of each stroke below grey 158. For span d and 2 m bar B, round 200(d−6)/(B+3) down and 200(d+6)/(B−3) up to cm. The three pixels per contact and three on the bar accommodate stroke and reading differences. The envelopes describe the measured bands only. The reports provide no tabulated thicknesses for these five cuts.

| ID | Report / leaf | x | Top–base, px | B, px | Band, cm | Survey, cm |
|---|---|---:|---|---:|---:|---:|
| P11-SKYH28 | 125 / 120 | 1024 | 1682.5–1755 | 563 | 23–29 | ≥23 |
| P11-CH30 | 125 / 165 | 550 | 432.5–473.5 | 450.5 | 15–22 | ≥15 |
| P11-CH47 | 125 / 168 | 1800 | 1589–1613.5 | 453 | 8–14 | ≥8 |
| P11-CH49 | 125 / 168 | 1010 | 625–645 | 453 | 6–12 | ≥6 |
| P11-NKSD4 | 127 / 206 | 1320 | 1085.5–1133.5 | 228 | 36–48 | 36–48 |

## Previous register

[Takarabe Jōgao](../kikai-akahoya/nakatsuno.md#takarabe-jōgao) adds eleven partial VIb bands. Use their minima in the survey. The register has 133 readings at 125 sections (76 complete, 49 partial) and 122 survey positions.

Six [Haramura sections](../kikai-akahoya/haramura.md) replace the area marker. The new ceilings depend on retention in mixed soil and the tentative P11 correlation. The prior register had 122 readings in 114 sections (76 complete, 38 partial), with 111 survey positions.

## Earlier wall logs

The [Sekiyama-nishi and Karimata wall log](../kikai-akahoya/karimata.md) adds 20 readings in 20 sections. The updated register has 116 readings in 108 sections (70 complete, 38 partial) and 105 survey positions. At Sekiyama-nishi E3 the base lies below the exposed section. At Karimata only the surviving VIb lens contributes to each minimum.

## Earlier editions

After seven [Nishiharadan I and Nokakura lenses](../nishiharadan.md) and sixteen [Kōkotsuka lenses](../kokotsuka.md), the register has 96 readings in 88 sections. The survey has 85 positions.

The [Sekiyama-nishi cuts](../soo-trenches.md) add three VII-contact intervals. The register now has 73 readings at 65 sections and the survey has 62 positions.

[Wall readings](../../sources/sakurajima-p11/osumi.csv) · [Receipt](osumi-provenance.json) · [Previous review](kiriki.md) · [Registered sections](../../inputs/sakurajima-p11-phases.csv)

The [2009 report, p. 16, Fig. 2](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0139.pdf#page=29) assigns the yellow-brown VIb pumice directly to P11. The three traverses show distinct lenses under VIa and over VII. The [2010 companion description](https://www.jomon-no-mori.jp/old/pdf_data/H46001-2-0152.pdf#page=27) calls VIa secondary VIb material. Redistribution therefore affects the top. Keep the interval on the visible lens and flag incomplete local coverage even where the two preserved contacts are sharp. The survey receives 21, 27 and 21 cm as lower limits conditional on negligible local concentration. Neither redeposited VIa nor the overlying Kikai ash enters a Sueyoshi sum.

Use the [common wall picks, controls and error allowance](../sakurajima-satsuma/osumi.md#three-tateyama-walls) for H46001-2-0139, Figs. 4–6. TATE4, TATE5 and TATE6 correspond to grid 8, 34 and 40. A single location never supplies multiple readings within P11. The Tateyama edition had 70 rows at 62 sections and the survey keeps 59 representatives including the original Kiriki selection. Omit the three traverses together if redeposition affected the surviving lenses. Check the converse assumption of intact VIb separately.

The archive search included 末吉, 桜島P11, 黄褐色軽石, VIb and 二次堆積土. Kiriki and Mimitori already have [primary wall logs](kiriki.md). Miyagahara’s 4 cm in report 173 reproduces P11-53. P11-bearing mixed soil reported at Hosoyamada-dan does not isolate a primary package. At Karimata the later measurements use the scaled profiles alongside the general contact descriptions. No regional unit split is imposed on these lenses.
