# Matsumoto excavation and the GSJ Bunmei entries

## Four independent logs

The [Miyazaki Prefectural Archaeological Center report 44](https://doi.org/10.24484/sitereports.3823), 松元遺跡・井手口遺跡・塚原遺跡 (2001), part 1, §6, pp. 72–74, describes four logs. Fig. 43 fixes their order. Use the written thicknesses even for beds that the drawing renders as a stroke. The age estimates printed for AT and K-Ah reflect the chronology in use at publication. The correlations below follow the authors' unit identifications.

| Log and survey key | Evidence for the local bed | Treatment |
| --- | --- | --- |
| T-1, `AT-MAT-T1` | Layer XII between at least 5 cm of blackish brown soil (XIII) and 13 cm of dark grey-brown sandy soil (XI). Yellow fine ash 3 cm, then 15 cm of slightly laminated, coarser yellow ash with pumice. The authors assign the whole 18 cm to Aira-Tn by facies. | Count 18 cm once in the [Aira survey](../aira-osumi/PHASES.md). The higher Kr-Kb clasts belong to a different horizon. |
| T-5, `KA-MAT-T5` | Between 3 cm of grey soil and 4 cm of orange-brown soil, the authors assign the laminated 18 cm package to K-Ah by facies. Its base has 3 cm of yellow-orange pumice with brown accretionary lapilli. Orange fine ash accounts for 15 cm above. | One intact local K-Ah marker in the [Kikai register](../../inputs/kikai-akahoya-phases.csv). No independent thickness for the opening Unit A survey. |
| T-6, `GSJ-1D-08` | White fine ash 0.3 cm between 10 and 21 cm of scoria-bearing soils. Fig. 43 and Tables 10–11 place sample 2 above Takaharu scoria and below the 3 cm Kyoho package. | Replace the GSJ 737 cell N87 ceiling of 1 cm. Count 0.3 cm once in the [Bunmei survey](PHASES.md). Exclude all three parts of Kr-SmK. |
| Grid 17-E, `MAT-17E` | 0.2 cm white ash immediately above 10 cm of dark brown soil. The log stops in the ash. | Retain the observed thickness in the [phase table](../../inputs/sakurajima-bunmei-phases.csv). Mark the section partial because there is no cover or upper contact. Only T-6 represents the excavation in the regional fit. |

Both white beds have glass refractive index 1.510–1.515. Table 11 and the authors' synthesis assign them to Sz-3. They note a mixed orthopyroxene population in T-6. The glass and stratigraphic order support the eruption assignment. None of the four logs assigns a regional pulse to a measured bed. Keep `undifferentiated_distal` and `PhaseAttribution=unknown` even at intact sections. No addition across trenches, no split of one logged marker into conjectural eruptive phases.

## Position

The published plan carries a surveyed grid. In Figs. 1–3 and the grid description on p. 9, the 10/11 and 20/21 boundaries are at northings −112200 and −112300 m. The west edge of E is at easting 35500 m. Use the centre of 17-E at E35505 N−112265. Trenches T-1, T-5 and T-6 lack individual survey ties in the tephra columns. Use the same rounded interior proxy at E35515 N−112235 for each, allowing roughly 130 m along the excavated belt. These independent markers belong to three different eruptions.

Assume the pre-2002 Tokyo datum and Japan Plane Rectangular CS II (EPSG 30162). Transform easting then northing with PROJ, Tokyo to WGS 84 (108). The cell centre is 131.37338° E, 31.99035° N and the proxy is 131.37349° E, 31.99062° N. The latter is about 1.43 km south of the old site coordinates (131.373799° E, 32.003500° N). The mapped belt and west-facing scarp agree with the [GSI base map](https://cyberjapandata.gsi.go.jp/xyz/std/16/56683/26615.png) along the expressway. Use the excavation grid in preference to a rounded site summary. Printed decimals preserve the conversion only.

## Other P3 thicknesses in GSJ 737

Checked every numeric P3 cell in column N of [GSJ Open-File Report 737](https://www.gsj.jp/data/openfile/no0737/gsj_openfile_report_737.zip) against the [source workbook](../../sources/sakurajima-satsuma/gsj-737.xlsx) and the companion's site-by-site thickness notes. Section 2 describes reading a representative thickness on a scaled soil log where a written measurement was missing. These eight profile estimates remain at the reported value or bounds. The references now distinguish them from written readings.

| Method in the companion | Localities | Column N cells |
| --- | --- | --- |
| Ruler on a traced section | 1A-03, 1A-05, 1A-08 | N4, N6, N9 |
| WebPlotDigitizer on a column or section | 1A-06, 1D-33, 1D-39, 1D-44, 1D-45 | N7, N112, N118, N123, N124 |

For 1A-07, keep 56–69 cm from N8, with the GSJ reassignment of layer II from P2 to P3 explicitly flagged. The approximate 60–70 cm in the discussion is a cross-check. At 1A-08 keep the distinct P14 value out of P3 even though both ranges read 40–50 cm. The other references now name the recorded source or page and distinguish stratigraphy alone from sites with particle descriptions and, where available, refractive indices (G–J). These fields describe evidence at a site. They do not prove that each horizon underwent analytical testing.

The companion distinguishes presence without a thickness, sparse clasts and microscopic traces. None alone supplies a detection limit. No interpolation from the P3 contours or transfer of a thickness between excavations. Retain the existing [Kurokami and other phase evidence](PHASES.md).

## Source fingerprints

* [Report 44, part 1](https://sitereports.nabunken.go.jp/ja/3823), SHA-256 `20a2c0c354e0f75d347303953d269f6a651af0d427aeeb212aba12239436d3bf`.
* GSJ 737 ZIP `50e22f37a7e7620fab683ec354fd32bee043a2ee1f5015d951049947923efe13`. Its XLSX matches the retained workbook byte for byte. Companion DOCX `bc6d5648f712649913f302e3dd6ea62f76cac7a1393f3d94ace4f07df7a0b746`.

## Regional fit after the field review

The [current map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/sakurajima-bunmei/results/angular-reach+regional-flanks/deposit.png) uses 115 regional observations. There are 120 entries in the phase register. With Angular Reach and regional flanks, the whole-Earth median map integral changes from [0.5454 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/2d6c31bc630db1ad4f19b26f5d083991d1cfc515/eruptions/sakurajima-bunmei/results/angular-reach+regional-flanks/README.md) to **0.5260 km³**. The volume comparison includes the change of position and the replacement of a ceiling by a measured thickness. The other 28 reference edits leave numerical constraints unchanged.

Nested contours extend east-northeast. The 4 cm line includes 109 of 115 sites. At the Matsumoto excavation proxy the 1.10 cm median exceeds the 0.3 cm T-6 reading. The 182° gap leaves the southwestern closure poorly constrained. The separate 17-E log carries no second regional weight.

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.521 (105) | 87.9% | 1.763 (2) | 0.199 (3) | 2.180 (5) |
| Quadrants | 1.942 (105) | 97.6% | 0.962 (2) | 0.100 (3) | 3.360 (5) |
| Outer distance band | 1.178 (24) | 100.0% | — | 0.169 (3) | 1.339 (2) |

Measured negative log loss before and after the change, in table order, was 1.529 → 1.521 · 1.932 → 1.942 · 1.155 → 1.178. Smaller values indicate better prediction. Compare like observation types. The 95% column is measured coverage averaged across populated folds. Outer holdout membership compared with the previous edition — Membership unchanged. [Predictions by fold](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/sakurajima-bunmei/results/angular-reach+regional-flanks/folds.csv).
