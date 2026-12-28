# Yanagisako and offshore Kikai–Akahoya records

The first 27 December 2026 survey added **one opening-fall ceiling** in Kagoshima and **30 further measurements** of later or undivided ash to the phase register. The 188 earlier Unit A constraints and 387 earlier phase rows retain their values. [Reported opening survey](../../inputs/kikai-akahoya-kagoshima-reported.csv) · [Fit input](../../inputs/kikai-akahoya-kagoshima-fitting.csv) · [Phase register](../../inputs/kikai-akahoya-phases.csv) · [Receipt](kagoshima-provenance.json) · [Prior receipt](ky-provenance.json)

## Two beds at one excavation

[上浦麻矢 and 黒川忠広, 鹿児島県立埋蔵文化財センター report 227 (2024), 柳迫遺跡](https://doi.org/10.24484/sitereports.142176), [Table 2 and photograph 4, p. 11](https://www.jomon-no-mori.jp/wp-content/uploads/2025/03/H46001-2-0227.pdf#page=20), show Akahoya over black soil VIII and beneath dark soil VI. Photo 4 shows both units in the J/K-11 wall. Use one section, **KA-YANA**, at 131.0066667° E, 31.6986111° N. The [position check and PDF fingerprint](../Sakurajima-historical/bunmei/kagoshima.md#positions-and-duplication) explain the one-minute error in the printed longitude. This lies 120.62 km from Kikai, 17.66 km from KA-2023051216, the nearest earlier opening-fall observation, and about 12 km from the nearest earlier K-Ah profile, KA-N22-4.

| Layer | Interpretation |
|---|---|
| VIIb · 6 cm | The light brown pumice unit contains Akahoya initial fall pumice (アカホヤ１次降下軽石含む). Bound the opening package **≤6 cm** if its local fall remained within this layer without significant compaction. The phrasing leaves room for admixture. There is no measured primary fraction or internal A subdivision. The upper limit remains censored. Test omission and, as a stronger alternative, the whole 6 cm as primary. |
| VIIa · 30 cm | Bright brown Akahoya ash immediately above the basal pumice. Assign this discrete bed to **D** by its order and facies, following the local opening pumice / later ash sequence also seen at [Miyawaki](README.md#additional-field-record-from-miyawaki). D is our correlation. The excavation authors use local unit numbers. No sand interbed or current unit is logged here. |

Infer complete local coverage of this paired section from the intervening sequence and bounding soils. The report describes tree overturn and disturbance elsewhere (p. 10). The photographed lower wall preserves the ordered sequence. Export into the upper ash or loss would invalidate the basal ceiling. Test dropping the pair or retaining VIIa with unresolved pulse identity in joint work. Do not add an exact 36 cm total, the younger P3 in IIa, the possible humic derivatives Vb and VI or the older P11 clasts.

## GH82-2, Pacific side of Kii

[西田史朗 and 原田憲一 (1987), 熊野灘のアカホヤ火山灰, Bulletin of Nara University of Education 36(2), 29–38](https://nara-edu.repo.nii.ac.jp/records/7982) report **29 short cores**, all reconciled in the [station and sample ledger](../../sources/kikai-akahoya/gh82-2.csv). [Paper](https://nara-edu.repo.nii.ac.jp/record/7982/files/NUE36_2_29-38.pdf) SHA-256 `7fb43d04e91a607b9762762ea8f5a26523f497653b6fe8c72b31ffd785f5d31f`.

* Read the original scan of Table 1, p. 31. 水深 records water depth (m), 火山灰深度 records the horizon depth (cm), and 層厚 gives the actual **1–10 cm** thickness. Keep station 117 at 1 cm despite the 2 cm abstract minimum. Station 113 at 172 cm has a 2 cm bed. The 54–172 cm depth range on p. 37 resolves the abstract's 167 cm maximum. The thickest bed is station 44, 10 cm at 98 cm. Neither mapped burial depth nor the authors' 6,300 yr BP marker age supplies thickness.
* Table 2 and pp. 33–36 give ten glass analyses per core, 290 in total. The authors attribute the group to K-Ah using glass composition. Station 36 (N025) has a small likely foreign component but the authors retain the dominant Akahoya tie. The regional age used in their accumulation rates does not independently date the marine beds.
* A white ash layer within surficial sediment was recovered in each of the listed cores. The authors consider settling, loss of fines through the water column and the role of host sediment texture (pp. 36–37). Treat these as complete **local visible beds** on the evidence of distinct measured layers in buried sediment. Recovery and intact contacts are inferred, without a separate contact log for each core. The 29 observations share marine preservation uncertainty. They cannot identify an individual eruptive pulse. Use `undifferentiated_distal` once each and keep all 29 out of the Unit A fit. Test omission of the entire cruise, the thickest bed and the mixed sample before interpreting the joint field.
* These stations lie 650–711 km from the reference vent. The farthest, 29, preserves 3 cm. Stations 96 and 103 are the closest pair at 4.79 km. The closest earlier register entry lies 163.5 km away (117 to BIW07-1). No core is a repeated hole. Fig. 1 distinguishes surface grabs from cores. Unlisted stations supply no recovery threshold. The 土紀海盆 comparison on p. 37 at 33°21.2′ N, 134°46.6′ E gives a burial-depth span of 162–169 cm without a separately labelled local thickness. Do not transfer a 7 cm bed. Osaka Bay comparisons also give burial depths.

### Navigation check

The ledger preserves each latitude and longitude as degrees and tenths of minutes. Divide minutes by 60 and add to the corresponding degrees. The marine datum is unspecified. Use the printed geographic values directly with one correction. The stored decimals reproduce the conversion. They do not resolve ship navigation or historical datum uncertainty.

**Station 70 (N023)** is plotted south of 69 and north of 71 on the 69–72 transect. Table 1 prints 33°49.9′ N at 136°45.7′ E, placing it north of 69, beyond the chart's 2,000 m boundary despite its 2,045 m sounding. Both the [station chart](https://nara-edu.repo.nii.ac.jp/record/7982/files/NUE36_2_29-38.pdf#page=2) and Fig. 4 place it just north of 33°40′. Read **33°40.9′ N** as a one-digit correction, about 16.6 km south of the table value. Retain the printed longitude. Check against the ship's original fix when available.

For Fig. 1 render page 2 with Poppler at 5,000 px long edge and crop 1,450 × 2,110 px from (1700, 2220). Origin upper left, y increases downward. At the base of the plot the 136°20′ and 137° E ticks are near x = 405 and 1293. The 33°30′ and 33°50′ N ticks lie near y = 2022 and 1473. The symbol for 70 at (979, 1726) implies about 33°40.8′ N uncorrected for a small scan skew. Relative to 69 (896, 1577) and 71 (1054, 1873) it is roughly halfway between their latitudes of 46.5′ and 35.5′. Fig. 4 independently places it about 25 px above 33°40′ against about 305 px per 10′ on a 5,250 px rendering. A range of a few tenths of a minute is plausible.

Checked all 29 table fixes against Fig. 1. The other conspicuous offsets are 62 (about 1.9 km), 113 (1.3 km) and 59 (1.0 km). Retain the original coordinates there. Their small offsets preserve the survey lines and the chart alone does not settle the rounding or navigation differences. Allow about 2 km for comparisons. No thickness was digitized.

## Search and unresolved records

CiNii searches included `幸屋降下軽石`, `船倉 降下軽石`, `鬼界アカホヤ 海底`, `アカホヤ火山灰 層厚`, `K-Ah コア`, `Kikai Akahoya tephra core`, `熊野灘 アカホヤ`, `GH82-2 sediment`, `白嶺丸 昭和57年度`, `熊野灘 底質`, `熊野灘 柱状試料` and `土紀海盆 アカホヤ`. The opening-unit term returned Miyawaki. The [Bunmei excavation search](../Sakurajima-historical/bunmei/kagoshima.md#following-the-excavations-outward) located Yanagisako independently. Reports 71, 125, 126, 139 and 152 preserve Akahoya correlations with no additional written initial pumice thickness established. Some sections show Vb on scaled profiles. Seek measured field widths or register those sections before adding local ash thicknesses.

The [GSJ marine service](https://gbank.gsj.jp/marinedb/) was under maintenance and CiNii returned no separate GH82-2 navigation list. The Oki Trough lead duplicates the [KT96-17 P-2 glass horizon](README.md#hokuriku-coastal-cores). The [central Okinawa Trough study](#central-okinawa-trough) is now accessible. [Oshita et al. (2023), pp. 46–49, Figs. 2–4 and Table 2](https://doi.org/10.18999/nagubc.7.43) identify glass and a susceptibility peak at 85 cm in peat at Ubuka f. There is no local bed width or calibrated mass response. The other seven stations may have a hiatus. [Hatchōdaira](https://doi.org/10.18999/nagubc.7.36) also has a possible hiatus. None constrains an absence. The new marine coverage fills the Pacific gap off Kii. The highest-value outstanding data are the ship navigation register and separate terrestrial measurements of the opening pumice and late ash.

## How much does the marine transect change the reconstruction?

These comparisons predate the two KR01-09 additions. The joint fit responds mainly through the unassigned component. Each omission below uses the same publication reference and the preferred scenario at 289 × 480 resolution. Deleting VIIa also opens the section, so the remaining VIIb limit cannot close the whole deposit.

| Readings omitted | Joint bulk km³ | Unassigned km³ |
|---|---:|---:|
| None | 121.184 | 115.081 |
| All 29 GH82-2 stations | 104.599 | 98.498 |
| Station 70 alone | 120.973 | 114.871 |
| Both Yanagisako beds | 121.554 | 115.451 |
| Yanagisako VIIa only | 121.554 | 115.451 |

The 16.58 km³ shift on removing the transect measures sensitivity to distal coverage. It cannot identify the source phase of those beds. The previous joint edition, before either addition, gave 104.897 km³.

The Unit A survey uses only the Yanagisako VIIb ceiling among the additions. These Steered Phase Shapes checks use 1,440 angles, 385 radii and anchored segmented extrapolation. Small differences from the published grid reflect the diagnostic resolution. It gives 5.104 km³ with the ceiling, 5.107 without the station and 5.103 at the printed longitude. Treating the full 6 cm host as pure pumice would give 5.202 km³.

## Central Okinawa Trough

Later on 27 December 2026, [Kawamura, Ikehara & Fujioka (2007), pp. 185–186, Figs. 1–2](https://doi.org/10.5575/geosoc.113.184) resolved two further beds southwest of Kikai. [Japanese paper](https://www.jstage.jst.go.jp/article/geosoc/113/5/113_5_184/_pdf/-char/ja) SHA-256 `b40c89072815210f47387215aa5f60affd6d26e06e395279995e04cde3748a1c`. The preceding 418-row register had SHA-256 `febfa4b6698c93954d993457f8c4ee311be8561def41ead11cd087900f91a29f`. All earlier rows stand. The [receipt](kagoshima-provenance.json) tracks the revised register with both additions. The Unit A input pair is unchanged.

| R/V Kairei KR01-09 | Position on p. 185 | Water depth · core length | K-Ah below core top | Adopted |
|---|---|---|---|---|
| KA-KR01-09-PC3 | 27°57.9093′ N, 127°37.0492′ E | 1,334 m · 252.5 cm | 99–103 cm | 4 cm |
| KA-KR01-09-PC5 | 27°35.6136′ N, 127°20.1074′ E | 1,730 m · 410 cm | 225.5–240.5 cm | 15 cm |

The authors identify these **ash layers** as K-Ah in the sample description (試料). The two depth differences measure the visible beds directly. The black bands at other levels in Fig. 2 are excluded. The 7,325 yr BP tie referenced to AD 1995 is an assigned marker age. The accumulation rates calculated with it cannot independently confirm the attribution. Neither core distinguishes the opening fall from later ash. Use each bed once as `undifferentiated_distal` with unknown pulse identity. Both appear complete locally within predominantly homogeneous clayey silt, with material above and below. The authors report no visible coring deformation. This inference concerns preserved beds and does not establish a full pulse sequence.

**Positions.** Convert decimal minutes by dividing by 60. The authors do not specify the horizontal datum. Use the printed pairs without a datum adjustment. Check the open circles against the degree grid of Fig. 1B. PC-3 lies just south of 28° N near 127.62° E, northeast of PC-5 at about 27.6° N, 127.34° E. The sites are 49.8 km apart and 408 and 458 km from the vent, respectively (6,371 km sphere). The closest previous locality to either is Kasari (KA-J96-WS-2-5), at least 213 km away. CSH1 is over 370 km away. PN-3, 28°05.9800′ N, 127°20.5500′ E, is a separate comparison core in Fig. 1 and p. 189 without an assigned K-Ah width here. The [JAMSTEC cruise register](https://doi.org/10.17596/0000965) identifies the voyage of 9–28 June 2001. DataCite returned cruise metadata. The DARWIN cruise page returned HTTP 503. The field party’s original station table below supplies the individual positions.

### Original KR01-09 logs

On 28 December 2026 the [JAMSTEC field paper](https://jir.repo.nii.ac.jp/records/1606) was recovered through the [National Diet Library, Kawamura, Ikehara & Fujioka (2003), vol. 22, pp. 31–42](https://dl.ndl.go.jp/pid/1016480). PDF SHA-256 `ae73452711513933fee482cd7f9084149edc09266859a304775f4625819cdd2d`. Table 1 (p. 33) confirms both positions and water depths. Figures 1, 3 and 4 show the stations, radiographs and logs. The 2007 paper reuses these cores. Count each once.

Table 2 (p. 34) reports **seven analytical intervals**. Section 4.2 (p. 37) supplies the bed contacts. The 99–101 cm sample in PC-3 comes from the 99–103 cm bed. The 225.5–227.5 and 236.5–240.5 cm samples in PC-5 test the same 225.5–240.5 cm bed. The authors describe coarser ash with parallel lamination in small depressions. Magnetic fabric at 180–250 cm in PC-5 and imbrication in its sand-sized glass-rich K-Ah suggest lateral transport (pp. 38, 40). Retain the two discrete buried beds with both margins. Currents could have concentrated the ash at either station, especially at PC-5. Check the joint field without PC-5 and without both cores.

The [other four samples](offshore-occurrences.csv) supply no further bed thickness. PC-1 at 28°33.4233′ N, 127°40.0888′ E, 1,177 m water depth contains K-Ah at 149–151, 209–211 and 294–296 cm. The entire 297 cm upward-fining succession could contain redeposited ash (§4.1, pp. 34, 37). No secure basal contact or primary fraction supports a bound. KR01-PC4 at 220–224 cm has no matching station in Table 1 or Fig. 1. Keep this sample unlocated. Of the 12 positions in Table 1, PC-7, PC-7′, PC-9, PC-11 and GC-1, 2, 3, 5 and 6 have no identified K-Ah bed in this study. The turbidites and pumice described in §§4.3–4.5 give no extra K-Ah constraints.

### Sensitivity to the two KR01-09 beds

Reassemble the preferred [joint SPS fit](../../../docs/phases/kikai-akahoya.json) with each core removed in turn, preserving the other sections and the section-based prior rule. The same 289 × 480 resolution gives the following bulk estimates.

| Omitted from the 420 rows | Joint km³ | Unassigned km³ |
|---|---:|---:|
| Neither | 156.4 | 150.3 |
| PC-3 | 140.3 | 134.2 |
| PC-5 | 146.0 | 139.9 |
| Both | 121.2 | 115.1 |

The last run reproduces the previous joint estimate. Together these cores increase the conditional total by 29%. The four mapped opening packages still sum to about 6.1 km³. Almost all the difference lies in the unassigned field. Secondary concentration in the trough could inflate the inferred extent, and the distal joint score remains poor. The [189-site Unit A reconstruction](../../../eruptions/kikai-akahoya/README.md) has no new input. WB6 contributes no thickness to any run.

## Wakasa Bay WB6 pilot core

**[KA-KR15-10-WB6-PL05](offshore-occurrences.csv)** is a positive K-Ah occurrence with a **0.3 cm thick patch**. [Nagahashi et al. (2022)](https://doi.org/10.4116/jaqua.61.2111), Table 2, p. 125, identify WB6-T1, sample FM30. The Top and Bottom fields both read 91.3 cm in PL05. The rounded horizon depth is 91 cm. The equal sample depths give no measure of layer thickness. Page 127 explicitly gives patch thickness (厚さ 0.3 cm のパッチ状) for grey silt-sized vitric ash. Fig. 2 combines beds, lenses and patches under one symbol. It shows mottled silty clay in the 1.1 m pilot core. The paper gives no continuous basal bed, fraction of the face covered or inventory of dispersed glass. Concentration within a patch could raise its thickness above the original local fall. Loss or mixing could lower it. A 0.3 cm ceiling would require full retention at comparable packing in patches no thicker than this one. Neither endpoint is supported. Retain the patch dimension outside both thickness inputs.

**Core and correlation.** The authors re-examined split cores after the voyage. They did not establish the depth overlap of pilot and piston drives (pp. 125–126). WB6-T2 in piston core PC05 is stratigraphically older, despite its shallower 51 cm depth below that core's top (p. 132). The [original appendices](https://quaternary.jp/old/journals/data/qr6104.html) resolve the identity. S1 row 130 reads `KR15-10_WB6_PL05_91.3 cm`. Tables 4–5 compare 12 glass analyses each of FM30 and JS73, with mean K₂O of 3.10 and 3.09 wt% respectively. JS73 is from K96-08 B-2, section 3, at 26 cm (S2 row 18). Its position and bed thickness remain unresolved.

**Station location.** Table 1 lists **PC05** at 36°29.3015′ N, 135°25.6223′ E, water depth 847 m. Use 36.4883583° N, 135.4270383° E only as a WB6 station proxy. The offset to PL05 is unknown. Decimal degrees reproduce the station minutes divided by 60. They give no independent estimate of pilot precision. [Lu (2019), p. 22](https://doi.org/10.14943/doctoral.k13741) repeats 36°54.2898′ N, 135°10.5428′ E for WB6 and WB8. This lies 51.4 km from PC05 and 2.3 km from WB8 PC01. The [WGS84 cruise chart in Lu, Fig. 6, p. 75](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/82808/LU_SONG.pdf#page=76) separates both stations, placing WB6 just south of 36°30′ N and west of 135°30′ E, consistent with Nagahashi Fig. 1 and the [earlier check of the ship's register](../Aso-4/occurrence-review/README.md#wakasa-bay-wb6). The proxy is 791 km from Kikai and 75 km from the nearest quantitative phase site, KA-H14-Tf4. The [JAMSTEC cruise report](https://doi.org/10.17596/0002810) and its archived copy returned HTTP 503 on recheck. No separate pilot fix was recovered.

**Other cores.** Of the 34 sample entries in Table 2 across WB1, WB3, WB4, WB6 and WB8, only FM30 is correlated with K-Ah. S1 adds a melt-inclusion analysis of FM45. WB8 PC01 and PC02 form one composite log. The ten sample groups in Fig. S2 and Appendix S3 (YK10-07 PC04, PC05, PC09) have no other assigned K-Ah. None of these omissions implies zero fall. [Domitsu et al. (2002), pp. 546–548, Figs. 1–2](https://doi.org/10.5575/geosoc.108.545) locate KT96-17 P-2 at 36°41.0′ N, 135°24.9′ E, 21.7 km from WB6. Continuous 2.2 cm sampling detects a glass-rich zone at 107–117 cm and peak at 112–114 cm without a visible K-Ah bed. The visible AT in this core has separate contacts. Neither core can calibrate a K-Ah detection threshold at the other.

### Offshore search and source checks

On 28 December 2026, CiNii and OpenAlex searches included `若狭湾沖 テフラ`, `アカホヤ 若狭湾`, `Wakasa Bay KR15-10`, `WB6 K-Ah`, `KR15-10_WB6_PL05`, `K96-08`, `KT96-17`, `KR01-09`, `KR01-PC4`, `沖縄トラフ K-Ah`, `GH75-P68` and `RN93-PC3`. The [WB6 silicoflagellate series](https://doi.org/10.6084/m9.figshare.27967152) reports ages and assemblages. The [RN93 study abstract](https://doi.org/10.1016/S0031-0182(00)00157-7) mentions an ash age. Neither supplies local K-Ah bed margins. The [RN80–96 core catalogue](https://ndlsearch.ndl.go.jp/books/R000000004-I4192356) remains a lead for the RN93-PC1 and PC3 ash in Kawamura et al. (2003), p. 40. Reopen for a pilot deployment log and scaled ash inventory, the KR01-PC4 station crosswalk or additional identified bed contacts.

| Source | SHA-256 |
|---|---|
| [Nagahashi paper](https://www.jstage.jst.go.jp/article/jaqua/61/4/61_61.2111/_pdf) | `940e3a41d6f8b1b35de7928d5f3d3710603d83c35744e8e43747cd08779c2d07` |
| [S1](https://quaternary.jp/old/journals/data/6104/Nagahashi_etal_supS1.csv) | `2aab3f7cb5df13be9d141bfc275e3e4530805a8ae4bdfc6f5eac41474f070efd` |
| [S2](https://quaternary.jp/old/journals/data/6104/Nagahashi_etal_supS2.csv) | `0cd1e81ef0cc5d53ee2e0dab19cd0540bd0f4b152b9f8940005d4c590ea0c578` |
| [S3](https://quaternary.jp/old/journals/data/6104/Nagahashi_etal_supS3.csv) | `9f242158a277d8762a408c8b3d54600072fe534f3d8787b74a42819c2f002e92` |
| [Fig. S2](https://quaternary.jp/old/journals/data/6104/Nagahashi_etal_figS2_220710.pdf) | `433ab50b212b99adc4781c70c5f16454086f67016b4ad96a759940d470de8f12` |
| [Lu thesis, copy checked against Fig. 6](https://hdl.handle.net/2115/82808) | `1de6a486471fcdced8fd0521dd854c63e779549f1f1a17af1c45ccd44bb7e89a` |
| [Domitsu paper](https://www.jstage.jst.go.jp/article/geosoc1893/108/9/108_9_545/_pdf/-char/ja) | `c693085ccac99f3c7814d7d2ee087153ae703bcbe1b4c0410d76e53172a301bb` |
