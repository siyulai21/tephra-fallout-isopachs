# Yanagisako and the Kumano Basin

The 27 December 2026 edition adds **one opening-fall ceiling** in Kagoshima and **30 further measurements** of later or undivided ash to the phase register. The 188 earlier Unit A constraints and 387 earlier phase rows retain their values. [Reported opening survey](../../inputs/kikai-akahoya-kagoshima-reported.csv) · [Fit input](../../inputs/kikai-akahoya-kagoshima-fitting.csv) · [Phase register](../../inputs/kikai-akahoya-phases.csv) · [Receipt](kagoshima-provenance.json) · [Prior receipt](ky-provenance.json)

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

The [GSJ marine service](https://gbank.gsj.jp/marinedb/) was under maintenance and CiNii returned no separate GH82-2 navigation list. The Oki Trough lead duplicates the [KT96-17 P-2 glass horizon](README.md#hokuriku-coastal-cores). The [central Okinawa Trough study](https://doi.org/10.5575/geosoc.113.184) remains a lead for the two piston-core contacts after HTTP 503 from J-STAGE. [Oshita et al. (2023), pp. 46–49, Figs. 2–4 and Table 2](https://doi.org/10.18999/nagubc.7.43) identify glass and a susceptibility peak at 85 cm in peat at Ubuka f. There is no local bed width or calibrated mass response. The other seven stations may have a hiatus. [Hatchōdaira](https://doi.org/10.18999/nagubc.7.36) also has a possible hiatus. None constrains an absence. The new marine coverage fills the Pacific gap off Kii. The highest-value outstanding data are the ship navigation register and separate terrestrial measurements of the opening pumice and late ash.

## How much does the marine transect change the reconstruction?

The joint fit responds mainly through the unassigned component. Each omission below uses the same publication reference and the preferred scenario at 289 × 480 resolution. Deleting VIIa also opens the section, so the remaining VIIb limit cannot close the whole deposit.

| Readings omitted | Joint bulk km³ | Unassigned km³ |
|---|---:|---:|
| None | 121.184 | 115.081 |
| All 29 GH82-2 stations | 104.599 | 98.498 |
| Station 70 alone | 120.973 | 114.871 |
| Both Yanagisako beds | 121.554 | 115.451 |
| Yanagisako VIIa only | 121.554 | 115.451 |

The 16.58 km³ shift on removing the transect measures sensitivity to distal coverage. It cannot identify the source phase of those beds. The previous joint edition, before either addition, gave 104.897 km³.

The Unit A survey uses only the Yanagisako VIIb ceiling among the additions. These Steered Phase Shapes checks use 1,440 angles, 385 radii and anchored segmented extrapolation. Small differences from the published grid reflect the diagnostic resolution. It gives 5.104 km³ with the ceiling, 5.107 without the station and 5.103 at the printed longitude. Treating the full 6 cm host as pure pumice would give 5.202 km³.
