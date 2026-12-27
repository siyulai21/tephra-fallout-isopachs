# Hunga Tonga–Hunga Haʻapai · 15 January 2022

## Local section coverage

**hunga-2022** · Of the previously undecided sections, 49 were judged complete and 1 partial. Interpret the HT, S and TM locality measurements as estimates of local ash after the eruption, including the two disjoint intervals at HT128. Keep sand from tsunami inundation out of the ash thickness. The lower limit at HT99 allows missing fallout.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

**Updated station evidence.** [Wu Appendix B and the expanded field](PHASES.md) supersede the earlier station-access limits and the 4 cm floor at HT117_tot. The three measured post-tsunami ash layers support ≥1.5 cm. The 59-position edition below remains available for comparison.

**Publish provisionally.** We found 58 usable island positions and one plausible western seafloor record. All lie about 57–100 km from the volcano. We retain a single cumulative primary fall field across the 15 January plume stages. Individual sections can be incomplete. No table in this audit resolves all stages at the same set of sites.

[Map and estimates](../../../eruptions/hunga-2022/README.md) · [Results and challenges](RESULTS.md) · [84 field records and decisions](localities.csv) · [Omitted observations](archive-sites.json) · [Source editions](../../sources/hunga-2022/README.md) · [Design](DESIGN.md)

## What is being measured?

[Wu et al. (2026)](https://doi.org/10.1016/j.epsl.2026.120041), [Fig. 1 and pp. 3–4](https://openrepository.aut.ac.nz/server/api/core/bitstreams/925d071d-c20d-4469-8242-05a63a0528ac/content#page=4), separate the early activity, the 15 January lapilli and ash, interleaved tsunami deposits, late ash, submarine mass flows and dredged bombs. Count only primary atmospheric fallout from 15 January. Do not restore eroded layers, convert mass to thickness, sum duplicate aliquots or include the December–14 January precursors, rafting or sea-floor currents. Assignment of the island totals follows the field investigators. Fine precursor admixture and later redistribution remain possible.

Use the WGS84 point 20.5532° S, 175.3841° W from [Henley et al. (2024), Fig. 1, p. 2](https://repository.library.noaa.gov/view/noaa/66828/noaa_66828_DS1.pdf#page=2) and [GVP 243040](https://volcano.si.edu/volcano.cfm?vn=243040). The point lies within the deep [October 2022 caldera](https://hdl.handle.net/10292/21724). [Ribó et al. (2026), Figs. 2 and 4](https://doi.org/10.1038/s41561-026-02099-7) suggest vents in different parts of the caldera. The combined point is a geographic reference. It cannot locate individual explosions.

## From 71 island rows to 58 positions

[Kelly et al. (2024)](https://doi.org/10.1007/s00445-024-01744-6), Methods, Tephra collection, Fig. 2 and [Supplemental Table 1](../../sources/hunga-2022/land.csv) document ruler readings and known-area collections, generally on flat surfaces and with local replicates. Most sampling was in March. Column I reports total field thickness in cm. The reliability flag in L concerns **mass**. Column R selects reflectance calibration data. Keeping only R would lose useful observations. The authors report using 21 Tongatapu and 20 other records. We reproduce 41 selected rows but only 38 distinct coordinate pairs. Their calibration and this reconstruction share data.

Use D–E as printed. Our [workbook check](../../../benchmarks/hunga.py) retains 69 numeric rows at 60 positions, plus two more locations without a depth. Nine repeated rows in seven groups supply no extra likelihood terms. The ledger's `accepted_id` maps each duplicate to the representative, whose `adopted_cm` holds the single constraint. We use > and < in this derived field as minimum and ceiling indicators. [Fitting inputs](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/hunga-2022-airfall-fitting.csv) use minima at their endpoints. [Reported inputs](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/hunga-2022-airfall-reported.csv) preserve their role for one-sided scoring.

| Workbook rows | Evidence and adopted treatment |
|---|---|
| 6, Neiafu | No sample ID. Column I gives 0.01 cm. The authors call this a measurement and use it to approximate negligible ash in the linear calibration. T describes an incomplete roof dusting visible on 16 January until the first rain. No continuous thickness, collection area or equivalent-depth procedure is given. Retain the occurrence and test the numerical reading separately. |
| 7, HT1 | The 2.5 cm at Fuaʻamotu accompanies ash swept into a pile on grass. A pre-sweep local depth is uncertain. Hold as an occurrence. Test 2.5 cm. |
| 8–12, HT4–8 | HT6 has no depth. Keep the four field totals after reported rain. The text dates advance from 2022 to 2026 in successive end years. Preserve them literally. The expedition and [GFZ sampling account, §3.1](https://datapub.gfz.de/download/10.5880.FIDGEO.2023.014sdger/2023-014_Colombier-et-al_Data-Description.pdf#page=2) support the 2022 batch, with differing accounts of rain. Test the four together by omission. |
| 13, HT9 | No Kelly thickness. [Colombier et al. (2023), Sampling, p. 8](https://doi.org/10.1038/s41598-023-41639-8) report 2.7–3 cm mapped at the geology office and 1.8–2 cm at the airport. Without the original measurement keys both remain map comparisons. |
| 14–19, Haʻatafu and Kolovai | HT13 has 2.5 in I and a coarse 1.8 in the notes, likely washed. Prefer sheltered HT15, spanning its 2.5 comment and 2.7 field total. Use 1.5–2 once across wet HT18 and pad HT19. Count the HT23/24 roof once at 2.5. |
| 28–31, 57–58, 70–71 | Count the four quarry totals once at 2, wet and dry HT93 once at 2 and the protected boat HT125/126 once at 1. |
| 44, 61, 63 | HT76's overthickening supports a conditional ceiling of 1.5 under net accumulation. HT99 explicitly has 2 cm plus. At HT104 retain 2.8 as a minimum under net washing. Its 1.5 top ash is a component. Removing HT76, HT104 or all minima tests sensitivity to these judgments. |
| 65–66 | Use the stated 3.5 cm total at HT116a despite basal sampling. At HT117_tot use 4 as a preserved minimum under possible scour. See below. |
| 72–73 | HT128 and HT129 at the same Tonumea position give 3 and 4 cm in palm shelter. Retain the range once. Exposure, concentration and tsunami contacts are uncertain. |
| Other rows | Use I unless a documented conflict changes the interpretation. Poor sample quality, later cover, sand in a weighing sample and a roof gap merit caution. None establishes a specific correction. |

### Contacts that matter for phase reconstruction

At **HT117_tot**, Kelly I66 gives 4 cm while T66 says 4.5 cm in a soil section with coral sand and overlying ash. Do not infer 0.5 cm of sand by subtraction. Wu's sheltered Nomuka-iki section at about 20 m elevation was swept by tsunami 4. The arrival just before 05:45 UTC refers to Kanokupolu on Tongatapu. The distinctive setting and sample stem favour a match. Three surviving ash layers HT117A–C of roughly 0.5–1 cm each imply about 1.5–3 cm, a discrepancy even if the correspondence is correct. Neither that sum nor low coastal HT118, above a later tsunami deposit, can be added to the Kelly total. Prefer the explicit ash field assuming no net enrichment. Test a weak 1.5 cm floor and omission. Reopen with a section photograph, layer boundaries and the sampling key.

HT129A–B in the GFZ description straddle tsunami material. The 19 April date, island and sample stem fit row 73, yet the reported distance (63.4 km versus our 65.73 km) and sliced versus bulk collection leave a link unresolved. Wu describes a 0.5–1 cm stage at HT87A and HT129A and a 2–3 mm inter-tsunami layer near HT32. Neither a station-specific total nor an independent new position follows. [Wu et al. (2025), Extended Data Table 1](https://www.nature.com/articles/s41561-025-01691-7/tables/1) corroborates stage assignments. The later [Wu Appendix B comparison](PHASES.md) resolves these coordinate matches and supersedes the early station treatment here. [Paredes-Mariño et al. (2025), poster 3.3.22, p. 569](https://sa2025.iavceivolcano.org/content/uploads/sites/17/2025/06/abstractbooklet_20june2025.pdf#page=569) also place some ash below tsunami deposits. An ash-free basal contact at one section cannot establish absence across the islands.

## Seafloor records

**Include TM-6 Unit 4 provisionally.** [Chaknova et al. (2025)](https://doi.org/10.1029/2024GC011629), [Table 1 p. 6, Fig. 6 pp. 9–11 and §4.2.2 p. 15](https://nora.nerc.ac.uk/id/eprint/539352/), give a Tahi Moana push core at 20.682181° S, 176.1825° W in 2,230 m of water. Their central-core description gives 1 ± 0.5 cm and the specific unit account gives 1–2 cm. Span both with 0.5–2 once. The 15 cm probe average and 10 cm recovered column include current deposits. [WHOI cruise TN401](https://4dgeo.whoi.edu/webdata/OM/Jason/MDF/OM.Jason.tn401.txt) and [Beinart et al. (2024), Tables S1–S3](https://doi.org/10.1038/s43247-024-01411-w) locate dive J2-1413. The almost coincident bag sample corroborates the location only. We could not verify a separate push-core navigation fix.

The pale unlaminated cap has an abrupt change in sediment properties and almost no coarse bioclasts. This supports the authors' plume attribution despite a possible fine turbidite tail. Upper-core liquefaction, inclined contacts, incomplete settling before April and the possibility of current deposits shielding the seabed all weaken that interpretation. The published comparison with Kelly's map shares land evidence. At TC-3 the sampled unit is attributed to currents. The other probe and scoop records lack an isolated fall thickness. Apparent zeros at distant vents give no atmospheric detection limit.

**Defer the TAN2206 cap depths.** [Twelve tube records](../../sources/hunga-2022/cores.csv) at 11 stations link [Seabrook et al. (2023), Table S1 p. 1 and Fig. S1](https://doi.org/10.1038/s41467-023-43607-2) to [Clare et al. (2023), Tables S2–S3 pp. 38–43](https://nora.nerc.ac.uk/id/eprint/535788/1/ClareYeoetalScienceAAM.pdf) and [Nash et al. (2026), p. 4, Figs. S1 and S5 and Table S1](https://doi.org/10.1038/s41467-026-71658-8). These publications share cruise material. Match station and site together. The table flag records whether Fig. S5 shows distinguishable 1c at the **station**. Tube 087B has no separately established later log. An incomplete current base does not censor a measured cap.

Nash et al. identify probable contributions from both the atmospheric plume and particles suspended by submarine currents. Continued settling and loss during recovery could also reduce the recovered cap. Neither the atmospheric share nor a common direction of error is known. This later interpretation changes the use of the earlier numerical assignments. Keep the two most distinct thin caps, all nine older positive stations and seven conditional ceilings as separate challenges. The ceilings also assume correct older contacts. At 022 the later band may extend deeper than the earlier 0.5 cm pick.

| Stations | Checks against later logs |
|---|---|
| 022/16, 031/20 | 0.5 and 1 cm over sand. Strongest thin veneers. SW-20 has a comparable fine surface layer in the voyage account. |
| 036/22 | SW-64 has a distinct veneer broadly comparable with the earlier 4 cm pick. The plume fraction within it remains unclear. |
| 065/30, 090/23 | Earlier 4.5 and 7.5 cm caps extend below the thin veneer. At SW-80 some underlying fines are laminated. Assigning the entire 7.5 cm to primary fallout would include likely current material. |
| 095/24, 096/31 | 2 and 1.5 cm above current deposits. Both have a distinct veneer. Check the discrepancy between the SW-100 plotted contact and table depth before using the rest of that sequence. |
| 083/4, 087/21 | No clear later 1c. Preserve 3 cm and the paired 5.8 and 3.1. Use a single range for station 087 in the challenge. |
| 070/17, 076/18 | No recognized cap in Seabrook. At 070 an ash designation elsewhere does not isolate fallout. At 076 Clare gives 0–0.5 cm clay, equivalent to a 0.5 cm layer. Neither absence nor this conflicting pick enters the fit. |

Use Clare station coordinates after checking all 11 against the [TAN2206 operator report](https://niwa.co.nz/sites/default/files/TAN2206-Voyage-Report.pdf), operations pp. 37–43, 85–87, Appendix A pp. 96–103 and Appendix E pp. 178–180. Positions agree within decimal rounding. At 083 the operator supports −175.6472° over −175.6427° and at 065 latitude −20.3915° over −20.3917°. Nash's site 17 for station 076 conflicts with the operator's site 18. The 740 m listed for 076 in Clare matches the adjacent deployment. Station 076 was in 725 m at the same printed location. Other attempted multicorer returns and gravity core 024/16 yielded no additional separable primary thickness. Retain only the open article data.

## Search boundary and reopening evidence

We checked Hunga, HTHH, island and sample aliases, Tonga emergency updates, geological and eruption papers, the Lau Basin, receiving islands and voyage registers. Queries included efuefu, matolu, malaʻe vakapuna, dravusa, 火山灰, 海底, cendres, carottes and 통가 화산. [OCHA, 16 January p. 1](https://tonga-data.sprep.org/system/files/OCHA%20Tonga%20Volcanic%20EruptionFlash%20Update%202022_01_16.pdf) records a regional depth and ash occurrences at Vatoa and Ono i Lau. The [18 January clearance account](https://tonga-data.sprep.org/index.php/system/files/OCHA%20Tonga%20Volcanic%20EruptionFlash%20Update%20%233%202022_01_18.pdf) gives 5–10 cm with no surveyed runway point. [Mango reports](https://matangitonga.to/2022/01/25/62-survivors-mango-island-evacuated-safely-tongatapu) and [the Vavaʻu dusting](FOLLOWUP.md) lack station depths. Do not assign an island average to a village. Seek the original roof observations, preserved samples per known area or an intact surface with timing. The [field archive check](#kelly-archive-and-station-recheck) below resolves access to the original measurements.

KOPRI Araon BC01 and BC07 in Wu p. 4 combine flows and fall in beds under 3 cm at 90–110 km west. The roughly 17 cm BC06 and 115 cm GC03 sequences are partial. [IAVCEI 2023, abstract 1320](https://www.iavceivolcano.org/content/uploads/2021/03/iavcei-2023-book-of-abstracts.pdf#page=825) also leaves transport unresolved. Reopen with keyed logs or horizon-specific counts from these or the [2025 Investigator voyage](https://www.cmar.csiro.au/data/trawler/survey_details.cfm?survey=IN2025_V05). A new distal bed or reliably separated near-source plume cap has greater value than further duplicate regional reports.

Separate readers examined the land workbook, stage sequence, location controls, cruise evidence, later facies and airport reports. The land reading favoured retaining the nominal trace, with point readings at several conflicts. We retained the conflicts explicitly and tested the trace. Marine readers differed most on whether the two thin caps suffice for an atmospheric depth. The [paired tests](RESULTS.md) keep both interpretations available. These are development comparisons with known papers and shared sources.

## Kelly archive and station recheck

On 27 December 2026 we retrieved the [Kelly field archive](https://doi.org/10.5281/zenodo.10420518), [Hunga_LabFieldMeasurements.zip](https://zenodo.org/records/10420518/files/Hunga_LabFieldMeasurements.zip). Supplemental Table 1 is byte-identical to the publisher workbook. The archived data dictionary says 75 cases, but Hunga_Deposits has **71 populated records**, rows 6–76. Rows 77–151 are blank. The selected fields in A–E, G–I, L and R match [land.csv](../../sources/hunga-2022/land.csv) throughout. The deposit survey therefore supplies no additional field rows.

The dictionary describes L = 0 as an unreliable mass after loss to wind or water. There are 30 such flags, 30 reliable masses and 11 `nd`. This is evidence of possible redistribution. The flag does not quantify loss at the point of a thickness reading. Kelly still explicitly labels thickness at HT30 (T20) and HT60 (U39) as total despite L = 0. Retain the site decisions and the preservation caveat. The four rain-affected readings remain a [tested uncertainty](RESULTS.md). Supplemental Table 2 contains HT9 grain sizes, without a thickness.

| Newly checked crosswalk | Decision |
|---|---|
| [Wu S1](https://ars.els-cdn.com/content/image/1-s2.0-S0012821X26002244-mmc2.xlsx), rows 34–36 | HT1–3 coincide with Kelly row 7 at Fuaʻamotu. These are swept bulk samples from the same apron. [GFZ data description §3.1, p. 2](https://doi.org/10.5880/FIDGEO.2023.014) confirms three containers and calls both the airport 1.8–2 cm and geology office 2.7–3 cm mapped depths. Neither supplies an independent measured depth. The 2.5 cm in Kelly I7 lacks a clear pre-sweep contact. Keep occurrence only. |
| Wu S1 rows 5–6 | HT103B and HT107 coincide with Kelly HT103 and HT104 (rows 62–63) respectively. They record rafted Stage 2 pumice at the beach. Keep these out of the atmospheric fall. |
| Neiafu and Nomuka | T6 confirms an incomplete roof dusting at Neiafu, without area-equivalent thickness. HT6 on Nomuka contains foreign material in GFZ §3.1. No measured depth is supplied. These remain distinct from the [Nomuka-iki exposures](PHASES.md). |

DataCite searches for `Hunga ash`, `Hunga Tonga sediment`, `Nomuka` and `Tongatapu ash` led to an [impact report](https://doi.org/10.21420/tq6a-e207), an [agriculture thesis](https://doi.org/10.26021/15628) and [seafloor damage data](https://doi.org/10.48380/84n0-kc27). The report and thesis were unavailable in full on the checked routes. Reopen with keyed site sheets. Neither the damage records nor a Crossref search for `KOPRI Araon Hunga Volcano cores ash` supplied another separately measured primary cap. Web searches for `efuefu matolu Tonga Hunga Fuaamotu` and `통가 화산 아라온 화산재 퇴적층 코어` encountered search challenges. The lab archive was accessible, but the fitting and GIS zip requests returned 403. Reflectance, contour and model values do not qualify as field measurements.

| Archive component | SHA-256 |
|---|---|
| Hunga_LabFieldMeasurements.zip | `fc6ebf0c7871f7d11dfc823194c765e0bb9309a793d976132ac581fb8653ce4b` |
| Ash_Estimates_Compiled_README.txt | `26cda3833b93ba802bf431fb2a50206be73940fcfbdb16efac0df97a0b956bd2` |
| Supplemental Table 1 | `17c7be236b688f4248a9dd699eeb0c4d6ec5e8e364140e5377af4bc3982adb66` |
| Supplemental Table 2 | `3bac462c4e9db2988e8260be0b0d039d41f3935b41729f1e37226d7678e98b6c` |
