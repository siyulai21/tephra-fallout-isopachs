# Mount St. Helens · 2015 and 2018 soil sections

[Site decisions](cutler-sites.csv) · [Full crosswalk](cutler-review.csv) · [Reported depths](https://github.com/siyulai21/tephra-fallout-isopachs/blob/21b711e583f92485311db9a3957161a497ab3cd6/data/inputs/mount-st-helens-1980-cutler-reported.csv) · [Phase register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/21b711e583f92485311db9a3957161a497ab3cd6/data/inputs/mount-st-helens-1980-phases.csv) · [Earlier preserved beds](preserved-beds.md)

The 269-site survey adds **52 conditional minima** to the [217-site edition](https://github.com/siyulai21/tephra-fallout-isopachs/blob/815f20d49435d62e877b513f346eacced81519de/data/inputs/mount-st-helens-1980-chatcolet-reported.csv). These measurements describe surviving local patches of the **18 May 1980** fallout. They give lower bounds on the original fall only if compaction and loss at least offset local concentration, later ash and incorporated sediment. The field teams preferentially sampled sites favourable to preservation. Local enrichment and a bias towards finding thicker patches could violate that assumption. See the omission tests below.

## Rechecking the source

On 27 December 2026 UTC we compared the original [workbook](../../sources/mount-st-helens-1980/Cutler-thickness.xlsx) and [glass data](../../sources/mount-st-helens-1980/Cutler-geochemistry.csv), Nick Cutler (2020), [Mendeley Data v1](https://doi.org/10.17632/xczg45yfh9.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with [Cutler et al. (2020)](https://doi.org/10.1016/j.jvolgeores.2020.106883), [author manuscript](https://nora.nerc.ac.uk/id/eprint/527558/1/1-s2.0-S0377027319305773-main.pdf), SHA-256 `63d831dab754dff90b97accdedea128e521d6e6ff74bdf215258d1361a963130`. The original audit asked which observations measured the fresh deposit. The later [review](preserved-beds.md) accepted five soil sections with individual analyses in the glass file. Two further lines of evidence support extending that treatment.

1. **The typeset assay key.** In Appendix A, Table A.1, pp. 26–29, bold site labels mark material analysed geochemically. On p. 27 the 12 positive bold entries match the number of accepted MSH1980 samples in §3.2. Bold alone does not show a positive result. UA 3188 and 3189 are bold with zero thickness. The table lists the values retained for layer modelling after older and mixed material was screened out (§§2.3, 3.2). Preserve the five earlier entries, add five more and set aside the two near-vent sections. The five additions have a published assay flag and a retained bed, without individual analyses in the plotting file. Confidence in the sample match is lower than for the five direct joins.
2. **Independent field identification.** Sections 2.1–2.3 and 3.1, pp. 4–8, describe recognition of a shallow, distinctive bed by stratigraphy, colour, grain size and pumice. The teams screened locally flat sites for disturbance and opened test pits. Team NAC recorded one mean per sampling location from three to nine sections. For field-only records use the authors’ positive correlations in Table A.1 provisionally. The observed Quincy Lakes transect, the Ritzville maximum and a preserved layer beneath vegetation support the regional identification. No chemical confirmation is implied for any NAC row. Misidentification is a real risk along the margin, especially for very thin beds.

| Workbook rows | Sites | Decision |
|---|---|---|
| 2–44 | WHI, 3*, LTM, OAK, PAC, WP, TUR, REV, LAM, GOO, SEE, CRA, 4*, QUI | Use 40 positive NAC means from 2018. Omit null LTM004, QUI001 and QUI002. PAC003-4 has one published location, mean and SE. Retain that single support. |
| 45–64 | GP01–20 | Hold the 2015 forest series. The authors identify local over-thickening at proximal sites (§4.1), without a reliable partition of affected stations in Table A.1. Forest trapping, topography and overlap with the earlier traverse complicate a lower bound. GP01 is 68 m from ASW6_24_13. |
| 65–71 | R01–07 | Seven 2015 Ritzville means beneath vegetation, 21–44 mm. Distinct from the earlier Gough fields. |
| 72, 76, 81, 82, 85 | UA 3165, 3169, 3183, 3184, 3187 | Add the 30, 10, 17, 11 and 8 mm MSB beds, respectively. UA 3187 extends the soil series into Montana. |
| 73–75, 80, 84 | UA 3166–3168, 3180, 3186 | Keep the five existing sections once, including the 0.25 mm reading. |
| 78–79 | UA 3172, 3173 | The 20 and 165 mm readings lie 15.76 and 19.02 km from the vent. The authors flag the inner 20 km for blast disturbance, lahars, flows, erosion and steep relief (p. 11). A glass match cannot isolate the preserved airfall there. Seek site logs. |
| 77, 83, 86–87 | UA 3170, 3185, 3188, 3189 | No preserved bed measured. No bound on the fresh fall. |
| 88–142 | 55 borrowed USGS records | No new stations. The [original reconciliation](README.md#comparing-the-preserved-layer) resolves JD1 and JD21. |

On sheet *MSB thickness data* use D and E for latitude and longitude, F for mm divided by ten, rounded to six decimal places in cm to represent repeated fractions. Column G is a standard error of the local measurements. It supplies neither contact bounds nor uncertainty on the original fall. The ledger gives the nearest of all 217 earlier positions by WGS84 geodesic. PAC002 lies 131 m from RBW-050. CRA002 and CRA003 are only 20 m apart but have separate reported positions, means and standard errors. Do not combine adjoining pits across station IDs, replace fresh measurements or sum across survey dates. The thinning tests below assess the effect of clusters.

## Which phases and how much of the bed?

Retain one undivided row per new location. The ash described in §§3.1–3.2 and Figs. 3–5 may include the airborne blast, sustained Plinian column and co-ignimbrite plumes. The authors found blast glass in the analysed MSH1980 samples and singled out UA 3180 as blast alone. For the five new MSB beds, plausible mixtures remain ambiguous. Leave the 47 NAC phase memberships unresolved. No thickness split between A3, B, C or D follows from glass abundance or grain size. No delayed canopy release, ground surge, later eruption or interpolated contour enters as a separate phase.

All 52 entries are partial. Distal sharp contacts are described collectively in §4.1, while §3.1 reports metre-scale discontinuity. Neither the presence of cover nor a nonzero mean demonstrates complete local preservation decades later. The eruption model fits the minimum at its reported value and evaluates withheld minima separately as exceedances.

[Cutler et al. (2021)](https://doi.org/10.1007/s00445-021-01469-w), pp. 3–5, Figs. 1–4, [Newcastle archive](https://doi.org/10.25405/ncl.34427877), file 70014540, revisit 13 locations sampled in August 2015. They describe cutting out the ash after removing litter or a 6–20 mm distal biocrust. Their 39 grain-size samples are replicates, and the biocrust thickness cannot be counted as ash. The proximal GP08, 09, 11, 12, 14–16 and 18 sample comparisons identify grain-size differences without unique phase depths. The December 29 review below revisits the earlier [Online Resource 4 assessment](README.md#comparing-the-preserved-layer) using the full 2018 manuscript.

The [earlier search](reinspection/SEARCH.md) covers the full 1980 traverse, original logs, accumulations at towns and lake cores. The [Skille group transcription](../../sources/mount-st-helens-1980/reinspection/skille-1983.csv) includes multiple years and depth categories. Retain the three previously located lake beds. No extra position can be recovered from a group mean alone. The [component audit](preserved-beds.md) remains applicable to the earlier layers. Direct field logs for the two near-vent UA sections and a station-specific trapping diagnosis for GP01–20 would resolve the largest remaining questions in this series.

## Ritzville means and Gifford Pinchot contacts, 29 December 2026

[Cutler et al. (2018), *Tephra transformations*](https://doi.org/10.1007/s00445-018-1251-z), [Edinburgh accepted manuscript](https://www.pure.ed.ac.uk/ws/files/75512092/75511960._Dugmore.pdf#page=49), Table 2, reports the August 2015 mean bed thicknesses to 0.1 mm. The [2020 paper](https://doi.org/10.1016/j.jvolgeores.2020.106883), §§2.1–2.2 and Table A.1, reuses the 2015 survey. All seven Ritzville IDs, latitudes, standard errors and nearest-mm means agree. The [workbook crosswalk](cutler-sites.csv) preserves the later rounded numbers. Retain its positions, including R02 at −118.62556° versus −118.62557° in Table 2, a difference of about 0.76 m. Use the earlier tabulated means divided by ten for the [current bounds](../../inputs/mount-st-helens-1980-freezer-reported.csv). This refines six values by 0.03 cm each, well within the sampling errors. The additional digit preserves the source arithmetic without implying submillimetre accuracy.

| Site | Workbook row | 2020 mm | 2018 mean mm | SE mm | CV % | Minimum cm |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 65 | 32 | 32.3 | 3.0 | 16 | 3.23 |
| R02 | 66 | 44 | 43.7 | 0.9 | 3 | 4.37 |
| R03 | 67 | 39 | 39.3 | 1.2 | 5 | 3.93 |
| R04 | 68 | 36 | 35.7 | 1.2 | 6 | 3.57 |
| R05 | 69 | 34 | 33.7 | 1.2 | 6 | 3.37 |
| R06 | 70 | 21 | 20.7 | 3.9 | 33 | 2.07 |
| R07 | 71 | 31 | 31.0 | 1.7 | 10 | 3.10 |

The 2018 manuscript (lines 234–251, 269–273, 325–331, 500–521 and Fig. 6b) reports a fine pale-grey layer at all seven stations under a biocrust. Both contacts were sharp in most cases, with no station key for the exceptions. R06 has especially variable replicates. Even a sharp surviving contact can postdate initial loss or compaction. The authors infer rapid stabilization and limited losses (lines 432–440), without a full contemporaneous log at any of these pits. Retain each station's preserved mean as a conditional minimum on May 18 fallout assuming no net enrichment and the whole section as partial. Neither contact clarity nor the single distal mass loading at R05 resolves an eruptive phase.

The nearby 4.2 cm fresh record cited from IAVCEI (lines 378–382) is consistent with JD_UNKNOWN1, line 126, already included 13.23 km from R01. The paper gives no ID for that comparison. Do not add it again or apply the regional 80% retention estimate to individual pits.

For Gifford Pinchot, lines 253–264, 312–323, 378–384 and 484–490, Table 2 and Fig. 5 distinguish units at specific sections. GP03 was reworked and GP04 lacks a recognized B. GP05 shows A, B and C above the 1980 substrate, while GP19 has an unassigned unit. The figure scale needs independent confirmation. For instance, the GP01 ash column alone spans nearly nine tenths of the 40 cm scale bar, about 36 cm compared with 18.17 cm in Table 2. Relative bar heights cannot resolve possible canopy redistribution or a July 22 contribution. Hold the forest stations pending the original pit measurements and evidence separating May 18 fallout from local accumulation.

**Current SPS sensitivity.** Relative to the [rounded register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/81bda68cd4973c79efbc7c21a822424277400864/data/inputs/mount-st-helens-1980-phases.csv), the correction moves single-field volume from 1.13789 to 1.13778 km³ and joint volume from 1.00183 to 1.00179 km³. Omitting all seven Ritzville sections to allow for enrichment gives 1.12495 and 0.98442 km³ respectively. Block holdout mean absolute log error for measured sections changes from 1.30128 to 1.30124. The minimum loss falls from 0.37507 to 0.37487. At R02 the section field still predicts only 3.10 cm against the conditional ≥4.37 cm.

## Sensitivity of bulk fallout volume in the 269-site edition

Keep the same SPS method, no extra weights, and vary only which new measurements enter. The 385 × 1,440 polar grid reproduces the released total. A spacing check visits the new records in sheet order and skips any within the stated radius of an earlier or already retained point. No nearby records are averaged.

| Survey | Sites | km³ |
|---|---:|---:|
| Previous | 217 | 0.9701 |
| Full | 269 | 0.9353 |
| Omit 47 new field-only NAC records | 222 | 0.9658 |
| Omit five additional MSB records | 264 | 0.9291 |
| Omit seven Ritzville means | 262 | 0.9048 |
| Omit PAC and WP | 264 | 0.9420 |
| Omit new beds thinner than 8 mm | 263 | 0.9489 |
| Omit PAC003-4 | 268 | 0.9370 |
| 250 m screen | 261 | 0.9466 |
| 1 km screen | 259 | 0.9485 |

The 8 mm check tests the high end of the authors’ approximate 5–8 mm fresh preservation threshold against surviving bed thickness. It is a stress test only. At a coarser 193 × 720 grid the full value is 0.9345 km³. Omitting each of the 52 new observations individually on that grid gives 0.9295–0.9409 km³, with the extremes at R02 and CRA002. The larger shifts come from the choice of survey group. The visible 0.5 cm outline contains only 192 of 269 sites. Use caution outside the measured corridor.
