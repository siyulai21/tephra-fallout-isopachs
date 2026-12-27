# Calbuco field search and unresolved observations

Reviewed 14 December 2026 UTC. [Audit and numerical decisions](README.md) · [Sources checked against the table](../../sources/calbuco-2015/upstream.json)

The field search went beyond the two tables in the [Mingari archive](https://doi.org/10.5281/zenodo.7259531). It followed dataset identifiers and article references into publisher supplements, Argentine CONICET, Chilean and European institutional repositories, the UK National Geoscience Data Centre, DataCite, Crossref, OpenAlex and field-impact work. Search terms included Calbuco / erupción subpliniana de abril de 2015, espesor, caída de ceniza, isópacas, muestras, tefra, ashfall, thickness, deposit measurements, gravel, grain size and the case-specific names below. The [335-row ledger](localities.csv) covers the two complete feeds and the additional candidate lists specified in the audit. It does not claim an exhaustive inventory of all ash reports or unpublished surveys.

## What could most change this edition

1. **Recovered and cross-checked the original Van Eaton workbook.** After an earlier maintenance page, the [British Geological Survey accession](https://webservices.bgs.ac.uk/accessions/item/114389) supplied [Table S3 and a companion workbook](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources/README.md). The [independent comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/README.md) matched 163 rows and found 13 signed readings or ranges plus one different numeric endpoint. Verify the observation signs separately from preservation, disturbance and book-to-book differences. CAL093 and CAL112 especially need a unit and sampling-history check. The input reflects the later digital feed.
2. **KAL register recovered, 26 December 2026.** The [two Chilean theses](TEPU.md#chilean-station-registers) now supply 45 additional positions with thicknesses. Segura Acevedo Tables 30–31 skip KAL-18 through KAL-22. Keep the KAL-18/21 positions and their possible ties to C5 and T2 unresolved. [Namur et al.](https://doi.org/10.1093/petrology/egaa084) mention KAL21, but the accessible [repository copy](https://orbi.uliege.be/handle/2268/254710) lacks Supplementary Dataset 1. The [MINVU housing inventory](https://doi.org/10.71578/B34RJY) codes damage, material and location without bed thickness.
3. **Obtain Romero's 65-site list and measurement metadata.** [Romero et al.](https://doi.org/10.1016/j.jvolgeores.2016.02.027) §3.1 counts 26 public observations in Chile on 23 April, 21 Argentine distal sites on 24–26 April and 18 more sites in May and June. Its 65 unique Figure 1 labels are consistent with that total. The map and text differ in details of the sampling dates and counts elsewhere. Preserve the repeated CB42, CB45 and CB47 labels once each. The separate Figure 3 KAL22 inset name could be an alias. The study collected georeferenced reports, but Figure 1 lacks an explicit key to the later archive. Seek station-level coordinates, field photographs, depositional support and the trace convention at each site. The presence of a city name cannot resolve assignment to one station.
4. **Search upwind and across the Andes.** Check Chilean receiving areas near Puerto Montt, Los Lagos, Los Ríos, Biobío and Concepción, and Argentine ports, settlements and road transects near Neuquén, Río Negro, Junín de los Andes, San Martín de los Andes, Villa La Angostura, Paso Cardenal Samoré, Bariloche and Piedra del Águila. Explicit inspection area, collection duration and detection threshold could turn a trace or apparently negative observation into a bound. The absence of reports leaves most western and southern bearings open.

## Additional records checked

* **Romero sections.** [Eleven section records](../../sources/calbuco-2015/Romero-sections.csv) retain the printed layer sums, Figure 3 annotations and corresponding field descriptions. DF10 totals 57 cm at 5 km in Table 2 versus 3 km on the section. R-C4 gives 58 cm at 6.13 km. Similar depths cannot identify the same outcrop. DF05 gives 13 cm with a 14 versus 15 km discrepancy. DF08 components total 6 cm in the table and section, but the prose suggests about 6.5 cm. KAL18 and KAL21 have totals of 18.2 and 16 cm. CB20's half-centimetre at Paso Cardenal Samoré could coincide with several samples near the pass. DF07 has an explicit distance and azimuth. On 25 December 2026 we [linked DF02, DF06, DF08, DF09-1 and DF10](TEPU.md#five-field-sections-from-the-june-transects) to Figure 1B by ID for the 211-site primary edition. The remaining positions and possible repeats still need a field register.
* **Inlet cores and catchments.** [McNamara et al.](https://doi.org/10.1007/s00445-019-1270-4) supplements 1–3 supply catchment information, images and grain-size data. No replacement position for EN02 or quantitative separation of primary and transported material in inlet cores was established. Recheck the Llanquihue shoreline and Laguna Patas core order against original waypoint records.
* **Tepu and Frío valleys, revisited 25 December 2026.** [Romero et al. (2023)](https://doi.org/10.5027/andgeoV50n3-3650), Figure 2, Table 1 and §3.1 show T1–T7 and F1–F8. Table 1 gives clast diameters for fallout and thicknesses for currents. The repeated narrow fall symbols are unsuitable for measuring beds. The [T5 review](TEPU.md) recovers 16 and 40 cm at the same sectioned tree from p. 336 and the Fig. 9B caption. These observations enter the 211-site primary edition. The other 14 logs remain unquantified for airfall.
* **Lake and aquatic records.** The [Nahuel Huapi biofilm thesis](https://hdl.handle.net/11336/83740) Table 2.3 and April 2015 results concern different temporal supports. Cordón Caulle 2011 deposit depths and Calbuco stream suspended solids cannot be combined as Calbuco beds. [Salgado et al. 2024](https://hdl.handle.net/11336/243052) focuses on nautical recommendations following the earlier port study. The [Guillelmo record](https://hdl.handle.net/11336/240283) includes a February 2015 event predating the eruption. [Alerce glacier](https://hdl.handle.net/11336/121340) has multiple accumulation years and remobilized ash, without a demonstrated single-event thickness for this table.
* **Impact and atmospheric studies.** [Hayes et al.](https://doi.org/10.1186/s13617-019-0087-3) reuses field surveys. Town clean-up quantities include remobilization and a changing collection area. The [timber housing dataset](https://doi.org/10.17632/hwpnvmrgff.1) tabulates properties and damage without a separate series of measured beds. [Lidar observations](https://hdl.handle.net/11336/46494) constrain atmospheric loading. Deposition model estimates, optical depth and inverse reconstructions would import assumptions into a field input.

## Interpretation checks

The underlying surveys already inform published bulk estimates. Romero reports 0.267–0.277 km³ across its methods (manuscript lines 338–339). Van Eaton estimates 0.58 km³ and discusses uncertainty of about 0.28 km³ from compaction, wind and calculation choices. Both address the two main pulses, but their overlap and shared uncertainty rule out a simple validation against either estimate. Inspect the locations and volume effects of changed field decisions, especially the 0.1 mm convention, the northernmost observation, the proximal maxima and the thicker Argentine secondary deposit. The [sensitivity script](../../../benchmarks/andes_calbuco_sensitivity.py) fixes these comparisons before evaluating the model.

## Layer and locality checks, 27 December 2026 UTC

The [ten revised KAL assignments](TEPU.md#layer-identifications-at-ten-undivided-kal-sections) come from matching level-specific samples to the Chilean field tables. Searches in OpenAlex included `espesor Calbuco 2015 ceniza`, `Calbuco "abril de 2015" depósitos caída pulso` and `Calbuco 2015 pulse tephra thickness`. DataCite returned no records for `calbuco ashfall thickness 2015`. OpenAlex rate-limited the follow-ups on Los Ulmos and 30 April at Cochamó.

* [Sánchez et al. (2024)](https://doi.org/10.5027/andgeoV51n2-3651) describe field measurements in §4. Table A2 lists 25 geosites. At VC19-09 (703274 E, 5426297 N, WGS84 zone 18S) they report a shed collapse and a visible 2015 accumulation at a fence. At VC19-22 (702838 E, 5423863 N) 2015 tephra covers a lava front. Neither entry gives a fall depth. Seek the fence excavation log and original field sheets. At VC19-02, 06, 08, 21 and 23 the authors describe multiple deposits. Section heights and counts cannot isolate a 2015 fall bed. None of the other entries yields a discrete thickness either.
* [Namur et al. (2020)](https://doi.org/10.1093/petrology/egaa084), p. 3, include both fall and current samples under KAL. Their January 2016 specimens lack a layer correlation. The KAL21 mention alone cannot locate a thickness. The [McNamara land comparisons](https://doi.org/10.1007/s00445-019-1270-4), pp. 5–6, assign the four visible levels to EN02. They give no such log for nearby KAL-12. Keep those records separate.
* At [Lago Frías](https://doi.org/10.1111/bor.70083) the abstract identifies the prominent Calbuco bed as 1893. The publisher did not serve the article here. No 2015 reading follows from the 1960–2019 varve chronology alone. No new 30 April thickness emerged in these checks.

## Receiving areas and section logs, 27 December 2026 UTC

Rechecked the original station tables and logs for the [common A–D register](TEPU.md#bed-measurements-and-the-disputed-pulse-boundary). OpenAlex and DataCite searches included `Calbuco 2015 tephra Llanquihue site`, `Calbuco 2015 ashfall Nahuel Huapi`, `Calbuco Reloncaví 2015 tephra core` and `Calbuco Cochamó tefra 30 de abril 2015`. OpenAlex follow-ups included `Calbuco 2015 estratigrafía eruptiva volumen involucrado` and `Calbuco erupción abril 2015 depósitos tefra espesor ceniza`. DataCite returned no additional station list.

* [Gadea and Caballero (2024)](https://doi.org/10.30550/j.agl/1906), pp. 138–140, Figs. 3–4, distinguish the plume over Encarnación and visible particles at Posadas from a measured deposit. No Paraguayan fallout thickness was reported. The mapped Ash3d cloud is atmospheric. [Vergara-Jara et al. (2021)](https://doi.org/10.5194/os-17-561-2021) remains an offshore lead for the southeast Pacific and southwest Atlantic. The article endpoint refused access. No thickness follows from a phytoplankton response.
* [Vander Auwera et al. (2021)](https://doi.org/10.1007/s00410-021-01803-7) include KAL20A among petrological samples. No KAL-18 or KAL-21 field thickness and position pair was established. Rechecked the Namur article route without retrieving the station supplement. No separate 30 April bed was recovered.
* The [Nahuel Huapi coastal thesis](https://doi.org/10.35537/10915/75828), pp. 149–152 and 159–160, identifies the 2015 fall in the top 2 cm of TOT90217 in Brazo Rincón. The separate annex concerns Laguna El Trébol among other locations. It supplies no second T5 thickness at this core. OpenAlex searches for `"TOT90217"`, `"Pireco" "2011" "Brazo Rincón" geología Calbuco 2015` and `Brazo Rincón testigo sedimentario Totoral Calbuco erupción Delménico` found no later independent measurement of the bed. The paper by [Losano et al. (2024)](https://doi.org/10.1002/dep2.274) also discusses Totoral but its measured 2022 core is in the Las Piedritas prodelta.

## Crosswind and offshore checks

On 27 December 2026 UTC we rechecked the [two transects](ROMERO.md#crosswind-profiles)
and the 47 distal labels against earlier exclusions. Keep the two revised
sections at their original positions and depths. No extra station emerged
from the following checks.

* CONICET Digital queries included `Calbuco tephra`, `Calbuco erupción ceniza`,
  `Calbuco 2015 San Martín de los Andes`, `Calbuco ash samples 30 April`,
  `Calbuco erupción Puelo` and `Calbuco estratigrafía depósitos`. DataCite
  returned 12 records for `Calbuco tephra`, including repeated versions,
  the earlier housing and clean-up studies and [Watt's 2010 thesis](https://doi.org/10.5287/ora-qzmygz1yg).
  The [Lago Frías data description](https://doi.org/10.1594/PANGAEA.992634)
  attributes the 1 cm volcanic bed to 1893. Its 53 cm bed is a 1960 mass
  movement. Neither records a thickness for 2015 or Cordón Caulle 2011.
  OpenAlex and Crossref rate-limited broader text searches.
* The previously unavailable [Vergara-Jara et al. (2021)](https://doi.org/10.5194/os-17-561-2021),
  pp. 562–563 and 571, describe the southern 30 April fall, measurements at
  stations A–C in Reloncaví Fjord and mixed delivery by rainfall and runoff.
  They explicitly lack direct ash deposition per unit area there. The
  Petrohué basin maximum of 50 cm has no station tie. None of the three
  stations yields a bed or a threshold for either the main falls or 30 April.
* The [Bristol copy of McNamara et al.](https://research-information.bris.ac.uk/ws/files/183272212/McNamara_2019_Calbuco.pdf),
  Table 1 and pp. 6–8, reaffirms the four units in LQ02 and LQ03. The
  prose and table disagree about which core has four versus five subsamples.
  The shared 13 cm table totals stand. The two thick inlet cores LPT07
  and LPT08 contain organics and lake sediment. The grain-size profiles in
  LPT01, LPT05, LPT06 and TLS03 cannot establish individual layer depths.
  No separate new KAL-06, KAL-12 or KAL-26 measurement was identified.
* [Romero et al. (2021)](https://doi.org/10.1016/j.jvolgeores.2021.107281)
  include 2015 in a historical survey within 16 km. [CONICET](https://hdl.handle.net/11336/208330)
  restricted the files, [Auckland](https://hdl.handle.net/2292/57402)
  supplied metadata and the library search yielded no full copy. Seek
  original section coordinates and compare against CALRO and the KAL
  records before using a 2015 thickness from that survey.
