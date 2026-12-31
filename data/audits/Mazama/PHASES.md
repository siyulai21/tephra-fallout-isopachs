# Mazama field sections, Saanich Inlet drill sites and inland ash beds

[Upper Hogarth Lake, Alberta, and Dufurrena Ponds, Nevada](CORE-LOGS.md#upper-hogarth-lake-and-dufurrena-ponds) add conditional ceilings of 3.1 and 46 cm. Neither core resolves individual pulses. The [survey](../../inputs/mazama-rainier-guide-reported.csv) now covers 455 positions and the [phase register](../../inputs/mazama-phases.csv) contains 668 readings at 464 sections.

[Layer O on Glacier Peak](README.md#layer-o-on-glacier-peak) adds four local totals with no resolved pulse. The two measurements, one interval and one ceiling bring the register to 614 rows at 410 sections.

[Banff area, Alberta](BANFF.md) · Four buried beds brought the survey to 396 sites and the register to 609 readings at 405 sections. Only the Cascade profile has a local magnetite check on the lower layer.

**Current primary survey** · [Sites and holdout scores](../../../eruptions/mazama/README.md) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#mazama)

The [four distal records](LAKE-TRANSECT.md) extend the [preceding survey](SYCAN.md) to 605 readings at 401 sections. The two lake ceilings assume retention of the initial fall. In particular the 85 cm enclosure at Beauvais Lake revises the 26 December decision below. The pulse at each of the four sites remains unresolved.

The [Deschutes County profiles](DESCHUTES.md) add three conditional ceilings to the preceding [Oregon soil survey](OREGON-SOILS.md). The subsequent [Paulina](PAULINA.md) and [Blue Mountains](BLUES.md) surveys add nine and twenty complete local packages by inference. The [Kweo pit](KWEO.md) and [Washington and Alberta cores](PEAT-CORES.md) add four more. Two more [preserved minima](TWO-RIVERS.md) bring the register to 593 readings at 389 sections.

In the earlier Section 5 comparison, assigning the residual bed to UPU changes the [joint sum](../../../eruptions/mazama/README.md#joint-sps-by-phase) from 181.97 to 182.09 km³. Measured package loss over 282 held-out predictions falls from 0.830 to 0.828. The 49 measured section predictions retain block loss of 1.444. The principal survey and single-field estimate are unchanged.

[Eleven Glacier National Park logs](GLACIER-BOGS.md) extend the distal survey with two measured beds and nine conditional ceilings.

The [Mount Rainier logs](RAINIER.md) add five layer O localities and relocate the McNeeley section. Use the 5–6 cm field interval there. That edition of the [phase register](../../inputs/mazama-phases.csv) had 552 rows.

The earlier comparisons below retain their original targets and methods.

**[Previous map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/2d6c31bc630db1ad4f19b26f5d083991d1cfc515/eruptions/mazama/README.md)** · Angular Reach with regional flanks · 323 sites · **98.765 km³** of bulk fallout

Removing the [mislocated shelter record](#paisley-cave-2) lowers the range count by one. The 30 cm primary minimum at [section 104](#youngs-sampled-horizons-and-the-reworked-cap-at-section-104) remains in the survey. The median there is 32.0 cm. The Montana and Idaho upper limits still assume local retention.

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 1.869 (49) | 88.7% | 0.669 (131) | 0.182 (114) | 2.946 (29) |
| Quadrants | 2.333 (49) | 78.3% | 1.223 (131) | 0.108 (114) | 3.482 (29) |
| Outer distance band | 1.510 (20) | 95.0% | 0.561 (2) | 0.220 (51) | 2.729 (8) |

[Previous regional-flanks fit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0d2f0c4bbe7496bca4f0e589a4bd1d0084c9e382/eruptions/mazama/results/angular-reach+regional-flanks/README.md) · 98.039 km³. Compare losses within each observation type. The samples can change when the outer distance band is redrawn.

The [phase table](../../inputs/mazama-phases.csv) has **541 readings at 337 sections**. It retains 302 of the [304 earlier climactic records](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/Mazama_young_centroids.csv), nine additional Young sections, two marine sites, one trench, five Montana exposures, [13 Idaho cuts](#idaho-ash-beds) and five additional Rainier logs. The [published map](../../../eruptions/mazama/README.md) targets climactic fallout. The [30 m fen boring](#round-meadow-pumice-and-the-excluded-fen-boring) drops out. The wider field sequence also contains possible precursors. Keep the two inputs separate.

## Which units can be reconstructed together?

[Young (1990)](https://ethos.bl.uk/OrderDetails.do?uin=uk.bl.ethos.315541), pp. 74–97, describes a basal ash bed (BAB), lower pumice (LPU), divider ash (DAB) and upper pumice (UPU). CIA denotes airborne co-ignimbrite ash. [Buckland et al. (2024)](https://doi.org/10.30909/vol.07.02.853869), Fig. 7 and §6, distinguish two possible precursor eruptions in LPU. This register uses Young’s field names. It makes no east or north lobe assignment by bearing. Llao Rock and Cleetwood stay outside the register.

| Observation | Count | Treatment |
|---|---:|---|
| BAB, LPU, DAB, UPU | 56, 98, 49, 118 | Each constrains its own field, including eight ash ceilings. |
| Joined LPU+UPU | 6 | A single observation of the two pumices. Both ash units and the later cap remain separate. |
| CIA | 2 | Newberry supplies a conditional minimum. The Mount Bachelor contact is disputed. |
| Unseparated distal fallout | 189 | The [joint reader](../../../docs/methods/joint-phases.md) assumes totals by default. A complete local bed does not establish the presence of all five units. |
| Other local components | 18 | The Newberry sand has two possible contributors. The other 17 correlations remain unknown. Keep the upland beds at Antelope Unit, Huckleberry Springs and South Ice Cave out of assumed totals. See the [site ledger](LOCALITIES.md). |

For a resolved-bed analysis use `--no-undifferentiated-as-total`. The five labels give 328 usable observations under that setting. Only **one** CIA reading is secure enough for assignment, insufficient for a separate fitted field. A four-bed analysis must first omit CIA and must exclude unseparated beds that could include later ash. A climactic analysis must also resolve the lower pumice chronology. See the [window comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/phase-fields/mazama/README.md).

## Reading the sections

* The [Appendix transcription](young1990-appendix1.csv) reproduced all 295 lines from the [archived edition](../../sources/mazama/source-manifest.csv) using the [extractor](extract_young_field_tables.py). Use the **Th** columns on PDF pp. 315–320 and the key on printed p. 299. MP and ML describe clasts. A plus is a minimum, a less-than sign gives a ceiling. A blank, printed zero or T (thin or reworked) supplies no positive thickness. The [marker register](young-marker-review/section-register.csv) and [numbered crops](young-marker-review/README.md) give positions and alternate registrations.
* Of 138 sections, 115 contribute 314 rows. Sections 79, 84 and 102 add 1, 7 and 13 cm of basal ash. Sections 86, 135, 136, 146, 147 and 149 add joined pumices of ≥1,200, 1,000, 60, ≥500, 550 and ≥300 cm. Section 135 also has 7 cm of basal ash. Count J once even if repeated in both tables. Twenty sections have no usable Th reading in these four units. Retain the duplicate safeguards on 47, 103 and 128.
* [Buckland S1](../../sources/mazama/buckland2024-s1.xlsx), samples MZ18061, 065 and 088, supplies 44 cm UPU and 12 cm LPU at Mount Bachelor and 35–40 cm UPU at Upper Kirk Road. The latter excludes 20 cm of slope cover. The [2020 photograph](https://doi.org/10.1007/s00445-020-1362-1), Fig. 3a, gives 7.6 cm of fine ash at Bachelor. Keep its assignment ambiguous given the [contact discrepancy](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/phase-fields/mazama/CONTACTS.md#mount-bachelor). No additional 64 cm total enters.
* At Newberry, Young pp. 94, 130–131 describes 30–40 cm of underlying pumice across the three medial exposures, then 7 cm of dark sand and 3 cm of vitric ash at this exposure. Young identifies both co-Plinian and early co-ignimbrite material as possible contributors to the sand. Keep the local name and mark its attribution ambiguous. Only the cap with 33% mafic scoria constrains CIA. The coordinate locates the caldera. Do not copy the shared range to a different Bachelor pit or a guessed Fort Rock station. The Fort Rock cap (1.5 cm) and Elkhorn homogeneous ash (20–22 cm) still lack unique locations in the [other sections](additional-localities.csv).
* [Cummings et al.](https://doi.org/10.4236/jwarp.2014.619158), pp. 1764–1766, place the local lower pumice at Wilshire within UPU. Retain ≥87 cm. Section 2.1 (p. 1764) correlates both local divisions with Young’s UPU. The Section 5 piezometer in Fig. 9 (pp. 1769–1770) preserves approximately 150 cm after erosion of most of the local upper unit. Keep C2014-SEC5 as one UPU minimum in a partial section. No such tie is assumed for Gold Lake, North Twin or the [other local components](BOUND_REVIEW.md). The [Kootenai section](DATED_SECTIONS.md) preserves BCV1 and BCV2 separately at 1.5–2 and 0.5–1 cm. BCV3 has no thickness. The 2 cm minimum on the combined target stays in the principal survey only.

### Young’s sampled horizons and the reworked cap at section 104

**Section 104.** [Young (1990)](https://ethos.bl.uk/OrderDetails.do?uin=uk.bl.ethos.315541), Fig. 4.14 and pp. 161–162 (PDF pp. 174–175), separates three intervals in the 43 cm upper pumice of Appendix 1c. The thickness axis gives heights above the base, with breaks at **10 and 30 cm**. Young interprets the lower two layers as primary fallout. He reports that the ashy top lacks the vitric enrichment expected in co-ignimbrite ash and interprets it as strongly reworked airfall. Appendix 6 lists this top separately, and Appendix 7g and 7h distinguish the ashy sample from the better preserved pumice.

Retain **at least 30 cm** once at Y1990-A104, comprising 0–10 and 10–30 cm. Omit the 13 cm cap, whose original contribution cannot be recovered. Keep 43 cm in the [raw transcription](young1990-appendix1.csv), the historical release and the map register. The 4 cm LPU and 0.5 cm DAB at the same site remain disjoint in the wider field sequence. The principal limit continues to use UPU alone. The fit uses the 30 cm endpoint.

**Station evidence.** Cross-checked 53 existing bed records at 35 sections against the original [source edition](../../sources/mazama/source-manifest.csv), including the correction above. The phase table now identifies sampled subdivisions in the reference field. Site numbers below are Young’s Appendix 1 identifiers, with site 3 corresponding to Y1990-A003. Grain sizes, component percentages and sampling heights supply evidence of unit identity and preservation only.

| Unit | Sites | Evidence and decision |
| --- | --- | --- |
| LPU | 3, 4, 6, 12, 24, 25, 42, 70, 73, 85, 88, 92, 94, 96 | Appendix 6 (PDF p. 342) assigns the northern lobe directly. Appendix 7d (PDF pp. 347–350) distinguishes lower and upper samples at 3, 4, 12, 24 and 85 from whole-unit specimens elsewhere in this group. |
| LPU | 31, 45, 54, 58, 65 | The same register assigns the eastern lobe. It gives both divisions at 45, whole-unit material at 31 and basal material at 54, 58 and 65. |
| LPU | 15, 16, 107 | Young p. 151 places 15 and 16 between the lobes. The basal specimen at 107 has no lobe label. Keep one LPU reading per site. |
| UPU | 3, 4, 5, 6, 12, 14, 15, 25, 30, 44, 45, 50, 58, 65, 70, 73, 85, 96, 99, 104, 105, 107 | Appendix 6 (PDF pp. 340–341) and Appendix 7f–h (PDF pp. 352–359) record layer identity, combined sampling and bulk material. Asterisks mark undivided units. Keep 5a and 5b as supporting samples only. The intra-Plinian flow at 107 is listed separately and supplies no extra fall. |
| DAB | 1, 3, 6, 85 | Young pp. 151–153 and Appendix 7e record each entire divider bed. No independent depths separate the vitric and lithic parts. |
| BAB | 16, 33, 46, 59, 102 | Young pp. 145–147 and Appendix 7c describe fine, sorted ash at 16 and 59 and coarse lithic-rich fall at 46. At 33 field signs of reworking may affect grain size but give no direction or amount of thickness bias. Young considers a flow origin unlikely at 102 despite poor sorting. The different, potentially flow-derived sample at 107 has no BAB thickness in Appendix 1b. |

The five-layer log at 3 and the well-preserved uppermost pumice at 14 (pp. 157–159, Figs. 4.11–4.12) establish internal stratigraphy. Even near the top of layer 1 they do not demonstrate survival of the later fine ash. Young describes surface disturbance, erosion under ignimbrite and loss of medial ash where younger material did not promptly bury it (pp. 48–50, 88–94, 155). These sections remain partial. Preserve the original field unit labels across lobes and avoid extrapolating the 19 explicit lobe assignments by azimuth.

### Round Meadow pumice and the excluded fen boring

[Weatherford (2015)](https://web.pdx.edu/~i1kc/geolinq/thesis/texts/245-Weatherford-2015.pdf), pp. 4–5, explicitly correlates **both** local pumice divisions with Young's upper pumice. Young's lower pumice is absent here. Page 38 describes erosion and a lag of lithics and crystals above residual fall. Apply `UPU`, `single_phase` and `certain` to the eight retained intervals below. This identifies which phase the accepted primary component belongs to. Whether all the material in that interval is in place remains conditional, especially at V1 and PAD. Each row stays a minimum and the section stays partial. The [earlier register](revised-locality-ledger.csv) supplies the original UTM pairs and transfer assumptions. The thesis SHA-256 is `5f660c1a7b2b158946fba03a301b010c14951ff6d8ad3e77f3dd7d8a8769560d`.

**Remove W2015-RM-30M.** At 611080 E, 4798907 N, Appendix E p. 121 logs lithic-bearing yellow-brown pumice from 58 cm to the end of the hole at 111 cm. The earlier 53 cm minimum assumed that this interval lay in the primary fall. In the same author's cross section (Fig. 15, p. 53) the 30 m piezometer ends in silt with subrounded pumice **above** the erosional contact. Page 52 reports penetration of the pumice aquifer at PAD and 60 m. The log alone cannot distinguish in-place fall at 30 m. Drop that minimum from both surveys and the phase register. Preserve the hole in the baseline as an occurrence. No zero, thickness inferred from the schematic, or substitution from the neighbouring holes enters.

| W2015-RM suffix | Appendix E page | Retained minimum in cm and evidence |
|---|---:|---|
| V1 | 118 | 30 from the continuous oxidized base if part of the primary bed below the sand. No correction for whole-core shortening. |
| V2 | 120 | 80 from the paleosol at 290 to the more conservative contact at 210 on the recovered scale. Omit lag and floating pumice. |
| V3 | 118–119 | 200 from 330 to 130 including basal crystal and lithic sand above the kill horizon. Exclude the 10 cm upper lag and 20 cm of floated pumice. |
| SOUTH | 120 | 73 from 94 to the end of the hole at 167. Both grain-size divisions are retained below the sorted sand. |
| PAD | 121 | 16 from 116 to 132 if the basal yellow pumice below sand is intact. The water response on p. 52 supports penetration here. |
| 60M | 122 | 168 from the primary contact at 70 through the basal sandy pumice to the paleosol at 238. |
| 90M | 122 | 73 from the local lower pumice at 120 to cementation at 193. Omit deeper material to refusal. |
| CHEET | 123 | 135 from 38 through 173, excluding underlying sandy material. The second description explicitly repeats the same hole. |

At the outflow (pp. 71–73, Fig. 26 and p. 124), the cross section suggests fall beneath alluvium. The confluence log gives 51 cm of moderately sorted pumice under sand with rounded grains but no clear primary contact. The outlet log explicitly questions redeposition and describes slough. Continue to withhold both. The independent [Wilshire correlation](https://doi.org/10.4236/jwarp.2014.619158) remains unchanged.

### Checks against earlier assignments

[Matz (1987)](https://studylib.net/doc/11985296/an-abstract-of-the-thesis-of), pp. 73–74, 80–81 and Tables 5–6, records the following C1 and C2 thicknesses. The names match three [Buckland 2020 S1](../../sources/mazama/buckland2020-esm1.xlsx) localities. The thicknesses disagree.

| Matz site | C1 (cm) | C2 (cm) | S1 row and upland reading (cm) |
|---|---:|---:|---:|
| 12 Antelope Unit | 43 | 64 | 38, 223 |
| 19 Huckleberry Springs | 61–63.5 | 147–150 | 45, 224 |
| 27 South Ice Cave | 10 | 28 | 50, 68 |

The indexed thesis and compilation do not connect the horizon contacts and the upland thickness to a single measured wall. Retain S1 once as an unresolved local package. Seek the Harward and Youngberg and Lidstrom field records before replacing or partitioning those values. At Wildhorse and Wildcat (Matz 32 and 51), keep only the existing C1 lower bounds. C2 may belong to the earlier Llao Rock eruption. Wildcat also has evidence for prolonged redeposition. The 0.1 and <1 cm preserved C2 readings and the adjusted upland equivalents do not enter the table.

## New marine and land records

[ODP Leg 169S, chapter 2](https://doi.org/10.2973/odp.proc.ir.169s.102.1998), pp. 11–12, Fig. 2, Tables 1, 5 and 6, identifies one distinctive gray ash in laminated marine mud. Use the hole positions and contact differences in the [shipboard report](https://www-odp.tamu.edu/publications/169S_IR/CHAP_02.PDF#page=21). Depth below seafloor is in metres. The intervals within sections are in centimetres.

| Site and hole | Latitude N, longitude W | Core, section, interval | Depth below seafloor | Check holes at the same site |
|---|---|---|---|---|
| Southern 1033B | 48°35.439′, 123°30.200′ | 5H-6, 52–54 | 37.10–37.12 | 1033C 5H-3, 91–93 and 1033D 5H-5, 41–43 |
| Northern 1034B | 48°38.000′, 123°30.000′ | 7H-1, 3–5 | 51.73–51.75 | 1034D 7H-1, 86–88 |

Use **2 cm once per site**, 4.75 km apart. Table 1 starts 1034B-7H at 51.7 m. The prose on p. 23 calls this 1H and assigns the other 1034 interval to 1033D. Table 6 resolves both errors. Fig. 11 shows a 12 cm photo window around the 1033B bed. [Kumar (1999)](https://carleton.ca/timpatterson/wp-content/uploads/Kumar.1999.Ph_.D.pdf#page=163), p. 138, reproduces that log. [Patterson and Kumar (2002)](https://carleton.ca/timpatterson/wp-content/uploads/Patterson_JFR200232110-125a.pdf#page=4), p. 113, give 1.5–2 cm at about 37 and 51 m. Their Fig. 1 reverses the station order. The shipboard summary gives 1–1.5 cm. Prefer the five explicit intervals, with a grouped 1–2 cm alternative if contacts or compaction matter.

Wood just above the ash in 1033D yielded 6,650 ± 50 radiocarbon yr BP (pp. 26–27). This supports the marker correlation without independently dating both B holes. Both thicknesses require local settling with little export, focusing or core expansion. Treat them as one inlet group in omission tests. Downstream Cascadia turbidites, mixed beds and repeated holes supply no additional independent fall thickness.

[Vadman (2023)](https://vtechworks.lib.vt.edu/server/api/core/bitstreams/84a4e60f-c22a-4d76-9735-d24d2900f6e6/content#page=27), pp. 20–21, Fig. 6 and Appendix A, places trench t1 at 43.707660° N, 121.760138° W, 2.23 km from the North Twin Lake proxy. The reported 0.7–0.8 m gives **70–80 cm**. B and C preserve primary airfall, A contains soil. The interval assumes limited modification of the package away from faults and tree disturbance. No subdivision from grain diameters, fault offsets or a second wall. The 7.6 ka age is a marker assignment.

The 23 December 2026 review covered Crater Lake and Mazama, fall and vitric ash, precursor and co-ignimbrite units, lake and bog sections, fault trenches, boreholes, ODP and Cascadia marine cores. It revisited the [search ledger](SEARCH_AND_GAPS.md), [thicknessless sites](THICKNESSLESS_SITES.md), [distal review](distal-review/README.md) and [source queue](primary-source-work-queue.csv). Run `python -m benchmarks.verify_sources --case mazama` to replay the register and its historical controls. All lower limits retain their source labels, fit at threshold and score as one-sided events. Ceilings and ranges remain censored.

| Source checked | SHA-256 |
|---|---|
| ODP 169S, chapter 2 | `9a9ae58e2d159ba9b9a4d37e56455fdf3ab51eb21b195185985c0f7799c4c92f` |
| Kumar 1999 | `569f5241e8077edab5e58c38abe2b7f4b2ae1163135830970f30cd3ba37feb75` |
| Patterson and Kumar 2002 | `3154ca62ff8a209f651a61a2255a4c8d05bf5e1605bd07df96bdcf129eaad02e` |
| Vadman 2023 | `ed2748baba5653ab4fed6806eb6834a251afe62221e01f6b8cc42c2cf70a8f76` |

## Which sections preserve the whole local deposit?

The 24 December 2026 review changes 14 `SectionCompleteness` values from `unknown` to `complete`. The logs bracket the local bed. None resolves the individual phases. Keep each as one `undifferentiated_distal` row with `PhaseAttribution=unknown`. That review left 21 sections complete, 135 partial and 165 unresolved. The current register after the [Paisley Cave correction](#paisley-cave-2) includes 186 complete and 146 partial sections.

| Section | Evidence for the base and top |
|---|---|
| 169S-1033B and 169S-1034B | The [shipboard sections](#new-marine-and-land-records) place both ends of the ash inside recovered core. Fig. 11 shows laminated mud bounding the pale 1033B bed. Tables 5–6 give matching 2 cm intervals in the neighbouring holes. |
| M2018-OVERLAND and M2018-SOLDIER | [Munroe et al. (2018)](https://doi.org/10.1130/2018.2536(03)), pp. 41–42 and 47, identify primary ash at 337–345 and 194–198 cm respectively. Keep 8 and 4 cm. The overlying 10 and 5 cm contain reworked tephra and organic sediment. |
| S2022-GOOSE | [Schiller et al. (2022)](https://doi.org/10.1017/qua.2021.42), Fig. 2 and Unit II description. The 619–620 cm white glass bed lies within the GOS18-1D drive. The 458–458.5 cm mixed ash used to align the cores is a different deposit. |
| D2025-LOST | [Duncan et al. (2025)](https://doi.org/10.3389/fevo.2025.1504983), §§2.3 and 3.1 and Fig. 3. A compact 2 cm bed separates gyttja above and below. The authors give 207–209 cm in the piston core and 204–206 cm in the stratigraphy. Count one bed. Exclude displaced flecks at 228–233 cm. |
| J1985-FLODELLE | [Johnson et al. (1985)](https://doi.org/10.3133/ofr85443), Unit G, Figs. 9–11. The eastern lower mine cut shows a pure, flat-topped bed about 20 cm thick between F and H. Avoid the eroded channels and thicker marginal accumulations elsewhere in the meadow. |
| M2014-CLELAND-F | [Mihindukulasooriya (2014)](https://etd.ohiolink.edu/acprod/odb_etd/ws/send_file/send?accession=kent1416567848&disposition=inline), pp. 92, 118, 142 and 181. In F-09 the fine sand ash at 209–214 cm lies between laminated mud units. The upper mud shows reworking. The text also gives 209–213 cm, so keep the 4–5 cm interval. |
| S2009-FOY-A | [Shuman et al. (2009)](https://doi.org/10.1016/j.quascirev.2009.03.003), Figs. 6b and 7c. Core A, drive 4, shows the ash between carbonate sand and massive marl inside one 20–40 cm window. Drying cracks and possible shrinkage qualify the 8 cm ceiling. Core C has an analogous transition but no equivalent contact image. The current register treats the core C sampling bracket as partial. |
| B2020-182, 183, 184 and R2006-CYP-T, W | [Robertson (2006)](principal-ranges/source-notes.md), pp. 164–165, Table 4.5 and Appendix 8. The author identifies primary bands by clear upper and lower boundaries and little or no mixing. All 11 [retained tests](principal-ranges/cypress-sections.csv) meet that criterion. H, Q and X retain their existing ranges across individual completed logs. T and W use only their primary auger beds at 280–292 and 282–290 cm. Exclude the possible secondary band at T and never sum neighbouring holes. |

At Effingham Inlet [Dallimore et al. (2008)](https://doi.org/10.1139/E08-042), pp. 1351–1352, identify 0.5 cm of ash at 1646 cm in MD02-2494. A hand sample and bracketing dates leave both contact conditions unresolved. The current register treats this sampled interval as partial pending a core image across that depth. The [source register](../../sources/mazama/source-manifest.csv) identifies the editions checked.

### Paisley Cave 2

[Saban (2023)](https://scholarsbank.uoregon.edu/server/api/core/bitstreams/ddb83168-488c-422f-8d98-78a7542f3b84/content), Figs. 1 and 3, pp. 28–29, 32–38 and Table 1, places the west wall of unit 2/6 at **Paisley Cave 2**. The [earlier review](LATE_SOURCE_REVIEW.md) incorrectly attached `S2023-CONNLEY2` to Connley Cave (`B2020-032`). LU4 spans 180–152 cm (28 cm, about 30 cm in the text). Laminations, fine ash below and above, guano at the base and little ash in LU5 support preservation of a primary bed at the west wall.

[Jenkins et al.](https://pages.uoregon.edu/ftrock/pdfs/jenkins_geochronology.pdf), pp. 494–495, report 35 cm over guano beneath roof fall at the mouth of the same cave (`P13-C2`). The two descriptions may overlap. The [Great Basin review](GREAT_BASIN.md#source-checks-that-affect-interpretation) documents early water transport and roof shielding. These can respectively increase or reduce thickness relative to open ground. An intact local bed therefore gives no reliable bound on open-air fallout here. Retain both descriptions in the historical [ledger](LOCALITIES.md). Exclude `S2023-CONNLEY2` from the current survey and phase table. The older Paisley collection (`B2020-022`) lacks an excavation-unit tie.

## Montana ash beds

[Lemke, Mudge, Wilcox and Powers (1975)](https://doi.org/10.3133/b1395H), Table 4 on pp. H20–H22, give measured thicknesses and land descriptions. Footnote 1 credits E. K. Maughan’s field notes for the geology at RWL-4, 8 and 9. The [earlier inventory](additional-localities.csv) preserves all 23 transcriptions. We checked the original columns against [Fig. 2 and the site descriptions](https://pubs.usgs.gov/bul/1395h/report.pdf#page=10). Use the authors’ rounded centimetres. The two HS-808 specimens sample one bed. No contour enters the readings.

| ID after L1975- · page | Specimen | Montana principal meridian, township / range / section | Host below → above | Printed ft → cm | Latitude, longitude |
|---|---|---|---|---:|---|
| RWL-4 · H20 | 68W127 | 21N 1E 12 NE¼ SE¼ | Terrace silt → silt, creek exposure | 0.2 → 6 | 47.587475, −111.540764 |
| RWL-5 · H20 | 68W128 | 22N 6E 19 SE¼ NW¼ | Clayey silt → clayey silt, east bank of Missouri River | 0.3 → 9 | 47.649928, −111.017699 |
| RWL-8 · H21 | 68W131 | 22N 1W 14 SE¼ NW¼ | Mixed gravel and clay → silty clay, Spring Coulee | 0.5 → 15 | 47.663361, −111.701455 |
| RWL-9 · H21 | 68W132 | 21N 1E 27 SW¼ NE¼ | Fossil soil → silty clay to silty sand | 0.4 → 12 | 47.547609, −111.588630 |
| HS-808 · H22 | 68W149, 69W17 | 19N 7W 32 NE¼ | Clayey silt → clayey gravel, roadcut | 0.2 → 6 | 47.360832, −112.517132 |

**Positions.** The [BLM National PLSS survey](https://gis.blm.gov/arcgis/rest/services/Cadastral/BLM_Natl_PLSS_CadNSDI/MapServer/3) supplies the [eight public parcel polygons](../../sources/mazama/lemke1975-parcels.json) retrieved 24 December 2026. Query layer 3 by the `SECDIVID` values in [the replay](../../../benchmarks/phase_sources.py), returning that field and geometry in EPSG:4326. Take the planar centroid after joining the four subdivisions for HS-808. Use single polygons elsewhere. The maximum distances to parcel vertices are about 0.57 km and 0.27–0.29 km respectively. Decimal precision allows replay. The coordinates approximate outcrops.

RWL-5 has the greatest location uncertainty. The section uses government lots in place of the printed subdivisions. Use Lot 5 as a proxy in the southeast of the northwest quarter. Its centroid lies about 130 m east of the [USGS mapped river](https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/9) at that latitude, consistent with the stream exposure in partly windblown colluvium. This is a geographic approximation only. The five stations lie 898–1,013 km from the vent at 53.6–55.1°, at least 107 km from any previous survey station. They extend one narrow sector.

**Conditional upper limits.** Each selected log gives a positive bed thickness between named sediments with no reported pinch-out or internal lens. The authors assign the ash to Mazama on regional and mineralogical grounds (pp. H19, H23–H30). Individual ages and pulse identities are unresolved. Local fallout can occupy at most the logged package **if** it was retained without appreciable compaction. Imported ash or admixed sediment can make the package thicker. Erosion, wind export or compaction can invalidate the ceiling. The phase table infers complete local coverage subject to retention. The [original exclusion](LATE_SOURCE_REVIEW.md) applies to the earlier survey. See the omission test below.

**Other records.** RWL-1 wedges out in pond deposits. RWL-2 has only a central section location and an unexplained 52 cm terrace accumulation. RWL-3 and 7 pinch out near Craig and RWL-6 includes the concentrated Galata channel fill. RWL-11, 13, 14 and HS-91 mix ash and sediment. HS-92, HS-176, 69W23 and 69W10 include pinch-outs or lenses. HS-94a and HS-522 lack surveyed positions and Fig. 2 has a conflicting number for the latter. Peat separates HS-204B and HS-206 at one location. At HS-255 reconcile burial depth with the exposed section height before transfer.

## Idaho ash beds

The new transect crosses four drainages in the White Cloud Peaks and Boulder Mountains, **618–647 km** from Crater Lake at initial bearings of 74–76°. The nearest earlier station to each cut is 22–51 km away (WGS84 geodesics). These 13 observations limit the maximum local fall **if the ash stayed at the site**. The survey provides no phase split or positive lower bound there.

### Reading the cuts

[Bloomfield (1983), Lehigh University](https://asa.lib.lehigh.edu/Record/10634165), [Appendix I, pp. 97–119](https://preserve.lehigh.edu/_flysystem/fedora/2023-11/preservebp-7979882.pdf#page=116), reports 23 outcrop logs. The [transcription and route controls](idaho.csv) give the PDF leaf, original thickness in both units, exposed length, contact evidence and decision for each. The scan SHA-256 is `13287c0a8fac0c7ca1c7e8ade7eb90205bb31bfabff792848ff18c7b259b8a82`. For correlation see pp. 57–64 and Table 10. The author uses petrography and glass refractive indices. CaO, FeO and K₂O also place BBC-1, EF-1, EF-11b and SpC-2 within or close to the Mazama reference field (p. 59, Fig. 16). The crystal proportions vary even within one bed. None of these analyses identifies an individual airborne pulse.

* BBC-4 and BC-1 are Mount St. Helens set Ye and SRC-1 is set S. Of 20 Mazama logs, omit seven discontinuous beds or lenses (BBC-2, BBC-3b, EF-3, EF-12, SC-1, SC-2, SC-6). They do not demonstrate retention across the cut. BBC-3b overlies BBC-3 at one wall. Keep only the continuous basal bed. EF-11a, b and c sample **one** massive package at different depths.
* The remaining packages extend across 12–80 ft of exposure between described lower and upper contacts. Assign `SectionCompleteness=complete` to the bounded local package, conditional on preservation as for the [Montana limits](#montana-ash-beds). Keep `undifferentiated_distal` and `PhaseAttribution=unknown`. This inference is weakest where contacts are diffuse or wavy. The fan, slope wash, colluvial and alluvial hosts can add sediment and transported ash. Bloomfield specifically recognizes regional reworking (p. 68). A ceiling requires no appreciable export of local ash or compaction. Where that assumption is unsuitable, omit the entire group as in the earlier 312-site comparison, which also retains the discarded fen row.
* Each retained row carries the thickest observed package at that cut as an **upper limit**. EF-8 varies from 15.2 to 94.5 cm and EF-11 reaches 106.7 cm. Neither supplies a measurement of direct fall. Preserve the printed metric maximum when within 0.05 cm of the converted imperial maximum. SC-8 and SpC-1 pair 0.3 ft with 7.6 and 7.7 cm respectively. Take the larger alternative, 0.3 × 30.48 = 9.144 cm, in both cases. The decimal places record the conversion only. The printed lower endpoints, including the conflicting pair 2.3 ft and 71.1 cm at EF-11, do not enter the fit.

### Locating the exposures

Figures 6 and 19 check drainage and order. Use the original mileages along roads because the paired kilometre readings disagree at some sites (e.g. 16.7 mi versus 27.8 km at EF-1). [Census TIGER/Line 2024 Custer County roads](https://www2.census.gov/geo/tiger/TIGER2024/ROADS/tl_2024_16037_roads.zip), SHA-256 `a00da9f88d33801e9682da85409a80b30a51d44b099e4e3bd1fc9b8efa5f5a14`, supply the route vertices. Check the mouths against [USGS GNIS Idaho](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames_ID_Text.zip) and the mill and dam against [GeoNames](https://download.geonames.org/export/dump/US.zip) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

| Cuts | TIGER LINEARID and origin |
|---|---|
| East Fork (EF) | Reverse 110500146441 from the ID 75 junction (US 93 in the logs), 127 m from GNIS 397673. Use 16.7, 11.8, 9.9 and 17.5 mi respectively for EF-1, 8, 11 and 13. |
| Big Boulder (BBC) | Follow 110500150191 from East Fork Road for 1.6 and 0.9 mi to BBC-1 and 3. For BBC-5 move 0.9 mi back from Livingston Mill (GeoNames 5599228, 19 m off the road at 7,287 m). BBC-3 and 5 quote the same section number despite different quadrangles and reference points. Fig. 19 lacks a distinct BBC-5 label. Preserve both field descriptions and flag that uncertainty. |
| Slate Creek (SC) | Reverse 110500149627 from the mouth (28 m from GNIS 390559), south 2.1 mi to SC-8. For SC-4 follow the branch 110500197320 after 7,960 m to reach 5.2 mi total. Choosing the alternative eastern road entrance would shift the origin by about 1.2 km. |
| Spar Canyon (SpC) | SpC-1 is 4 mi along the EF route, near the canyon junction at 6,560 m. For SpC-2 and 3 use 0.1 and 0.2 mi along 110500149628, which starts 117 m from GNIS 391094. The road goes east-northeast locally despite the printed north direction. Keep the individual logs even though position errors may overlap. |

**SC-5 is particularly uncertain.** The log places the road cut 0.6 mi west of Hoodoo Mine. The historical USGS [Livingston Creek](https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/HistoricalTopo/PDF/ID/24000/ID_Livingston%20Creek_236937_1964_24000_geo.pdf) and [Robinson Bar](https://prd-tnm.s3.amazonaws.com/StagedProducts/Maps/HistoricalTopo/PDF/ID/24000/ID_Robinson%20Bar_237896_1964_24000_geo.pdf) quadrangles locate Slate Creek Hot Spring and Hoodoo Lake near the sheet boundary. They do not establish the mine survey point. Use the end of the Slate Creek branch west of the spring as a proxy, 334 m from Hoodoo Mine Number One Dam (GeoNames 5595935). The dam is a different feature. Fig. 19 puts SC-5 beyond SC-4 but shows a smaller separation than the road estimates. Allow several kilometres here and about a kilometre elsewhere for road changes, directions and rounded distances. These allowances express judgment about positional uncertainty.

[Replay](../../../benchmarks/phase_sources.py) projects the two bracketing NAD83 vertices to UTM 11N (EPSG:26911). Subtract the distance to the first vertex (`start_m`) from `origin_m + 1609.344 × route_mi`, interpolate along the segment and convert to WGS84. The ledger retains the branch adjustment, mill projection or road length in `origin_m`. Coordinates reproduce these estimates to six places. No isopach or symbol offset contributes a thickness. All four drainages are on [observation plate 14](https://github.com/siyulai21/tephra-fallout-isopachs/blob/4982f60697bc7c4f535ab4667a59cf70b5e7dba2/eruptions/mazama/observations/detail-14.png).

### Core and phase checks on 26 December 2026

* Bloomfield, pp. 65–74 and Appendix II, pp. 120–124. At Slate Creek bog SC-81-1, the EA doublet includes mottling and lenses in organic sediment. The text places the horizons at 1.33 and 1.42 m, while the appendix gives 139.7–144.2 and 149.0–150.3 cm. The 3,360 ± 140 BP date complicates attribution. Leave both out. IA-1 is St. Helens Ye. At Pole Creek PC-81-3, WA, MA and VA horizons in the 0.62–0.92 m sequence include redeposited outwash ash. S-1 at 1.66–1.67 m is Glacier Peak B. Neither core isolates a reliable primary package.
* [Powers (1994)](https://ucalgary.scholaris.ca/bitstreams/39103a03-3e76-455b-b448-013230f69a0e/download), Beauvais Lake, sediment zone V and pp. 57–60, 120–121. The 340–410 cm tephra zone spans 70 cm. The discussion gives about 85 cm and attributes the thick accumulation to secondary deposition from steep lake walls. The 410–427 cm sample dates sediment below it. Omit all three intervals. [Matkowski (2019)](https://harvest.usask.ca/bitstream/10388/11973/1/MATKOWSKI-THESIS-2019.pdf) identifies thin glass shards at 1.68 m in Upper Hogarth Lake without bed thickness. [Hollingshead (2012)](https://uwo.scholaris.ca/bitstreams/11e731fe-263d-445d-a30f-d4b15e8d9ef1/download), pp. 32–34, gives Castor Lake chronology without an additional thickness.
* Searches of OpenAlex, Crossref, institutional collections and the field archive combined Mazama, Crater Lake, White Cloud, Snake River, Cascadia, British Columbia, Alberta and Crowsnest Pass with pumice, tephra, ash, cendres volcaniques, bog, lake and marine cores. Rechecking Young pp. 74, 93–94 and 130–132 and Buckland S1 across BAB, LPU, DAB, UPU and CIA supports retaining partial sections where the upper fines may be lost. In particular the four logged units at A001 give no assurance of cap preservation. Young p. 131 identifies plausible contributors to the 7 cm Newberry sand. Its attribution changes to ambiguous. Table 4.7's normalized thicknesses and MZ18086–87 auger records provide no new resolved measurements. The open Fort Rock and Elkhorn location questions remain.

## Expanded climactic survey

[328 reported sites](https://github.com/siyulai21/tephra-fallout-isopachs/blob/90f99598a9c0328b48850ee67721c5dcff86613b/data/inputs/mazama-expanded-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/90f99598a9c0328b48850ee67721c5dcff86613b/data/inputs/mazama-expanded-fitting.csv) · [Archived transport-trend map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/237f830f9d5255696e4c7914fd69a628224d2564/eruptions/mazama/results/expanded-transport-trend.png)

The [expanded publication](../../README.md#publishing-an-expanded-survey) uses the 328-site regional-flanks fit. The [312-site edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/b81bd0829e330c6c13991a7c31b1fe7e966776de/eruptions/mazama) preserves the survey before Idaho. To reproduce that fit use the [earlier fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/mazama-montana-fitting.csv) with its [original reports](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/mazama-montana-reported.csv), [phase register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/mazama-montana-phases.csv) and [hashes](montana-provenance.json). The historical transport comparison used `--model angular-reach+transport-trend`. For the omission run, take the same file at `ab4f3fd3` (the first 307 records). The [registry](../../datasets.json) supplies the fit input and map hashes. Run `python -m benchmarks.phase_sources --verify-companions` to check both against the phase register.

### Sensitivity to the Idaho limits

The [mapped medians](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/mazama/results/angular-reach+regional-flanks/sites.csv) at the 13 Idaho cuts range from 2.79 to 3.03 cm. They lie below all 13 conditional ceilings. The median volume falls by 1.33 km³ compared with the previous edition. This comparison includes the removal of the unsupported 30 m fen reading.

| Regional-flanks survey | Sites | Median km³ | Geographic loss | Quadrant loss | Outer loss | Outer 95% coverage (n) |
|---|---:|---:|---:|---:|---:|---:|
| Before Idaho, including 30M | 312 | 99.58 | 1.974 | 2.358 | 1.582 | 94.7% (19) |
| Five cuts, including 30M | 317 | 99.03 | 1.956 | 2.377 | 1.538 | 95.0% (20) |
| One cut per drainage, without 30M | 315 | 98.91 | 1.963 | 2.382 | 1.551 | 94.7% (19) |
| All accepted cuts, without 30M | 324 | 98.25 | 1.869 | 2.329 | 1.508 | 95.0% (20) |

Loss columns score measured beds. Changing the survey can change fold membership. Treat these as development comparisons. To replay the five-cut check, append only BBC-1, BBC-5, EF-11, SC-4 and SpC-3 from the [fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/90f99598a9c0328b48850ee67721c5dcff86613b/data/inputs/mazama-expanded-fitting.csv) to the earlier 312 rows. These cuts have planar, sharp to moderately sharp boundaries, consistent maxima and road distances. This local sensitivity run preserves 30M solely for comparison to the previous fit.

To check the effect of closely spaced cuts, keep just BBC-1, EF-1, SC-4 and SpC-2 from Idaho in the corrected survey. The first, second and fourth have chemical checks. SC-4 has planar contacts. Compared with one cut per drainage, using all 13 reduces the median by 0.66 km³. Use `angular-reach+regional-flanks` on each CSV in a fresh directory.

### Effect of the Montana limits

Before Idaho the expanded survey had 49 measured beds, 132 minima, 101 upper limits and 30 ranges. The five new limits reduce the transport-trend median integral by **2.523 km³**. Geographic log loss on measured beds increases while coverage improves. Scores average over populated folds, with lower loss preferred.

| Model and sites | Median km³ | Geographic loss | Geographic 95% coverage | Geographic minimum / ceiling / range loss | Quadrant measured loss | Outer measured loss |
|---|---:|---:|---:|---:|---:|---:|
| Transport trend, 307 | 102.637 | 1.890 | 86.5% | 0.688 / 0.213 / 3.084 | 2.382 | 1.563 |
| Transport trend, 312 | 100.113 | 1.939 | 87.5% | 0.676 / 0.227 / 2.903 | 2.367 | 1.582 |
| Regional flanks, 307 | 102.104 | 1.924 | 86.5% | 0.691 / 0.206 / 3.114 | 2.370 | 1.563 |
| Regional flanks, 312 | 99.580 | 1.974 | 87.5% | 0.678 / 0.221 / 2.934 | 2.358 | 1.582 |

All five sites fall together in geographic fold 2, quadrant 0 and the outer band. Four original sites changed geographic folds. The outer test changed from 20 measured beds to 19 and coverage from 95.0% to 94.7%. Existing quadrant memberships are stable and measured coverage remains 79.2%. In quadrant 0 the same 84 training rows predict 75 previous ceilings plus five new ones. From `folds.csv`, subtract the previous upper loss times 75 from the new loss times 80 and divide by five. The new ceilings average 0.065 loss in either model. Their agreement with the predictions gives little leverage on absolute thickness.

The 312-site transport-trend map gives 2.44, 2.19, 2.51, 2.46 and 2.97 cm in table order. All five lie inside the 2 cm contour and below their ceilings. The northeast lobe persists. The 1 cm contour encloses 283 of 312 sites and all 11 displayed levels form single loops. The largest angular gap still spans 63.2° and contains 2.36 km³ of extrapolation. Both Saanich beds and the Twin Lakes interval still exceed their mapped medians (0.93, 0.93 and 36.7 cm).

Pointwise quartile surfaces integrate to 68.17 and 151.44 km³ for transport trend and 67.99 and 149.89 km³ for regional flanks. Neither model supplies a joint volume interval. Survey-majority fits of the multi-segment exponential, power law and Weibull give 88.94, 368.85 and 316.35 km³ for transport trend and 88.92, 368.78 and 316.21 km³ for regional flanks. The distal extrapolation remains sensitive to the thinning law. The principal map and scores still refer to the original 304 sites.

### Earlier 307-site survey with Saanich and Twin Lakes

At base `d3b33665`, compare `mazama` with a copy of the [reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/Mazama_young_centroids.csv) using `tephra-isopachs fit` with `--model angular-reach+transport-trend --numerics accelerated`. Append `169S-1033B`, `169S-1034B` and `V2023-T1` in that order using matching phase-table columns. Leave both vent fields and unmatched fields blank in these three rows. The copy has SHA-256 `8b133f7648a6300e499dc02d5c8455933138fc90d4db2cdb0693872003fc8d51`. This assumes all three packages represent local climactic fall. The nine additional Young sections lack an isolated climactic reading. A joined lower and upper pumice thickness can exceed the climactic part, while unmeasured ash can increase the total. Thus the joined number does not even give a one-sided bound on the climactic deposit. The three isolated basal ash readings also lack a secure tie to that window. All nine belong in the phase register.

The median integral moved from 102.365 to 102.637 km³. The extended fit gives 0.93 and 0.92 cm at the two 2 cm marine beds and 36.4 cm at the 70–80 cm trench. Each lies on the thin side of the observed constraint. Geographic measured log loss changed from 1.900 to 1.890, 95% coverage from 86.2% to 86.5% and interval loss from 3.042 to 3.084. Minimum exceedance loss stayed at 0.688 to three decimals. Outer-band measured loss moved from 1.574 to 1.563 at 95% coverage.

The test groups changed with the survey. Each geographic holdout of a Saanich hole buffered the other hole out of training. The quadrant holdout excluded both together. Quadrant measured loss rose from 2.350 to 2.382. These checks show sensitivity to the choice of sites. The published gap-thinning fit retains the 304-site edition.

The northeast lobe persists and the 1 cm contour encloses 279 of 307 sites. The largest gap spans 63.2° and contains 2.39 km³ of extrapolated material. The pointwise quartile surfaces integrate to 69.62 and 155.8 km³. They supply no joint volume interval. Survey-majority extrapolations give 91.32 km³ for the multi-segment exponential, 381.95 km³ for the power law and 328.15 km³ for Weibull. The distal tail remains poorly constrained.
