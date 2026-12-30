# Minoan eruption field and core audit

[Teos-2018-02 and the Anatolian lake review](teos.md) ties D26-129 to its drill hole and revises its position. The [Teos ledger](teos.csv) supersedes the corresponding location and citation in the earlier inventories. The measured 10 cm is unchanged.

The [core audit](field-20261229/README.md) refines five positions and the LC21 thickness. The [Bayır log and offshore review](grain-modes.md) bring the phase table to 217 entries, including unresolved and partial beds.

## Corrected POS513 deployments

The [cruise check](poseidon.md) relocates stations 34 and 51 and identifies both replicate beds at station 15 as Plinian. See the [cast ledger](poseidon.csv) and [current receipt](poseidon-provenance.json). The corrections supersede the positions in the compiler tables.

## Separating basal fallout from ash turbidites

The [reported survey](../../../inputs/minoan-poseidon-reported.csv) has **168 sites** including the four-pulse precursor exposure. It has 86 measurements, 66 lower bounds, 12 ranges and four upper bounds. The [fitting copy](../../../inputs/minoan-poseidon-fitting.csv) uses the numerical minima as points. The [core decisions](aegean.csv) supersede these four entries in the earlier inventories. Retain the station fixes and the gross recoveries as history.

[Sparks & Huang (1980), pp. 428 and 433, Figs. 2a and 3](https://doi.org/10.1017/S0016756800028533) distinguish unimodal basal Plinian fallout from graded ash turbidites with basal coarse material, partial Bouma sequences and admixed carbonate. Read the facies columns in Fig. 2a. Figure 5 plots grain diameter. To reproduce [the graphical readings](aegean.csv), render PDF page 4 with Poppler at 1,600 px height. Measure downward in pixels from the top of the page. Multiply each bed span by the scale span in cm divided by the corresponding axis span in pixels. Document SHA-256 `f866d1118bdf969966f44f445c29ff3378d5bb67159fdfb81c6f3607375b35d0`. Independent readings on a 2,250 px render give the same rounded results.

| Core | What the log supports |
|---|---|
| TR172-9 · K23-041 | The coarse base spans about 36.5–40.5 cm on the left axis. Use **4 cm** for A. The compiled 25 cm includes graded units. [Ninkovich, Sparks & Ledbetter (1978), pp. 291–292, Fig. 5](https://doi.org/10.1007/BF02597228) also identify a basal fall and repeated slumping above at this same core. |
| TR172-25 · K23-049 | All three graded packages are turbidites under §4a. The lowest coarse division lacks an independent fall interpretation. Keep this **occurrence only** in the [archive](archive-aegean.json). Drop the 26 cm total and supply no absence constraint. |
| TR172-26 · K23-050 | The authors explicitly name a Plinian base on p. 433 but give no component thickness in Fig. 2a. Retain one **12 cm** bed at the [separate station](trident-stations.csv), with A alone or A plus CIA possible. Local coverage follows the unqualified survey total. The division between phases remains ambiguous. |
| V10-50 · K23-057 | The right axis gives about 480–560 cm, hence **80 cm** of basal A. [Downey (2011), pp. 154–155, Fig. 2 and Table 1](https://www.maajournal.com/index.php/maa/article/download/258/204/390) gives 274–470 cm for ash in a 480 cm core. The methods explicitly say the coarse lower part was unavailable for magnetic study. The reused diagram extends deeper. Keep the depth scales separate. A stable magnetic fabric in the sampled portion cannot certify 196 cm of direct airfall. |

The two basal measurements each occupy one partial section. Each is a minimum for total local fall **conditional on the named 1980 facies interpretation**. The attribution field records that explicit assignment. [Sparks et al. (1983)](https://doi.org/10.1016/0025-3227%2883%2990011-7) subsequently describe Aegean remobilisation and a coarse flow-head layer in two cores. The [companion paper](https://doi.org/10.1130/0091-7613%281983%2911%3C348%3AFDIAT%3E2.0.CO%3B2) describes density sorting. Only the abstracts were verified for these later papers. They do not name the two cores or tie those units to these contacts. A demonstrated flow-head origin would invalidate the affected minimum. Upper graded units stay out. The fine, ungraded deposits in TR172-10, -22 and -19 retain their distal readings with unresolved component thicknesses.

The [new fit](../../../../eruptions/minoan/README.md) gives **35.63 km³**, up from 35.25. Outer measured log loss changes from 1.740 to 1.671, with 30 of 31 measurements covered in both editions. The V10-50 map value of 13.8 cm still falls well below the conditional minimum. An exploratory SPS refit on 1,440 angles and 385 radial samples gives 35.616 km³ with the revised survey, 35.576 omitting both interpreted bases, 35.764 omitting V10-50 alone and 35.618 omitting TR172-26. Changing the V10-50 reading and its retained minimum together to 75 or 85 cm gives 35.615 or 35.617 km³. These are alternatives on one common mesh. Neither agreement nor disagreement with a fit identifies the depositional mechanism.

## Earlier station correction

The [station corrections](marine-stations.csv) supersede the coordinates in the [earlier locality ledger](localities.csv) only for the listed IDs. The [station edition](https://github.com/siyulai21/tephra-fallout-isopachs/blob/200b75524666b9193bc31258cbb6a37900d64d4e/data/inputs/minoan-occurrence-review-reported.csv) preserved all original readings before the facies review. All rows at each affected [section](../../../inputs/minoan-phases.csv) move together. A shared core can record different eruptions at different depths.

Four Minoan beds in R/V Vema piston cores had compilation positions 1.4–11.1 km from the station readings. Match the printed core number to the 1956 V10 event list. Compare the [Karstens map entries 56–59](karstens-crosswalk.csv), [Downey (2011), p. 153](https://www.maajournal.com/index.php/maa/article/download/258/204/390) and [Campanian station checks](../../Campanian-Ignimbrite/occurrence-review/marine-stations.csv).

| Map | Core | Position used, north and east | Fallout |
|---|---|---|---|
| 56 | V10-49 | 4 August, 36.083°, 26.833°, depth 1,170 m. [Engwell et al., Table 1](https://doi.org/10.1144/SP398.7), no. 37, agrees to two decimals. The earlier map point lay 11,121 m away. | 52 cm |
| 57 | V10-50 | 35°57.47′, 27°04.45′. Downey and the event register agree on 2,547 m depth. | 196 cm, one interval from 274 to 470 cm |
| 58 | V10-52 | 5 August, 35.000°, 27.817°, depth 2,595 m. | 3 cm |
| 59 | V10-58 | 35°40.30′, 26°18.00′. Both sources give 2,283 m depth. | ≥59 cm, retain the preservation warning |

Downey reports fractions of a minute for cores 50 and 58. The event register gives 35.950°, 27.067° and 35.667°, 26.300° respectively, consistent with dropping fractional minutes before converting. Use the direct printed minutes at these two stations. V10-49 and V10-58 also contain older Y-5 beds. Those measurements stay in their own eruption.

Decimal degrees are degrees plus minutes divided by 60. Retained decimal places support reproducibility and do not imply modern GPS accuracy. Offsets use the great-circle distance from each previous location with mean radius 6,371.0088 km. Event dates and elevations in the ledger refer to the ship deployments.

| Source inspected | SHA-256 of the retrieved edition |
|---|---|
| [V10 events](https://www.pangaea.de/expeditions/events/V10?format=textfile) | `3de3f6c9992062e4a48adbf925ed649d114c1c9e9599bdb7a2d07c80cf902809` |
| [downey](https://www.maajournal.com/index.php/maa/article/download/258/204/390) | `b5e6b8aaae2fd6948bad48a0eb6a09655ea97377d3dcd3c91be09577d278e009` |

### Historical effect of the station moves

That earlier fit gave **34.11 km³** against 34.06 previously. Intervals cover 30 of 31 outer measurements in both editions. The median at V10-50 is only 14.1 cm against a reported 196 cm. At V10-58 it is 11.4 cm against a minimum of 59 cm. Check the primary fabric and possible sediment focusing separately from the positional correction.

## Local section coverage

**minoan** · Of the previously undecided sections, 77 were judged complete and 1 partial. The Karstens and Duman distal bed inventories target the combined fall. Accept the paired A and co-ignimbrite beds at K23-024 as one partition and the primary interval at Eph 269 below the reworked cover. The Miletos ceiling relies on a local communication with weak preservation control, so allow for loss.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

The original survey targeted primary Plinian and co-ignimbrite fallout from the Late Bronze Age eruption of Santorini (Z-2, 17th–16th century BCE). That edition contains **168** observations, up from 101. The locality ledger contains **249** decisions, including 81 records retained for occurrence, component, identity or preservation evidence. Each entry records position and its basis, horizon, source, stratigraphic interpretation, units in centimetres, evidence quality, caveat, shared locality group and the accepted CSV row where applicable. Use the crosswalks for every original citation and for readings that have since been superseded. [Locality ledger](localities.csv) · [Reported evidence](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/Minoan_occurrence_review.csv) · [Fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/Minoan_occurrence_review_fit.csv) · [Archive inventory](archive-sites.json) · [Provenance and hashes](provenance.json)

| Reported evidence | Localities | Fitting treatment |
|---|---:|---|
| Measured full or undifferentiated fallout | 89 | Point at the reported thickness |
| Preserved minimum or measured component | 63 | Point at the reported minimum, with its original qualifier retained |
| Two-sided range | 12 | Interval between both endpoints |
| Local upper limit | 4 | One-sided upper limit |

One printed phase-A thickness is a measured component and a minimum on the combined target. For cores with separate Plinian and co-ignimbrite thicknesses, sum the recovered fallout and remove identified flow beds. Replicate recoveries of a single station can bracket a site. Independent core tops, named drill holes, trench contexts or wall sections require a separate identity check. A denotes a directly located or logged record with strong field control, B a supported record with a compilation, position, dependence or preservation qualification, and C a particularly conditional quantitative interpretation. The row-level evidence and caveats govern use. An archive entry may be a securely identified tephra even when its local thickness is unknown. [Repository minimum-fitting rule](../../../../docs/methods/reported-minimum-fitting.md) · [Unmeasured-site protocol](../../../../docs/methods/sites-without-measured-thickness.md)

## Survey coverage

| Source inventory | What was reconciled |
|---|---|
| [Bond & Sparks (1976), Fig. 1b](bond-1976/README.md) | 48 measured symbols, including six symbols annotated for erosion or slippage. Each symbol has a dated source, pixel position, independent map registration, compilation counterpart and selection. |
| [Karstens et al. (2023), Supplementary Data 2](karstens-crosswalk.csv) | All 105 numbered rows, their original phase and flow columns, the old decisions and the correspondence to this release. |
| [Duman et al. (2026), Supplementary Table 3](duman-crosswalk.csv) | 206 populated data rows, Excel rows 2–207. The article counts 205 localities. The worksheet includes two Megiddo citations, and 32 rows tagged absent refer to 31 distinct archive records. |
| [Dunn (2002), chapter 5 field gazetteer](dunn-gazetteer.csv) | All 92 numbered entries, including submarine surveys, disputed Anafi exposures, Cretan house or courtyard contexts, Cyprus, the Nile Delta and continental Greek sites. |
| [Original field and core sources](source-receipts.csv) | Author spreadsheets, cruise tables, core logs, cores in PANGAEA, excavation reports, Greek and Turkish field descriptions, stratigraphic sections, shard profiles and drill supplements. Hashes apply to the files actually inspected. |

Searches followed Thera, Santorini, Minoan, Z-2 and Upper Pumice aliases, old and revised cruise names, named cores, phase A, archaeological plots, lake boreholes and language-specific spellings. They covered the Aegean islands and mainland Greece, Crete, the Marmara, Black and eastern Mediterranean seas, western and central Anatolia, Cyprus, the Levant and Egypt, with wider distal and ice-core identity checks. The query record and unresolved source leads allow a later review to resume at an individual site. Literature discovery and collection access cannot establish that every unpublished exposure or recovery has been found. [Search record](search-log.csv) · [Unlocated or overlapping source leads](unlocated-leads.csv) · [Dunn gazetteer](https://etheses.durham.ac.uk/id/eprint/4169/)

## The missing near-vent survey

The 1976 paper, its map caption and facies discussion, named source tables and later station compilations were searched for field coordinates and a tabulation of the marked readings. The original figure supplies the measured thickness and preservation symbol. Duman’s sheet supplies published positions for the same 48 points. An independent six-control coastal registration gives a 130 m fit RMS and a 179 m RMS on five withheld landmarks. The 48 pairs differ by at most 330 m. The reported coordinates inherit that map-scale uncertainty. A repeated enlarged-image reading was checked against the later table. The original BS76-05 label reads 26 cm, where Duman gives 28 cm. No contour crossing or unmarked area was sampled. [Unmarked figure, numbered map and six linked close-ups](bond-1976/README.md) · [All original/table coordinate pairs](bond-1976/readings.csv) · [Original survey](https://doi.org/10.1144/gsjgs.132.1.0001)

Forty-two ordinary sites and four open-star eroded sections enter as combined-event minima. The filled-star 130 cm and 170 cm sections have downslope accumulation. Both measured accumulations and their coordinates remain in the ledger. Slumping invalidates their interpretation as primary phase-A thickness, and unknown later fallout precludes a ceiling on the combined event. The independent Phira bed is 400 cm. Megalochori has about 250 cm of pumice fall beneath about 7 m of later deposits. Tema et al.’s later survey supplies the quarry GPS and reports a 120 cm minimum at Akrotiri, where walls locally concentrated 170–200 cm of pumice. The other four dated pottery-contact sites are archived individually. [Phira field supplement](https://pure.port.ac.uk/ws/portalfiles/portal/15621086/Supplement_Material_S1.pdf) · [Megalochori stratigraphy](https://doi.org/10.1007/s11200-013-0601-8) · [Field coordinates and Akrotiri](https://doi.org/10.1093/gji/ggv267)

## Four precursor pulses

Evans’s separate field survey records the early deposits exposed beneath the main pumice. The archive transcribes all 74 sample entries in Tables 5–8 and locates 181 visible marker groups on Figures 13–16. Individual pulse observations, printed thickness classes, field non-detections and overlapping rings are distinguished. The author attributes several northern or quarry deposits to lateral emplacement. The current fit adds one precursor minimum to the earlier main-stage survey. [Precursor measurements, sample register, numbered figures and close-ups](precursor/README.md)

## Phase register and field coverage

The [phase table](../../../inputs/minoan-phases.csv) has **217 rows under 191 section identifiers**. It includes 167 main-stage survey positions, 25 positive precursor marker groups and two further Plinian profiles. Marker identifiers need not represent independent exposures. The [exposure overlay](precursor/README.md#four-pulses-at-one-exposure) supports one additional section for a total of 168 fitted observations.

* **Early fallout P1–P4.** The [numbered Evans maps and detail sheets](precursor/README.md) locate 5, 6, 6 and 8 eligible groups. Use the five printed P1 values. For P2 the Fig. 14 caption bounds each positive at 0.5–4.5 cm. For P3 and P4 carry each visible positive class or envelope where colours overlap. The 147 non-detections give no calibrated threshold. Nine positive groups have northern or quarry emplacement and preservation concerns. Keep those outside the register. Combine only the isolated coincidence confirmed by Fig. 11. All four contributions form a partial section because they exclude the main pumice.
* **Plinian A.** The [Bond & Sparks symbol audit](bond-1976/README.md) supports 42 measured beds, four eroded minima and two exclusions for slippage. Wulf’s Phira and Tema’s Megalochori thicknesses also measure A. All constrain only part of the local sequence. Keep the Akrotiri building minimum. At Pelekita Cave retain the measured range within a probably eroded section.
* **Marine fallout.** [Karstens et al. (2023), Fig. 1, Methods and Supplementary Note 1](https://doi.org/10.1038/s41467-023-38176-3) distinguish basal Plinian (P), flow-derived (F) and upper co-ignimbrite or dispersed fall (CD, here CIA) on POS513. Use the [original workbook columns](karstens-crosswalk.csv). Split the 22 measured pairs and drop F. For instance, POS513-20 has 25 cm of A and 9 cm of CIA, excluding 15 cm of flow. At -19, -25 and -37 retain the recovered pair as a single qualified lower bound. The workbook flags the recovery as open without specifying the loss per component. Single recovered minima also remain partial.
* The authors report full sediment recovery and a facies inspection of all cores. Accept local coverage on unqualified measured POS513 logs including those with only one fall unit. [Supplementary Figs. S3–4](https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-023-38176-3/MediaObjects/41467_2023_38176_MOESM1_ESM.pdf#page=3) qualify this at -41. The gross 66 cm section includes a flow and a diffuse upper contact. Retain the 28 and 4 cm workbook readings with unresolved coverage. The -15 and -21 replicate envelope stays undivided. Check sensitivity to the dispersed fraction before treating these as pristine airfall.
* **Other archives.** Karstens et al., pp. 3–4 explain the lack of partition information for older observations. A lobe allocation cannot identify the phase of a distal bed. Use the reviewed field constraints, including the 2 cm cap at MAR03-28, the conditional 80 cm basal interpretation at V10-50 and the separate Black Sea events. [Belevi](localities.csv) Eph 375 spans a homogeneous 1.84–1.77 m bed (unit E, §5.1.5). Eph 269 has 3 cm of primary material beneath 44 cm of reworked sediment, leaving preservation uncertain. Letoon L-XII has a separate 46–50 cm bed above tsunami sand. The last and Eph 375 support complete local recovery without phase resolution.

The 24 December 2026 search revisited the [receipts](source-receipts.csv), POS513 and TR171/172 registers, Expedition 398 holes, Turkish sediment logs, Evans’s thesis, the Duman workbook, Karstens paper and supplement and the Greek field gazetteer. No new primary thickness was isolated from the gross IODP units. The receiving-basin records still need individual facies ties, particularly the Black Sea and older marine surveys.

### Three sections in the Kiel dissertation

[Urbanski (2003), Fig. 3.1](https://macau.uni-kiel.de/servlets/MCRFileNodeServlet/dissertation_derivate_00001227/d1227.pdf#page=24) supplies three numbered station symbols. [Figs. 3.2–3](https://macau.uni-kiel.de/servlets/MCRFileNodeServlet/dissertation_derivate_00001227/d1227.pdf#page=26) show the exposures and stratigraphic stages. Use the **height** column of [Appendix A-1-1a/b](https://macau.uni-kiel.de/servlets/MCRFileNodeServlet/dissertation_derivate_00001227/d1227.pdf#page=109) up to the phreatomagmatic break. The neighbouring columns give clast sizes. Do not use the overlying 555, 420 or 270 cm sampling heights or any map contour.

| Locator from upper left (px) | Field observation and decision |
|---|---|
| 1 · (384,337) | U03-1 Phira Quarry, 25.433 E, 36.401 N. A-1-2 independently specifies SE1a–j, ten adjoining 50 cm intervals from 0–500 cm. Retain 500 cm. The separately positioned Wulf sample is about 1.49 km away. |
| 2 · (380,411) | U03-2 Cape Athinios, 25.431 E, 36.381 N. Stage heights run 40–400 cm before the break. Without the same explicit interval key as Phira, retain 400 cm as a minimum. Flag possible dependence with BS76-28 about 470 m away (420 cm). |
| 3 · (349,479) | Cape Therma, about 25.420 E, 36.364 N. Last stage 250 cm. Within about 300 m of T13-MEG at the same thickness and close to BS76-32. Hold pending a wall identity check. |

The paper and working images stay outside Git. SHA-256 for the source is `d2ebd1351aa8c88fed3220347faf6516481bc3ade1fa893e6aab7a47620e2b90`. To review the unmarked panel, numbered overlay and three details in a private directory containing `d1227.pdf`, run

```sh
pdftoppm -f 24 -l 24 -singlefile -scale-to 2200 -x 185 -y 1283 -W 610 -H 620 -png d1227.pdf thera
convert thera.png -fill none -stroke navy -strokewidth 2 -draw 'circle 384,337 394,337 circle 380,411 390,411 circle 349,479 359,479' thera-check.png
convert thera.png -crop 90x78+345+297 +repage -scale 400% U03-1.png
convert thera.png -crop 90x78+341+371 +repage -scale 400% U03-2.png
convert thera.png -crop 90x78+310+439 +repage -scale 400% U03-3.png
```

[Registration check](../../../../tests/test_phases_schema.py) fits an affine map to the first six [GSHHG controls](bond-1976/registration-controls.csv) in order. From the crop origin, the UTM 35N origin is (348796.4,4040032.1) m. Add (29.142,−1.772) m per pixel right and (−1.465,−29.099) per pixel down. A nine-pixel dot spans about 260 m. The 108 px scale bar projects to 3.15 km versus 3 km. Fit RMS is 166 m. Holdout checks on Therasia east (149,195), Aspronisi (128,428), Nea north (251,300) and Palea west (205,358) differ by 337, 233, 392 and 259 m. The generalized Therasia west outline (46,238) misses by 913 m. Removing each fit control in turn shifts the selected sites by at most 210 m. Treat all three fixes as approximate. Repeated inspection by one reviewer confirmed the numbered dots, height series and break. Test omission of the two selected sections and group nearby fieldwork in future validation.

Run `python -m pytest -q tests/test_phases_schema.py` to check the source crosswalk, station registration and preservation of the reported constraints. Phase table SHA-256 `9d21ee7cc245b47505032097210ba23e5eaa427281dae532b1ee315baf430517`.

## Where the original site records change the input

| Region or site | Field decision |
|---|---|
| Aegean and Marmara cores | POS513-26 and -61 add recovered minima of 38 and 5 cm. The box core at station 15 contributes a second recovery to a single 2–4 cm interval. Original TR171 and TR172 tables separate same-numbered stations and device series. The 196 and 212 cm values at V10-50 are gross recoveries. Use the basal interpretation above. The 59 cm V10-58 layer has evidence of disturbed fabric and possible net erosion. [POS513 archive](https://doi.org/10.1594/PANGAEA.937486) · [Cruise station records](trident-stations.csv) · [Vema core re-examination](https://www.maajournal.com/index.php/maa/article/download/258/204/390) |
| Black Sea | MD04-2760 and -2788 are separate 1 mm recoveries. The ship events place the 11 May piston core at 30°53.09′E and the 20 May gravity core at 30°53.00′E, correcting the transposition in the later compilation. Both events share the ASSMD31 locality alias. The thinning fit drops the piston recovery to test their dependence. A 5 mm older ash belongs to a different eruption. Three GeoB stations have occurrence or correlation evidence without a site-specific Minoan thickness. BSC_022 has 2,683 shards/g in one 1 cm sample. A retained compact fall lamina could fit inside this sample, giving a conditional 1 cm ceiling. GGC59 has no secure local bed thickness; three named GGC records have sub-centimetre estimates. [Kwiecień core study](https://e-docs.geo-leo.de/server/api/core/bitstreams/ebf70d5e-f40a-4b60-a270-92cf1d7cb730/content) · [Expedition events](md04-stations.csv) · [Cullen et al.](https://doi.org/10.1002/jqs.2739) |
| Western Anatolia | At Lake Belevi, core Eph 269 contains 3 cm of basal primary ash beneath 44 cm of mixed sediment. Eph 375 separately preserves 7 cm. Lake Marmara boreholes GM-12, GM-6 and GM-3 give 8 cm, 1–2 cm and 1–2 cm. G17 at Güzelhisar gives 2–4 cm. Ten earlier Eşen boreholes support one 5–10 cm transect-level range. Letoon L-XII separately provides 4 cm above tsunami sand. Gölcük and Gölhisar have distinct lake records. At Yayla the primary 14 cm is separated from 5 cm of reworked ash. [Field map and registration records](position-figures/README.md) · [Belevi core study](https://doi.org/10.1016/j.quascirev.2020.106418) · [Letoon core study](https://www.ancientportsantiques.com/wp-content/uploads/Documents/PLACES/GreeceIslands/SantoriniEruptionLetoon-Aydar2021pdf.pdf) |
| Rhodes and Crete | The Greek excavation report gives 10–12 cm in the Theocharis courtyard at Trianda. Mochlos deposit A contributes 5–10 cm. Pelekita Cave reports 6–9 cm in the conclusion and 5–9 cm in the discussion. A 12 cm deposit attributed to Lake Kournas in the compilation is seaborne pumice at coastal Delphinos. A separate Lake Kournas core has fingerprinted Minoan glass at 845 cm master depth and no reported local thickness. [Rhodes excavation, p. 145](https://www.aegeussociety.org/wp-content/uploads/2022/04/AD_037_A_1982.pdf) · [Pelekita Cave](https://doi.org/10.1016/j.quaint.2018.09.040) · [Kournas core](https://doi.org/10.1016/j.quascirev.2021.107072) |
| Acıgöl, Miletos and Çine-Tepecik | Two preserved Acıgöl components sum to 5 cm inside a 15 cm gross interval. Its two-sided range depends on retention in an alluvial setting. At Miletos a 1–2 cm mixed horizon provides a conditional 2 cm ceiling. At Çine-Tepecik 37 cm limits the recovered ash-bearing horizon at the excavation under a retention assumption. The ceiling and omission tests quantify dependence on these interpretations. [Acıgöl field study](https://doi.org/10.1002/jqs.2630) · [Site-specific evidence](localities.csv) |
| Anhydros and Anafi basins | IODP U1589A, U1589B and U1592A contain correlated volcanic units of 17.05, 15.58 and 12.70 m. The expedition-scale record includes gravity-current emplacement, possible scour and transported pumice. Gross unit thickness and compositional sample depths do not isolate primary fall. [Core intervals and facies decisions](iodp398-field-units.csv) · [Metcalfe et al. and supplements](https://doi.org/10.1016/j.epsl.2025.119633) |

Ash in tsunami sand, rafted or traded pumice, remobilised ash in rooms or alluvium, and cryptotephra without sufficient sampling or recovery controls carry distinct decisions. Paleokuleönü glass warrants follow-up because its reported age is about 5,542 cal BP. The older Anafi roadcut assignments lack a secure Late Bronze Age fingerprint. An archaeological report of no visible pumice has no numeric detection limit unless the site-specific search, preservation and dated horizon support one. [Site evidence and archive](archive-sites.json) · [Unresolved sources](unlocated-leads.csv)

## Reproduction and remaining uncertainty

Run `python -m benchmarks.minoan_occurrences` to verify the three inventories, the 48 figure selections, the reported and fitting values and the evidence receipts. Supplying `--publisher-workbook PATH` additionally checks each original Duman cell against the saved crosswalk. The map register, hashes and geographically held-out predictions are linked from the case. The five alternative fits test omission of Figure 1b, dependence between neighbouring sites, inclusion of qualified interpretations, weaker caps, and alternative source readings. Check their site predictions as well as their volumes. [Published sensitivity fits](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/minoan-occurrences/README.md) · [Case and maps](../../../../eruptions/minoan/README.md) · [Historic 101-site input and audit](../README.md)
