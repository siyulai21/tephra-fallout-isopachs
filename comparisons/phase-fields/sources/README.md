# Which parts of the eruption have we measured?

**Many more beds are in the archives than in the fits.** Of 138 Mazama sections in Young's Appendix 1, 100 have separate positive thicknesses for both pumice units. Of 52 linked Pinatubo markers, only four pass a same-survey check for three positive layers. These are different problems. At Mazama the lower unit may belong to earlier eruptions. At Pinatubo the main obstacles are matching exposures, survey timing and coverage of the later fall.

[All 36 targets](catalogue.csv) · [Study design](PLAN.md) · [How to model these observations](../FIELD.md) · [Synthetic test of joint reconstruction](../README.md)

| Case and current scope | What to recover or test next |
|---|---|
| [Mazama](#mazama) · 304 sites, climactic airfall including co-ignimbrite ash | [Section sums and six sensitivity fits](../mazama/README.md). Seek the original Mount Bachelor contact depths and dated regional ties. |
| [Pinatubo](#pinatubo) · 235 sites, 15 June climax | Check repeated sections including D. Separate land Layer C from [offshore bulk beds](../distal/READINGS.md#can-a-marine-bed-be-assigned-to-an-eruptive-phase). |
| [Tambora](#tambora) · 26 compiled sites, intended primary fallout | Recover station keys and phase readings on the 1989 sheets. Check April attribution and the top of F-5. |
| [Aira](#aira) · 178 sites, opening Ōsumi pumice fall | Follow 17 sections with later ash into the wider Aira-Tn record. |
| [Kikai–Akahoya](#kikaiakahoya) · 187 sites, opening Unit A | Seek later primary ash, starting at Miyawaki. Resolve current deposits and nested layers separately. |

The [catalogue](catalogue.csv) pairs each registered target with **reported** site roles through the addition of [El Reventador](../../../eruptions/reventador-2002/README.md) on 19 December 2026. It excludes eight rows marked pseudo. The 4,510 entries comprise 3,216 measurements, 667 minima, 339 intervals, 262 upper limits and 26 Tambora entries without a kind field. Where no separate reported file exists the same file supplies both digests. The released fits use every minimum once at its endpoint. The [source qualifier](../../../docs/methods/reported-minimum-fitting.md) survives. A minimum can reflect several causes. A measurement can cover just one bed. Neither count measures the number of complete eruption sections.

[El Reventador](../../../data/audits/reventador-2002/README.md) illustrates a timing problem. A layer measured on 3 November can omit ash still settling on 4–5 November. Correcting rain compaction cannot recover the missing time interval. S8 has several sample times and only one field depth. The three A1 columns describe the same layer at different compaction states. Enter one per site.

[Novarupta](../../../data/audits/novarupta-1912/README.md) combines three episodes. The [nine profiles](../../../data/audits/novarupta-1912/episodes.csv) give measured layer sums and the [sample index](../../../data/sources/novarupta-1912/stations.csv) identifies horizons that were selected for chemical analysis. Treating the isolated layers as cumulative endpoints [worsens prediction at four other profiles](../../../data/audits/novarupta-1912/RESULTS.md). The [three-field test](../novarupta/README.md) kept possible repeats together and predicted the two markers separately. Local H predictions improved. A [new source check](../../../data/audits/novarupta-1912/LAYERS.md) distinguishes the two Katmai River sample series and records conflicting scales at Mount Cerberus.

[Hunga](../../../data/audits/hunga-2022/README.md) targets the 15 January plume across stages. The tsunami sand at HT117 separates a surviving package from possible earlier losses. Stage descriptions and a field total at one hill cannot supply independent observations. Seek matched logs at undisturbed surfaces nearby.

[Veiðivötn](../../../data/audits/veidivotn-1477/README.md) includes the basaltic fall across units. The 2023–24 field survey identifies up to 32 proximal layers, then reports one deposit per section. Five lack the top. The 43-site fit keeps these minima and adds independent marker horizons. Seek the unit logs before modelling individual phases or treating each site as complete.

[Aniakchak T1](../../../eruptions/aniakchak-1931-t1/README.md) covers only the opening fall. The [T2 logs](../../../data/audits/aniakchak-1931/T2.md) include bombs and incomplete sections. Adding their depths to T1 would mix depositional processes and intervals.

Other demonstrably restricted targets include [Fuji's first ~1.5 hours](../../../data/audits/fuji-1707/README.md), [El Chichón B](../../../data/audits/el-chichon-1982/README.md), [Askja D](../../../data/audits/askja-1875/README.md), [Taupō Rn-C](../../../data/audits/taupo-232/README.md), [Cordón Caulle A–F](../../../data/audits/cordon-caulle-2011/README.md) and [Hudson Phase II](../../../data/audits/hudson-1991/README.md). The rest of the catalogue has no implied clearance. A combined target like [B-Tm](../../../data/audits/B-Tm/two-phase/README.md) still needs a bed-by-bed check of each section.

## Mazama

[Young's 138 sections](young.csv) · [Transcription](../../../data/audits/Mazama/young1990-appendix1.csv) · [Marker decisions](../../../data/audits/Mazama/young-marker-review/README.md) · [Current audit](../../../data/audits/Mazama/README.md)

All **106** directly retained Appendix IDs use only upper pumice (UPU) as a minimum for primary climactic fallout. Of these, 85 have a plain upper thickness and 21 carry a source plus sign. Young's separate Newberry record `Y1990-C-NEW` contributes a 3 cm vitric cap. The distant sites in Table 1.1 have separate numbering.

| Separate readings in one section | All sections | Fitted under Young's Appendix ID |
|---|---:|---:|
| Plain positive lower and upper | 81 | 78 |
| Plain positive lower, upper minimum | 18 | 18 |
| Both minima | 1 | 1 |

Three other sections with both beds are linked to Upper Kirk Road (047) and Mount Bachelor (103, 128). The links guard against duplicates. Their exact reoccupation is uncertain. Seventeen sections have plain positive thicknesses for all four beds including the basal and divider ashes. At 001 the recorded sequence is 0.75, 26, 1 and 136 cm. Only 136 enters the current fit. At 086 the joined 1,200+ cm appears in both pumice columns and supplies **one** combined reading at most.

[Young (1990)](https://ethos.bl.uk/OrderDetails.do?uin=uk.bl.ethos.315541), p. 78, grouped the pumices in the climactic succession. The key on p. 299 distinguishes joined (J), minimum (+), thin or reworked (T) and maximum pumice and lithic clast sizes (MP, ML). The inventory codes T as `trace` for lookup only. A T, a blank and a printed zero stay distinct. [Buckland et al. (2024)](https://doi.org/10.30909/vol.07.02.853869), Fig. 7 and §6, propose at least two substantial precursory Plinian eruptions for eastern and northern lower pumice (ELPU, NLPU). Keep the timing and correlations open. A wider precursor-plus-climax reconstruction needs separate fields and an explicit rule for which distal beds it contains.

At Mount Bachelor, [Buckland et al. (2020)](https://doi.org/10.1007/s00445-020-1362-1), [Sheet1 row 58](../../../data/sources/mazama/buckland2020-esm1.xlsx), report 56 cm fall and 8 cm overlying fine ash, 64 cm in all. The [2024 supplement](../../../data/sources/mazama/buckland2024-s1.xlsx), Table S1 G5, G8 and G9, distinguishes 44 cm UPU, a divider and 12 cm lower pumice. The [same pit in the 2020 photograph](../mazama/CONTACTS.md#mount-bachelor) gives 7.6 cm for the ash and a conditional 51.6 cm subtotal with UPU. The released minimum remains 44 cm. The later arrow and fine-ash sample assignment require the original contact log.

## Pinatubo

[Marker joins](koyaguchi.csv) · [A, B and D records and numbered plates](../../../data/audits/Pinatubo-1991/other-phases/README.md) · [C1 and C2](../../../data/sources/pinatubo-1991/koyaguchi-figure-3.csv) · [Layer C decisions](../../../data/audits/Pinatubo-1991/selection.csv)

The fitted edition is Layer C. The archive also has 100 entries for A (12 June morning), 199 for B (later on 12 June to 15 June) and 67 for D (about six weeks following the climax). Of 366 entries, 196 give single positive numbers and 61 have unresolved labels or marker assignments. Several figures revisit the same observations. The number of independent sites remains undetermined.

[Koyaguchi, Figure 3](https://pubs.usgs.gov/pinatubo/koya/index.html) distinguishes June readings by Listanco in parentheses from December readings. Erosion and compaction had reduced some C2 thicknesses by December. The [A and B transcription](../../../data/sources/pinatubo-1991/context/precursor-thickness.csv) links 104 entries to 52 C markers. K-11 may repeat P2-CAB-2. The other 51 C entries comprise 40 measurements, seven minima and four upper bounds. Only seven markers have positive single A and B readings. K-26 and K-41 mix survey seasons in C. K-39 has a C2 minimum, giving C greater than 9.6 cm.

The four remaining markers pass the [planned screen](PLAN.md). The table preserves the original transcription in mm and an exploratory ratio. **Read with the [section audit](../pinatubo/README.md).** A fresh reading favours **15 mm** for K-31 B, raising the ratio from 9.8% to **16.3%**. Keep 5 mm as an alternative. K-42 A is more likely 3 than 5 mm. Neither choice changes the four markers or their fitted C.

| Marker | Survey | A | B | C1 | C2 | (A + B) / (C1 + C2) |
|---|---|---:|---:|---:|---:|---:|
| K-28 | December | 20 | 50 | 160 | 150 | 22.6% |
| K-31 | December | 10 | 5 | 75 | 78 | 9.8% |
| K-38 | June | 7 | 20 | 70 | 85 | 17.4% |
| K-42 | December | 3 | 25 | 67 | 105 | 16.3% |

At K-28 the 31 cm C measurement already includes C1 and C2. A and B together add 7 cm **if** the exposure and bulk states agree. This gives no independent total, no D reading and no regional correction. The screen selects positive readable thicknesses. It cannot measure how often either early phase was deposited. The [photograph comparison](../pinatubo/README.md) finds an early interrupted D sequence at Marella. None of these four markers has a verified D measurement.

## Tambora

The [land audit](../../../data/audits/tambora-1815/land/README.md) found no new complete April column among the five additional groups. At Tandjung Sarokaja, 20 cm belongs to F-5 alone. At TB141/142 two phase names fail to specify what the thickness includes. F-1 may predate April. Return to the field registers, keyed logs and [Sigurdsson and Carey (1989)](https://doi.org/10.1007/BF01073515) for the missing F-1 to F-4 station series. For any field still missing after that search, recover legible **site labels** under the [map protocol](../../../docs/methods/map-digitization.md). Isopach lines cannot generate new stations. No new map values were digitized here.

## Aira

[Opening versus later units](aira.csv) · [Table 1 transcription](../../../data/sources/aira-osumi/kawai-miyake-table1.csv) · [Site decisions](../../../data/audits/aira-osumi/README.md)

[Kawai and Miyake (1999)](https://doi.org/10.5575/geosoc.105.597), Table 1, has 24 stations. Thirteen enter under their own IDs. Site 7 links to G012. Sites 08–24 have later AT3 and AT4 thicknesses, including one AT4 range. Only 08, 09 and 11 have numerical AT2 readings. Keep non-recognition separate from a blank or zero. At Nitta (09) the accepted opening reading is 5 cm. The same table lists 20, 25 and 25 cm in later columns. Check the correlation and possible repeat R021 before using these as separate airborne contributions.

## Kikai–Akahoya

[Component availability](kikai.csv) · [Section rows](../../../data/audits/kikai-akahoya/sections.csv) · [Locality decisions](../../../data/audits/kikai-akahoya/localities.csv) · [Miyawaki](../../../data/audits/kikai-akahoya/README.md#additional-field-record-from-miyawaki)

[Haruta et al. (2026)](https://doi.org/10.1016/j.jvolgeores.2026.108541), Supplement 2, has **397** entries on nine component sheets, 227 totals and 142 survey checks. This corrects the case guide's description of the 766 entries. The 38 tk8 readings are nested within A4a. Among 186 fitted Haruta outcrops, 110 have only A4b on the component sheets and nine have no component row. A missing sheet entry establishes no absence. At Nagahama 2 (2022102602), A1 was reworked. The retained 14 cm minimum comes from 1 + 3 + 10 cm of primary beds in a 73 cm section. The separate Miyawaki excavation gives a 10 cm opening fall (Vc) and a 30 cm later ash (Va) separated by sand. Confirm ash origin and preservation across the excavation before combining the beds.

## Checks and limits

This is a review of existing evidence. The two readers had access to prior interpretations. The Mazama reader identified the Mount Bachelor discrepancy but lacked the thesis. The Japanese reader identified the Kikai counting error. The director checked the original thesis, both Mount Bachelor supplements, the Pinatubo Figure 3 caption and plates, the Aira transcription and all Kikai workbook row keys against the ledger. The Japanese breakdowns and Pinatubo percentages extend the descriptive checks after inspection. The readers and director share source material. Agreement gives no independent validation.

The [original inventory](https://github.com/siyulai21/tephra-fallout-isopachs/blob/03ab85fc0ffcedf40027d333d0c6ead04f1fcde5/comparisons/phase-fields/sources/catalogue.csv) predates the [Speedway correction](../../../data/audits/fuji-1707/speedway/README.md). The 18 December revisions corrected Fuji, [revised Calbuco](../../../data/audits/calbuco-2015/primary/README.md) and added 37 Aniakchak records. The four section inventories below retain their original evidence. The [program](../../../benchmarks/phase_sources.py) checks the registry against both versions of each site list, the Young section links and upper thicknesses, C sublayer sums and qualifiers, and Japanese source membership. Run from the repository root with Python 3.12. Use `--output` with a new directory to compare a later release. The first command below only compares files.

```sh
python -IS benchmarks/phase_sources.py
python -m pytest -q tests/test_phase_sources.py
python -m benchmarks.verify_sources --case mazama --case pinatubo-1991-layer-c --case tambora --case aira-osumi --case kikai-akahoya
```

The private 363-page thesis matched the [manifest](../../../data/sources/mazama/source-manifest.csv). Using [the extractor](../../../data/audits/Mazama/extract_young_field_tables.py) with an authorized copy and a fresh output reproduced all 295 lines on PDF pp. 313–320 byte for byte (CSV SHA-256 `e238cca1cd915ad7415952d66a931eff9865fd66fa1b6ae7a468dfbab5406deb`). Only derived classifications, checks and observations about the existing evidence are added. No new source files, accepted sites, model estimates or validation scores.
