# Youngest Toba Tuff in separate drill holes

[Current 111-site edition with Unit 2 ash](unit2.md)

The [phase register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/21b711e583f92485311db9a3957161a497ab3cd6/data/inputs/ytt-phases.csv) now retains 116 sections.
The [regional survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/21b711e583f92485311db9a3957161a497ab3cd6/data/inputs/ytt-marine-reported.csv) still has 109 observations.
Seven additional recoveries constrain the stratigraphy at existing stations.
They add no independent regional weights. A user working with the cores should
allow for dependence within station and should never stack nearby holes.
Use one set of bounds per physical hole. In particular, the P13 and T028
station envelopes are absent from the phase table.

Each position comes from the **hole**, using degrees plus decimal minutes
divided by 60. The [position checks](core-positions.csv) identify the site
chapter, original Table T1 values, core description page and regional match.
The pages below refer to each site's visual core descriptions. Depths are cm
within section unless marked otherwise. [Kutterolf et al. (2023), Table 1](https://doi.org/10.1016/j.jvolgeores.2023.107879)
identifies C1. Do not include separated C2 pods or older Toba beds.
These are undivided markers. A complete section denotes the preserved local
bed with both margins, without assigning pulses.

| Hole and regional ID | Local constraint and evidence |
|---|---|
| [U1443B](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1443.PDF#page=49) · T018 | [Subunit Ia](https://doi.org/10.14379/iodp.proc.353.103.2016) places 1H-1 at 69–88. The graphic column shows a gap immediately below the ash to about 107. The C1 redescription extends from 68 to 107 and describes an inclined irregular base. Keep 19 cm as a minimum. The gap cannot independently supply another 20 cm. |
| [U1443D](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1443.PDF#page=117) · T018 | The same chapter places the late Pleistocene ash from 1F-1 at 140 through 1F-2 at 12. Section 1 ends at 150 on the page scale. The band spans the join, yielding 10 + 12 = 22 cm. A disturbed top in section 1 lies well above this band. No thickness transferred from the core catcher in A. |
| [U1444B](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1444.PDF#page=42) · T021 | [Unit II](https://doi.org/10.14379/iodp.proc.353.104.2016) has 8X-1 at 8–13 and C1 has 8–14. Bracket 5–6 cm. Keep A and B separate. |
| [U1448C](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1448.PDF#page=118) · N006 | [Subunit Ia](https://doi.org/10.14379/iodp.proc.353.108.2016) spans 5.71–5.83 m to the end of recovery. C1 gives >11 cm in 1H-4, 121–132. Keep this minimum. Exclude A with flow-in. |
| [U1449B](https://publications.iodp.org/proceedings/354/EXP_REPT/CORES/CORU1449.PDF#page=31) · T026 | Shipboard 20 cm, C1 at 1H-2, 18–41 with no preserved basal boundary. Keep the smaller 20 cm as a floor. A retains the intact regional 21 cm. |
| [U1452B](https://publications.iodp.org/proceedings/354/EXP_REPT/CORES/CORU1452.PDF#page=2) · P13 | [Phua, Table 4.2](https://hdl.handle.net/10356/169640) and [Fig. F6B](https://doi.org/10.14379/iodp.proc.354.106.2016) give 14–37 in 1H-2. Keep the recovered 23 cm. Possible coring displacement of the lower 10 cm makes this partial. Do not combine the deeper patch. |
| U1452C · P13 | [Weber et al. (2018), Fig. 3 and §§3.3–4.1](https://doi.org/10.1016/j.gloplacha.2018.04.003) resolve the graded 173–187 cm bed in 1H. Use 14 cm, consistent with the rounded figure value near 15. Exclude the dispersed tail in bioturbated clay. The specialist log supplies the bed picks, the expedition register the position. The two recovered widths bound the regional 14–23. |
| [U1480E](https://publications.iodp.org/proceedings/362/EXP_REPT/CORES/CORU1480.PDF#page=5) · T028 | C1 15–34, [Fig. F12A and chapter](https://doi.org/10.14379/iodp.proc.362.103.2017) 5–46, core description 5–47. Retain 19–42 cm. |
| [U1480H](https://publications.iodp.org/proceedings/362/EXP_REPT/CORES/CORU1480.PDF#page=188) · T028 | C1 0–50, chapter 0–34, core description 0–35 in 1H-2. Retain 34–50 cm. Exclude the deeper pod. Basal displacement and gradational upper contacts limit E and H. Their joint station envelope stays 19–50. |

The earlier [regional decisions](marine.md) and [alternative readings](second-review/sites.csv)
still apply to the single-field fit. The U1446B pod, disturbed U1446C ash and
disintegrated U1447A interval lack sufficient evidence of local primary thickness.
No extra layer can be inferred from a sample depth or a station's map proximity.

## C1 and the source of the marine ash

On 27 December 2026 the [Kutterolf et al. article](https://doi.org/10.1016/j.jvolgeores.2023.107879)
and [appendix workbook](https://ars.els-cdn.com/content/image/1-s2.0-S0377027323001361-mmc3.xlsx)
were checked together. Table G identifies the holes used in the marine reconstruction.
Section 5.3.1 proposes a co-ignimbrite source for the C1 fallout. Thirteen logged beds
match C1 by hole, core and section in Table 1 and appendices D and G. Record the
authors’ proposed contribution as `ambiguous` at those sections. Keep each bed
`undifferentiated_distal` because an early contribution remains possible and no
local contact separates the two sources.

The references in the phase register give the worksheet row numbers, counting
the title as row 1. At eleven holes the same C1 horizon has two to four glass
composition averages in D. U1448C and U1449B have one each. The authors interpret
the chemical groups as possible pumice populations (Fig. 6 and §4.3.2).
These groups provide no layer widths. At U1449A D211 ends at 52 cm, while
D209, G99 and Table 1 put the base at 53. Both D rows report 21 cm.
At U1480H the morphology sample in E at 50–52 cm supplies no extension of the
logged bed. Keep all existing station bounds, including the partial C1 recoveries.

**Hole register.** G3–111 includes 20 C1 entries at 12 sites, one C2 entry,
49 other horizons and 39 headings or position rows. These are counts in the
worksheet. Section 5.3.1 mentions 22 holes at 13 sites. No extra hole was inferred from that
number. The 13 retained C1 entries represent eight regional stations after grouping the companion holes.

* G7, 21, 24, 30, 33, 48, 51, 61, 68, 83, 99, 103 and 106 match N004, T021,
  K01, N005, T023, N006, K05, T028, K07, T018, T026, K06 and T027, respectively.
  G40 names U1447A. Its interpretation cannot be transferred to K03 in U1447B.
* The [site ledger](second-review/sites.csv) records the other seven C1
  holes. G28, 35, 37, 40 and 44 correspond to T022, K02, K04, T024 and T025,
  with disintegration, pod geometry or drilling disturbance. G78 and 80 repeat
  the disturbed DSDP 215 and 216 intervals T019 and T020.
* D65, 67 and 69 label 758B-1H-1 at 100–120 cm as event 1. G90, the morphology
  sample at 105–110 cm in E and Table 1 assign event 2. Section 5.1.1 considers
  a precursor and favors displacement of the main ash. Exclude this pod.
  D274 at 8.03 m in U1480E lacks an age and a matching C1 entry in G or Table 1.
  Its 2 cm cannot extend the upper 1H bed. These checks also preclude summing
  the deeper lenses with their overlying C1 beds.

## Repeated records and preservation in Table G

Rows 113–251 include 103 YTT labels, one possible YTT, 31 other correlations
and four blank correlations. The 138 additional locations mentioned in §5.3.1
include map references. Treating every literature line as a new site would
duplicate observations and introduce other eruptions. Use the original
[compilation crosswalk](second-review/compilation-crosswalk.csv) and site ledger
with these checks.

* G113–116 retain the N007 ceiling on IR-GC1 A. Neither deeper layer adds
  primary ash. G117, 126–127 and 133 repeat T018, T006, T007 and T008. The
  second South China Sea core is 17962-4 per the original paper. G125 is a
  terrestrial ignimbrite range. G128 and 159 point to maps. G130 AAS-V/GC-02
  remains open for the original 4 cm horizon. At G132 the AAS-22/3 sample
  width is already reviewed under T049.
* G137–150 repeat named Ninkovich cores T039, T040, T038, T037, T036, T035,
  T034, T048, T033, T004, T032, T031, T030 and T029. G165–177 and 187–189
  repeat legacy Bengal, Sri Lanka, Sumatra and Site 758 values. The 218 and
  216 labels conflict with the piston-core records. Keep the named stations,
  the measured 15 cm plus dispersed equivalent at T039 and the X012 hold on
  anonymous Bengal12. G152–158 and 178–185 refer to the T052–T059 suite.
  A depth or shard-bearing slice cannot replace the local host constraints.
* G151 gives 15 cm in the Khunteli Formation without a demonstrated primary
  face matching N017 or G07. G160–164 repeat G24, the paired G26 samples,
  T005 and the southern Malaysian G21 compilation location. G193 and G246
  revisit Jurreru pits, G250 repeats T013. No separate face could be verified
  for the G245 GS1 reading. G235–236 and 238 lack thickness. G239 is an
  alternate Morgaon exposure near W04 with reworking evidence in the
  [earlier audit](selection_manifest.csv). Keep T014 separate.
* G186 combines an ODP 1143 name with the G205 MD97-2151 position.
  G133 and 247 corroborate the separate T008 upper bed. **T010 is partial.**
  G205 reports the 2 cm preserved bed. The audited [Song et al. account,
  pp. 305–306](https://doi.org/10.1016/S0025-3227(00)00034-7) in the
  [site ledger](second-review/sites.csv) records ash extending into a 20 cm
  mixed zone. The visible bed misses that dispersed inventory. No bulk
  correction is available.
* G190–192 list BC14 at 18–20 cm and BC20 and BC25 at 16–18 cm as
  uncertain shard-rich intervals. Keep all three as occurrences. G203 and
  251 refer to graphical transfers. For G204 use the [Malawi counts](second-review/malawi-profile.md).
* G206–218 repeat SO93 N012, N010, T041–045, X005, X002, N009, T046,
  X004 and T047. The recurring approximate 10 cm even covers comparison
  turbidites at 49KL and 56KL. Preserve the log decisions. **X002 is partial.**
  G214 specifically flags 51KL as reworked. The 721–741 cm samples and
  [Pearce et al., Fig. 6](https://doi.org/10.1002/jqs.3149) still support
  the 20 cm bed. Redistribution could remove or concentrate ash, so the
  measurement supplies no one-sided correction.
* G220–224 give proximal sample positions but no fallout thickness. G226–227
  repeat BAR94-25 with only the first row identified as YTT. G228 matches
  X007. G229–234 repeat A04, A05, A01, A03, T061 and T060.

The two coverage changes concern preservation. The 116 sections now include
74 complete and 42 partial sections. Neither the 109 regional estimates nor
any individual bed value changes. Before interpreting all undivided beds as
whole deposits, test omission of the two mixed records.

Searches for “Multiple ash layers”, “BC14 BC20 Mascarenhas Pereira Toba”
and “Correlation of the oldest Toba Tuff” in Crossref, Semantic Scholar
and the NIO catalogue located the [Central Indian Basin paper](https://doi.org/10.1016/j.jvolgeores.2016.03.011)
and [Pattan et al.](https://doi.org/10.1007/s12040-010-0027-4).
Neither original log was recovered through these routes. Reopen the BC and
AAS leads for contact evidence, sampling resolution and an independent
correlation of the relevant horizon. The Song and Pearce descriptions above
use the earlier audited readings. The new check is against Table G.
The workbook SHA-256 is `15e194bbaf2ac19def29bf02ab45e69a4c0ad07affcd4ec3c40f5aff8b2f5a83`.
The paper matches the [recorded digest](second-review/source-search.csv).

### Sensitivity to disputed sections

The single-field terminal estimate uses the original reported thicknesses.
Removing SO93-51KL alone changes 1,408.49 to 1,409.12 km³. Omitting both
SO93-51KL and MD97-2151 gives 1,436.61 km³. These deletion checks test
influence only. The retained Song reading covers the 2 cm bed within the
mixed interval. The 20 cm zone does not enter as an additional observation.
