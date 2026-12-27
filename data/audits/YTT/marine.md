# Youngest Toba Tuff marine stations and ash contacts

[Current 111-site edition with Unit 2 ash](unit2.md)

[Reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/21b711e583f92485311db9a3957161a497ab3cd6/data/inputs/ytt-marine-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/21b711e583f92485311db9a3957161a497ab3cd6/data/inputs/ytt-marine-fitting.csv) · [Phase register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/21b711e583f92485311db9a3957161a497ab3cd6/data/inputs/ytt-phases.csv) · [Position ledger](marine-stations.csv) · [Checksums](marine-provenance.json)

The [second review](second-review/README.md) supplies the 109 observations, their stable keys and the other inclusion decisions. Retain that sampling density. This review changes 15 position pairs, two measured thicknesses to intervals and four local coverage flags. All four holes remain `undifferentiated_distal`. Neither the local completeness of a bed nor an eruption-level glass correlation identifies a particular eruptive pulse.

## Station and hole matches

Use the event position at the indicated drive, or Table T1 of the drilling chapter in the ledger. Degrees and decimal minutes are north and east. Add minutes divided by 60 and round to eight decimal places. Both MD rows already use decimal degrees. Offsets from the [previous survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/YTT_second_review.csv) use 111,195 m per degree, scaling longitude by the cosine of the registered latitude. The 5.8–667.8 m offsets include rounding and the difference between a site and its hole. The displayed precision preserves the register and overstates field accuracy.

* **South China Sea.** Match [Bühring et al. (2000), p. 275](https://doi.org/10.1130/0091-7613%282000%29028%3C0275%3Atalits%3E2.3.co%3B2) to [17961-2](https://doi.org/10.1594/PANGAEA.115082) at 781–783.5 cm and [17962-4](https://doi.org/10.1594/PANGAEA.115083) at 1075.5–1079 cm. Use [Leg 184 summary, Table T1, p. 76](https://doi.org/10.2973/odp.proc.ir.184.101.2000) for 1143A. The [data archive](https://doi.org/10.1594/PANGAEA.795864) gives 9.36198°, 113.28503°, within metres. [MD01-2393](https://doi.org/10.1594/PANGAEA.66956) and [MD97-2151](https://doi.org/10.1594/PANGAEA.683699) have distinct fixes.
* **Indian Ocean.** Use [Site 758, ch. 12, p. 1](https://doi.org/10.2973/odp.proc.ir.121.112.1989) for 758A. For Expeditions 353, 354 and 362, match the full hole and core identifiers. At U1449 the core prefix 354-U1449A resolves the suffix. Retain N005 U1445B, N006 U1448B and X008 U1455C at their registered coordinates. No substitute drive or extra station follows from a parallel hole.
* **Paired recoveries.** Keep one envelope at the reference hole for U1452B/C and U1480E/H. The second holes are at 8°0.4088′ N, 87°10.9116′ E (C) and 3°2.0555′ N, 91°36.3482′ E (H). These intervals describe variation between recoveries. There is no cross-hole sum.

## Thickness and preservation

Compare the site chapters and visual core descriptions with [Kutterolf et al. (2023), Table 1, §§3.1 and 5.1.1](https://doi.org/10.1016/j.jvolgeores.2023.107879) and the Phua thesis, Table 4.2, cited in the [prior review](second-review/README.md). The upper C1 marker is the correlated fallout. Lower lenses may record drilling or mass transport. Do not add their thickness or call them a second primary phase. All positions below are centimetres down the named section.

| Record | Bed and independent check | Constraint in cm |
|---|---|---|
| T021 U1444A | [12H-3, Unit II, Fig. F7J](https://doi.org/10.14379/iodp.proc.353.104.2016), [core log p. 12](https://publications.iodp.org/proceedings/353/EXP_REPT/CORES/CORU1444.PDF#page=12). Shipboard 40–45, slide at 42, C1 relog 38–44. B 8X-1 independently gives 8–13 versus 8–14. | **5–6** replaces 6. Envelope of two thicknesses in A. |
| T023 U1446A and K03 U1447B | 3H-1 at 115–121 in A and 130.5–136 in B respectively. The U1446 shipboard 5.5–9 spans holes A–C. | Retain 6 and 5.5. |
| T026 U1449A | 1H-2 at 30–51 versus 32–53. Exclude 67–73. | Both give 21. |
| T027 U1450A | [1H-2](https://publications.iodp.org/proceedings/354/EXP_REPT/CORES/CORU1450.PDF), 9–27, disturbed base. Exclude detached ash at 59–65. | Retain 17–18, **partial**. |
| P12 U1451A | 107–127. | Retain 20. |
| P13 U1452B | [1H-2](https://publications.iodp.org/proceedings/354/EXP_REPT/CORES/CORU1452.PDF), 14–37. Lower 10 cm possibly displaced. Exclude 79–84. Hole C gives 14 cm. | Retain 14–23, **partial**. |
| P14 U1453A | [Fig. F4B and lithostratigraphy](https://doi.org/10.14379/iodp.proc.354.107.2016), [1H-2](https://publications.iodp.org/proceedings/354/EXP_REPT/CORES/CORU1453.PDF), 46–59 with slide at 58. The depths 1.66–1.79 m also give 13 cm, inconsistent with the 23 cm summary. Phua gives 45–59. Upward arching below the contact and a separate blob at 77–83 suggest displacement. | **13–14** replaces 14, **partial**. |
| T028 U1480E/H | [Fig. F12A](https://doi.org/10.14379/iodp.proc.362.103.2017), [1H-2](https://publications.iodp.org/proceedings/362/EXP_REPT/CORES/CORU1480.PDF), 5–46 and 0–34. Slight basal displacement and gradational upper contacts. | Both fit inside 19–50, **partial**. |

Partial marks possible loss or displacement at these contacts. It does not turn a reported interval into a lower bound. Retain the observed thickness ranges for sensitivity to preserved ash. Omitting all four tests their influence.

## Other candidates

The ash near 145.5 m at [U1454](https://doi.org/10.14379/iodp.proc.354.108.2016) is much older (around 790 ka). The BAR94-25 VAP2 interval in [Caron et al. (2023), Figs. 2–3](https://doi.org/10.1038/s41598-023-37999-w) spans millennia. Keep the discrete 8–9 cm T003 bed alone. The scoured, detrital Neora accumulation (45–140 cm) lacks a separable primary thickness. None supports another observation. The [earlier selection](second-review/README.md) retains the other exclusions and the constraints on beds without direct measurements.

## Sensitivity to the four disturbed sections

Drop T027, P13, P14 and T028 from the reported CSV and refit with `--model angular-reach+regional-flanks`. This check removes four ranges, leaving 105 observations. The whole-Earth median integral changes from 1,717.60 to 1,698.99 km³. Geographic measured log loss falls from 1.845 to 1.658 and 95% coverage rises from 87.6% to 95.6%. Outer measured loss falls from 2.300 to 2.244 with coverage still 4/7. The test regenerates splits and removes constraints together. It cannot establish that disturbance biased the prediction at a particular site. Only the 109-site map is published.
