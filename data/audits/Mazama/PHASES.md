# Mazama field sections and the two Saanich Inlet drill sites

The [phase table](../../inputs/mazama-phases.csv) has **520 readings at 316 sections**. It covers all [304 climactic records](../../inputs/mazama-young-sections-reported.csv), nine additional Young sections, two marine sites and one trench. The [published map](../../../eruptions/mazama/README.md) targets climactic fallout. The wider field sequence also contains possible precursors. Keep the two inputs separate.

## Which units can be reconstructed together?

[Young (1990)](https://ethos.bl.uk/OrderDetails.do?uin=uk.bl.ethos.315541), pp. 74–97, describes a basal ash bed (BAB), lower pumice (LPU), divider ash (DAB) and upper pumice (UPU). CIA denotes airborne co-ignimbrite ash. [Buckland et al. (2024)](https://doi.org/10.30909/vol.07.02.853869), Fig. 7 and §6, distinguish two possible precursor eruptions in LPU. This register uses Young’s field names. It makes no east or north lobe assignment by bearing. Llao Rock and Cleetwood stay outside the register.

| Observation | Count | Treatment |
|---|---:|---|
| BAB, LPU, DAB, UPU | 56, 98, 49, 109 | Each constrains its own field, including eight ash ceilings. |
| Joined LPU+UPU | 6 | A single observation of the two pumices. Both ash units and the later cap remain separate. |
| CIA | 2 | Newberry supplies a conditional minimum. The Mount Bachelor contact is disputed. |
| Unseparated distal fallout | 171 | The [joint reader](../../../docs/methods/joint-phases.md) assumes totals by default. None establishes the full five-unit window. |
| Other local components | 29 | Correlation remains unknown. Keep the upland beds at Antelope Unit, Huckleberry Springs and South Ice Cave and the LU4 bed in Connley Cave 2 out of assumed totals. See the [site ledger](LOCALITIES.md). |

For a resolved-bed analysis use `--no-undifferentiated-as-total`. The five labels give 319 usable observations under that setting. Only **one** CIA reading is secure enough for assignment, insufficient for a separate fitted field. A four-bed analysis must first omit CIA and must exclude unseparated beds that could include later ash. A climactic analysis must also resolve the lower pumice chronology. See the [window comparison](../../../comparisons/phase-fields/mazama/README.md).

## Reading the sections

* The [Appendix transcription](young1990-appendix1.csv) reproduced all 295 lines from the [archived edition](../../sources/mazama/source-manifest.csv) using the [extractor](extract_young_field_tables.py). Use the **Th** columns on PDF pp. 315–320 and the key on printed p. 299. MP and ML describe clasts. A plus is a minimum, a less-than sign gives a ceiling. A blank, printed zero or T (thin or reworked) supplies no positive thickness. The [marker register](young-marker-review/section-register.csv) and [numbered crops](young-marker-review/README.md) give positions and alternate registrations.
* Of 138 sections, 115 contribute 314 rows. Sections 79, 84 and 102 add 1, 7 and 13 cm of basal ash. Sections 86, 135, 136, 146, 147 and 149 add joined pumices of ≥1,200, 1,000, 60, ≥500, 550 and ≥300 cm. Section 135 also has 7 cm of basal ash. Count J once even if repeated in both tables. Twenty sections have no usable Th reading in these four units. Retain the duplicate safeguards on 47, 103 and 128.
* [Buckland S1](../../sources/mazama/buckland2024-s1.xlsx), samples MZ18061, 065 and 088, supplies 44 cm UPU and 12 cm LPU at Mount Bachelor and 35–40 cm UPU at Upper Kirk Road. The latter excludes 20 cm of slope cover. The [2020 photograph](https://doi.org/10.1007/s00445-020-1362-1), Fig. 3a, gives 7.6 cm of fine ash at Bachelor. Keep its assignment ambiguous given the [contact discrepancy](../../../comparisons/phase-fields/mazama/CONTACTS.md#mount-bachelor). No additional 64 cm total enters.
* At Newberry, Young pp. 94, 130–131 describes 30–40 cm of underlying pumice across the three medial exposures, then 7 cm of dark sand and 3 cm of vitric ash at this exposure. The sand could mix co-Plinian and early co-ignimbrite material. Only the cap with 33% mafic scoria constrains CIA. The coordinate locates the caldera. Do not copy the shared range to a different Bachelor pit or a guessed Fort Rock station. The Fort Rock cap (1.5 cm) and Elkhorn homogeneous ash (20–22 cm) still lack unique locations in the [other sections](additional-localities.csv).
* [Cummings et al.](https://doi.org/10.4236/jwarp.2014.619158), pp. 1764–1766, place the local lower pumice at Wilshire within UPU. Retain ≥87 cm. No such tie is assumed for the residual Section 5 bed, Round Meadow, Gold Lake, North Twin or the [other local components](BOUND_REVIEW.md). The [Kootenai section](DATED_SECTIONS.md) preserves BCV1 and BCV2 separately at 1.5–2 and 0.5–1 cm. BCV3 has no thickness. The 2 cm minimum on the combined target stays in the principal survey only.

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

## Expanded climactic survey

[307 reported sites](../../inputs/mazama-expanded-reported.csv) · [Fitting input](../../inputs/mazama-expanded-fitting.csv) · [Three-scale isopachs](../../../eruptions/mazama/results/expanded-transport-trend.png)

This edition transfers the Saanich transect and the Twin Lakes trench into the climactic fit. Reproduce it with `tephra-isopachs fit data/inputs/mazama-expanded-reported.csv --model angular-reach+transport-trend --numerics accelerated --output results/saanich` in a fresh directory. The original run used the name `mazama-transfer` on the plate. The [registry](../../datasets.json) supplies both the fit input and map hashes.

At base `d3b33665`, compare `mazama` with a copy of the [reported survey](../../inputs/mazama-young-sections-reported.csv) using `tephra-isopachs fit` with `--model angular-reach+transport-trend --numerics accelerated`. Append `169S-1033B`, `169S-1034B` and `V2023-T1` in that order using matching phase-table columns. Leave both vent fields and unmatched fields blank in these three rows. The copy has SHA-256 `8b133f7648a6300e499dc02d5c8455933138fc90d4db2cdb0693872003fc8d51`. This assumes all three packages represent local climactic fall. The nine additional Young sections lack an isolated climactic reading. A joined lower and upper pumice thickness can exceed the climactic part, while unmeasured ash can increase the total. Thus the joined number does not even give a one-sided bound on the climactic deposit. The three isolated basal ash readings also lack a secure tie to that window. All nine belong in the phase register.

The median integral moved from 102.365 to 102.637 km³. The extended fit gives 0.93 and 0.92 cm at the two 2 cm marine beds and 36.4 cm at the 70–80 cm trench. Each lies on the thin side of the observed constraint. Geographic measured log loss changed from 1.900 to 1.890, 95% coverage from 86.2% to 86.5% and interval loss from 3.042 to 3.084. Minimum exceedance loss stayed at 0.688 to three decimals. Outer-band measured loss moved from 1.574 to 1.563 at 95% coverage.

The test groups changed with the survey. Each geographic holdout of a Saanich hole buffered the other hole out of training. The quadrant holdout excluded both together. Quadrant measured loss rose from 2.350 to 2.382. These checks show sensitivity to the choice of sites. The published gap-thinning fit retains the 304-site edition.

The northeast lobe persists and the 1 cm contour encloses 279 of 307 sites. The largest gap spans 63.2° and contains 2.39 km³ of extrapolated material. The pointwise quartile surfaces integrate to 69.62 and 155.8 km³. They supply no joint volume interval. Survey-majority extrapolations give 91.32 km³ for the multi-segment exponential, 381.95 km³ for the power law and 328.15 km³ for Weibull. The distal tail remains poorly constrained.
