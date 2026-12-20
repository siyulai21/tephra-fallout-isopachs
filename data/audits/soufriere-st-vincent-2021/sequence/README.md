# Can a whole deposit be reconstructed from the St Vincent survey?

The [subsequent principal edition](../AIRFALL.md) identifies which of these candidates were usable. The arithmetic below preserves the earlier screening decisions.

[Early-unit study](../README.md) · [Station crosswalk](stations.csv) · [Map comparisons](panels.csv) · [Label exchanges](exchanges.csv) · [Checks](checks.json)

**Whole-deposit observations exist. A complete primary-fallout depth generally cannot be recovered by adding the available units.** This supplementary audit was made after registration of U1 and U2. It leaves both surveys and all their registered contrasts unchanged. No positive late-unit number below is an additional measurement for either fit.

The physical question matters. A sequence can preserve distinct early beds yet lack its original surface. Some upper units occur only locally. Conversely, an apparently complete section can contain deposits from pyroclastic density currents (PDCs) or redeposition. A lower bound on the **preserved** whole thickness follows from the sum of disjoint surviving parts of the **same exposure on the same occasion**. It requires the units and total to be measured compatibly. A one-sided constraint on primary fallout additionally requires excluding net accumulation by redistribution and other processes. These conditions are not established site by site.

## Five maps, one arithmetic check

[Cole et al.](https://doi.org/10.1144/SP539-2022-292), §2 and Fig. 10, supply hand-drawn isopachs by Expert 1. Panels a–d cover U1, U2, U3 and combined U4–7 respectively. Panel e reports **total tephra thickness**. All five panels use mm. The contour estimates and panel f's offshore interpretation add no observations. The paper describes a common land dataset but does not state for each e label whether it was measured directly or assembled from separate entries. The [early-unit table](../../../sources/soufriere-st-vincent-2021/constantinescu-s1.csv) from [Constantinescu et al.](https://doi.org/10.6084/m9.figshare.23507363.v1), in cm, has no late-unit column.

- The [transcript](../../../sources/soufriere-st-vincent-2021/cole-figure10.csv) retains 304 mark candidates. Grouping them by possible identity yields 58 across all five panels and seven in d and e only. Among the 65 e candidates, 26 numerals were read as clear, 27 tentative, nine obscured, one blank and two groups unresolved. Of the 79 S1 rows, 53 have individual candidate groups, 11 belong to one of the two clusters, and 15 have no assignment. This leaves ten extra map groups XA–XJ without a secure S1 tie. **The number of independent measurements remains unknown.**
- [Panel positions](../panel-matches.csv) and [registration](../MAPS.md#geometric-checks) are separate from numerals. In `panels.csv`, `stable_nearest_panels` lists panels for which the proposed station is nearest and the gap to the second station exceeds twice that panel's largest held-out positional residual. A shift of the mark by up to that residual cannot reverse this nearest-neighbour comparison. The radius is a diagnostic, without a probability interpretation. It only concerns the dot. A neighbouring numeral can still be assigned incorrectly. In e this check holds for 24 of 26 clear labels. At 40 and 41 the suspected duplicate pairs 40/46 and 41/47 are too close. The `e_in_hull` flag records whether C10e's mark lies inside the anchor hull.
- `stations.csv` preserves original S1 coordinates (WGS84 UTM 20N), depth strings, accepted early depths, and distance to the study's PEST origin. This is not distance to the old crater rim. `nearby_context` indexes [Cole sections](../section-comparison.csv) and the first two [Frey and Horwell links](../survey-overlap.csv) where they are within 100 m. A question mark after a section marks an alternative identification or tentative photographic tie. Proximity is insufficient to merge exposures.
- `e_minus_read_mm` subtracts available component numerals from e at one proposed group. A negative number means their sum already exceeds the total. `labels` records what was used. `complete` means five panel numerals were readable under that test. Printed zeros count as numerals **for arithmetic only** and are flagged. Blanks, unresolved clusters and missing labels never become zeros. No test produces a model input.
- The clear test requires clear numerals, the inclusive stress test also uses tentative numerals with their digit values. Both hold the shared 2 and newly disputed labels described below. Allowing every numeral a ±0.5 mm change, even a zero or decimal, is an illustrative rounding test. A component excess beyond the combined margin can be diagnosed with an incomplete sum. A deficit requires all four component groups. This is no estimate of precision, and the allowance could be too small for totals rounded to a coarser step.

| Five readable labels | Groups | All positive | Exact equality | Components too large after allowance | Components too small after allowance |
|---|---:|---:|---:|---:|---:|
| Clear | 9 | 6 | 6 | 2 | 0 |
| Including tentative | 36 | 26 | 9 | 11 | 10 |

Only three of the **six all-positive clear** sets close exactly. The nine clear sets reduce to the following comparisons. The original [panels](../figures/README.md) remain the authority for reading the numerals.

| Candidate | U1 + U2 + U3 + U4–7 (mm) | e (mm) | e minus sum (mm) |
|---|---:|---:|---:|
| 6 | 0 + 20 + 10 + 10 | 40 | 0 |
| 9 | 5 + 25 + 10 + 10 | 50 | 0 |
| 16 | 55 + 20 + 15 + 10 | 90 | −10 |
| 17 | 50 + 25 + 5 + 25 | 80 | −25 |
| 21 | 0 + 10 + 5 + 5 | 20 | 0 |
| 25 | 2 + 5 + 2 + 3 | 10 | −2 |
| 33 | 0 + 13 + 7 + 10 | 30 | 0 |
| 40 | 7 + 25 + 5 + 8 | 45 | 0 |
| 41 | 5 + 23 + 6 + 10 | 44 | 0 |

At 26 and 27 the clear a–c components already exceed e by 3 mm each without assigning anything in d. These are selected, dependent comparisons with informative missingness. Their frequencies cannot estimate error rates for the survey. At 17 the northern marks are outside the C10e control hull. Although all five marks pass the nearest test and e is only 11 m from the proposed location after registration, the late numeral assignment remains conditional. A second reader independently found d = 25 and e = 80 at the proposed 17. The equality of a + b + c with e here cannot establish which units were included.

## What a mismatch can and cannot resolve

If both S1 values are positive, convert each from cm to mm before comparing with an individual e reading, including tentative e. The printed early sum exceeds e at **16** (95 versus 90), **27** (17 versus 15) and **28** (52 versus 20). For 16 and 27 there are credible label exchanges. For 28, the uncorrected U1 alone is twice the whole-sequence mark. The independent agreement on a = 4 mm, b = 12 mm and e = 20 mm, and its well-separated position, remain important [reasons for the conditional correction](../MAPS.md#why-change-28). The total alone would be insufficient.

- **Shared 2.** At 28 the early map readings plus c = 3 give 19 mm. The single 2 between 8 and 28 in panel d has three mutually exclusive readings in [the checks](checks.json), under `shared_2_mm`. Assigning it to 28 gives 21 mm, still compatible with 20 under the rounding exercise. Leaving it unassigned or placing it at 8 leaves U4–7 unknown at 28. At 8, with an uncertain 5 and a clear 20, the available subtotal changes from 25 to 27 mm if the 2 goes there, with c unresolved and e = 30. Neither residual is a direct observation of a missing layer.
- **Touching labels.** [Exchanges](exchanges.csv) considers each possible interchange of unequal a–e readings within 7/27, 11/16 and 23/24. No reading is copied to both. At 7/27, every assignment overfills at least one total beyond the allowance even with d missing. At 11/16 the only compatible partitions swap d alone or the complementary abce set, conditional on the tentative 1 at 11. At 23/24 only exchanging a or its complement among unequal labels (bce) passes. Complementary assignments exchange the station names and cannot resolve identity. These tests do not license correction by arithmetic.
- **North coast reread.** In [b](../figures/C10b.svg) a single conspicuous 10 below and left of S1-18 could belong to 56 instead. Neither reader could securely identify a separate 20 for 18 on reinspection of both manuscript copies. The original `clear` flags for b at 18 and 56 overstate the evidence. In [e](../figures/C10e.svg) the tentative 80, 90 and 90 at 18, 19 and 56 lack three unambiguous assignments. `held_panels` and `e_held` suppress these numerals in comparisons while retaining the original transcript. Inspect b near (928.5, 156.7) and (916, 153.9), and e around (889, 731) and (883, 722) in the [native 1431 × 1679 figure](../../../sources/soufriere-st-vincent-2021/cole-figure10.jpeg). The [alternate copy](../../../sources/soufriere-st-vincent-2021/upstream.csv) is `seq21-pearl.pdf` p. 40 at 1378 × 1617. The directly tabulated U2 depths for 18 and 56 remain 2 and 1 cm.


## Named exposures and the actual scope of a total

| Source and location | Evidence in mm | Interpretation |
|---|---|---|
| [Frey Table S1](../../../sources/soufriere-st-vincent-2021/frey-s1.csv), Old Sandy Bay and Sandy Bay School | One 100 at Old Sandy Bay alongside a U2 specimen. Four samples from U1, U2 and U5 at the school carry the same 140. | Keep two locality totals. The nearest S1 positions are 11 and 15 within about 1 m. Their e readings are 115 and 130. The [Sandy Bay section](../section-comparison.csv) spans approximately 128–132, depending on the surface. Labels near 11 and 16 complicate assignment. Proximity is strong evidence of shared survey locations, weak evidence of independent visits. |
| Frey Table S1, Jacob's Well | Seven samples of U1, U2 and U3 share a 700 total. The summary in [Frey et al.](https://doi.org/10.1144/SP539-2022-291) also mentions U5 in January 2022. | Keep one reported total, with a discrepancy in unit coverage. Nearest S1-70 is 26 m away and 64 is about 87 m away. Neither the CP cluster's 700 nor a U1 zero at 70 identifies the exact exposure. [Cole et al.](https://doi.org/10.1144/SP539-2022-292), Fig. 4d and accompanying text, place PDC deposits interbedded with U3–5 around Jacob's Well, above basal U1 and U2. Contamination at Frey's section remains unproven. |
| Frey, Rabacca and summit | Two U5 samples at Rabacca list N/A. The summit row concerns the dome. | No whole-event depth at either locality. The text dates Rabacca collection to 11 April, before the end of the explosive sequence. Sample diameters are not layer thicknesses. |
| [Horwell Table 1](../../../sources/soufriere-st-vincent-2021/horwell-table1.csv), Richmond Vale Academy tabletop, 26 April 2021 | U1 5, U2 40, U3 20, U5 20, U6 20. Count the two U2 and two U3 aliquots once per unit. Five listed units subtotal 105. S1-3 is within 1 m. | Useful comparison with the nearby measured-section drawing (about 103), and e (tentatively 120). U4 and U7 are unreported here. The [paper](https://doi.org/10.1144/SP539-2023-46) indicates possible exposure to rain. The 105 is conditional on non-overlap and a common exposure. A defended whole-event total, a primary lower limit or a 15 mm missing component do not follow. |
| Horwell, Barrouallie and Troumaca walls, 1 and 3 May | Two Barrouallie subsamples of one 10 deposit, adjacent to S1-20 and e = 10. Troumaca descriptions conflict between a lower 35 and the upper 10 of a 35 deposit. Nearby e is tentatively 30. | Do not count aliquots separately or add 35 + 10. The calendar and exposure could differ from S1. A surface can lose or concentrate ash. |
| Cole Fig. 3c and d | Printed totals 300 at River Bed and 450 at The Bench, respectively. | Compare River Bed with C2-602 (approximately 289–304), possible 62 and a tentative 280 in e. The Bench lacks a unique tie. Both are near the crater in the sector of mixed depositional processes. |
| Cole Fig. 3e | Dark View falls caption, Loc 38, 38 total. | The labelled section C2-37 suggests about 53. Compare e = 38? at 37. Table S1-38 is on the opposite flank. Do not migrate it or assume a single exposure. |
| Cole Fig. 3a, b and f | Owia, Dry Wallibou mouth and Jacob's Well, respectively. | No explicit totals in these captions. The upper part is cut by the frame in a and b, with b showing a tape near 17–18 cm at the base. Compare the Dry Wallibou drawing at about 192–202 mm. Panel f scales lapilli in U4. The U3 label at Owia is evidence against presuming a locally complete U1 + U2 from the photograph. |

The [nine profile measurements](../section-comparison.csv) include two definitions where large clasts or a thin surface bed affect the top contact. The [time and preservation review](../CHRONOLOGY.md) covers the limited sampling windows. The more distant initial survey ran from 25 April to 10 May 2021, and the proximal survey extended into early 2022. No S1 visit day is supplied. Photographs and samples taken at different times need not record the same thickness, even at a shared GPS location.

Cole §2 describes a paired U3 lapilli horizon with intervening ash, U4 ash with scattered clasts, a distinct but uneven upper U5 surface in the east and U6 and rare U7 limited to the southwest. Large U3 clasts can protrude through U4 into U5. These thickness conventions may not partition the same upper surface. The prose and Table 1 give different maxima, including about 12 vs 8 cm for U4 and 5 vs 6 cm for U5. U6 is individually up to 10 cm, collectively up to 20 cm. No regional maximum gives a value for a missing site entry. A statement that U6 and U7 are restricted to the southwest does not supply a measurement for U4–7 at southeastern 28.

Aerosol fallout associated with PDCs and ground-hugging flow deposits need separate accounting. Cole discusses possible co-PDC contributions to the U3–4 fine ash. Bulk flow deposits would not belong in a primary-fallout reconstruction. [Phillips et al.](https://doi.org/10.1144/SP539-2022-313) document fallout beneath syneruptive lahar deposits at both Wallibou mouths and erosion during later events. Rainfall on 12–13 April, the 27 April–5 May wet period and the later exposure to Hurricane Elsa are [documented risks](../CHRONOLOGY.md). No time-specific loss or compaction factor can be assigned here.

## A physical scale check at the green dot

[Constantinescu et al.](https://doi.org/10.1144/SP539-2023-38) identify a green dot in Fig. 1 as the section in Fig. 2. The [graticule registration](../panel-matches.csv) places it 21.5 m from S1-49, with the next candidate 951 m away. The [e panel](../figures/C10e.svg) gives a tentative 98 near 49. Table S1 gives only 3 and 40 mm for U1 and U2. The stroke in c supplies no depth. A tentative 20 in d cannot complete the sequence. The schematic beside the photograph identifies U3 and other layers, which rules out interpreting that stroke as an observed zero conditional on a common section.

On the native **1424 × 801** photograph, pixel rows increase downward. Fit `y = (a + b d)/(1 + c d)` to the nine right-hand 20–100 mm tape graduations from row 593 to 51. Use the darkest horizontal lines near the visual picks as a check and withhold the left-hand 1–4 inch markings. The [calculation](checks.json) gives a maximum residual of 0.8 pixel, a largest one-tick deletion residual of 1.0 pixel and an inch-scale discrepancy up to 3.6 pixels. The implied foot lies near row 723. A straight-line calibration gives row 731 and larger errors. The two sides of the tape also differ in horizontal position, with slightly sloping tick marks.

At the tape the putative dark U1–soil contact spans roughly rows 700–715. The irregular boundary near 673 appears higher in the sequence. For a surface near rows 39–56 the two calibrations give about **95–101 mm** including the light blanket. With the top below it at 76–89 they suggest roughly **90–95 mm**. A second visual inspection also placed the upper surface around 39–48 and base around 700–715. These are checks on visible scale. The camera angle, parallax between tape and bed, blurred edges, relief, choice of surface and exact exposure identity are unresolved. The outer values are illustrative, without uncertainty coverage. Keep the comparison as broad corroboration of the order of magnitude, with no new data row.

## Replay

From the repository root, run the following commands.

```sh
.venv/bin/python -m benchmarks.st_vincent_sequence
.venv/bin/python -m pytest -q tests/test_st_vincent_sequence.py
```

The [driver](../../../../benchmarks/st_vincent_sequence.py) checks the four machine outputs byte for byte. Add `--write` to rebuild them. `checks.json` binds the eight source and crosswalk inputs. The [upstream register](../../../sources/soufriere-st-vincent-2021/upstream.csv) pins the manuscript PDFs. Optional `--cache /path/outside/repository` checks original images by byte offset, size and digest plus tick positions on the Fig. 2 JPEG. Add `--fetch` to retrieve missing originals. Cole's Fig. 3 comes from PDF p. 39 of `seq21-uea.pdf`. The table, photos, section drawings and maps remain related views of the eruption. Distinguishing field totals from calculated ones will require original station logs with visits, surfaces, contact rules and treatment of PDC deposits.
