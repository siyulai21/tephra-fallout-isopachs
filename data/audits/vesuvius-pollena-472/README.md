# Somma–Vesuvius · Pollena, 472 CE

The [Smithsonian Global Volcanism Program](https://volcano.si.edu/volcano.cfm?vn=211020&vtab=Eruptions) dates the start to 5 November 472 CE and lists **VEI 5**. The 6 November end date is uncertain. The classification is disputed. [Giudicepietro et al. (2025)](https://doi.org/10.1038/s41598-025-18441-9) give VEI 4, and [Vona et al. (2020)](https://doi.org/10.1016/j.lithos.2020.105658) describe this sub-Plinian eruption type as VEI 4. Selection here follows the GVP event classification. The model reconstructs one component of the eruption and cannot resolve that disagreement. The separate 1631 event, listed as VEI 5 with a question mark by GVP, stays outside this case.

## Deposit and field units

The target is the **total local primary airborne fallout**, including the main lapilli and interbedded ash sequence and the overlying late fine ash. [Di Vito et al. (2024), §4.1.1 and Appendix C](https://doi.org/10.5194/se-15-405-2024) describe late ash on the principal sequence or directly on the ground. C3 includes airborne co-ignimbritic ash. Their combined 10 cm isopach covers 837 km², compared with 569 km² in the earlier delineation cited there. These areas are context only. No thickness or position was read from isopachs.

The [Zenodo definitions](../../sources/vesuvius-pollena-472/zenodo-10814860.json) identify E, `472_PRIM`, as primary fallout and F, `472_ASH`, as the separately recorded primary ash. That distinction is more specific than the paper's general use of “primary” for both fallout and current deposits. The calculation adds E and F once. It excludes currents, the transported syn- and post-eruptive lahars in G and H, the entire 1631 sequence in I–L, and all lahar properties.

**Thickness units are inferred.** The spreadsheet headers omit the unit. Reading E–H as metres makes the 20 listed late-ash values in Nola 1–9 cm, consistent with the regional 1–14 cm in Appendix C1. At T15 in Pago del Vallo di Lauro, 0.62 plus 0.03 gives 65 cm, within C5's typical 50–70 cm. Acerra ash entries of 0.01–0.05 match the centimetric ash in C2. The paper also describes metre-scale lahar deposits in these sections. No single regional thickness replaces a field value. The replay multiplies by 100 and checks that every E and F value is within 10⁻¹⁰ cm of a whole centimetre before removing spreadsheet floating-point tails.

## Site reconciliation

The team compiled about 20 years of drill cores, outcrops, archaeological excavations, trenches and literature. Section 3.2 describes the field checks. The compiler does not identify an individual observer, survey date, core operator or detailed log for each entry. The primary-fall attribution at many sections therefore rests on the compilation. [Source search and limitations](../../sources/vesuvius-pollena-472/README.md)

The [workbook transcription](workbook-rows.csv) preserves all 592 data rows, including 19 continuations for lahar properties. The 573 locality IDs run from 1 through 575 with no 222 or 310. In [localities.csv](localities.csv), `DV472-014` means original ID 14, independent of worksheet row. C and D are WGS 84 UTM zone 33N metres converted from EPSG:32633 to longitude and latitude. The nine decimal places permit replay of the transformation. They do not measure survey accuracy. The reference is the GVP summit, 14.426° E, 40.821° N, a proxy for the historical vent.

| E and F evidence | Sites | Reported treatment |
|---|---:|---|
| Both positive, no erosion flag | 37 | Sum once as a measurement. Thirty-six have M = N. At ID 101 the erosion assessment is unavailable. |
| Both positive, erosion flagged | 17 | Preserved sum as a lower limit |
| Main sequence alone | 51 | Preserved main thickness as a lower limit. Includes T38, where the ash cell is explicitly zero. |
| Late ash alone | 18 | Preserved ash as a lower limit |
| Conflicting or overlapping numerical entries | 2 | IDs 146 and 288 reviewed below |
| No numerical primary reading | 448 | No original-thickness likelihood |

Column M flags erosion at a primary contact **or within the lahar**. A positive flag permits loss without proving that every underlying bed was truncated. A blank component can reflect absence, incomplete recording or loss. In the principal input each incomplete section supplies only the preserved minimum. The 86 minima enter the wrapped fit and maps at their reported values and are scored as one-sided events in field validation. All 123 accepted coordinates are distinct. [Reported input](../../inputs/vesuvius-pollena-472-di-vito-2024-reported.csv) · [Fitting input](../../inputs/vesuvius-pollena-472-di-vito-2024-fitting.csv)

## Checks on unusual sections and missing beds

- At Cimitile, IDs 146 and 147 are Pozzonuovo US1 and US2 separated by 1.4 m. US1 has 18 cm of main fallout and a literal 1 m of ash. US2 has 23 and 3 cm, with erosion. Nearby IM-CM1, about 13 m from US2, reports 17 and 5 cm. The US1 ash value is inconsistent with these local sections and the regional C1 sequence. The audit preserves the literal 118 cm sum without changing the decimal or counting two units of the same excavation separately. The accepted reading is US2's 26 cm minimum. IM-CM1 retains its separate reference and position.
- Nola_capanna, ID 288, has 0.10 m of main fallout alongside “The eruption is missing”. Its attribution remains unresolved. At T38, ID 36, the ash zero coexists with 5 cm of main fallout and an erosion flag. The site contributes that 5 cm minimum.
- ID 164, Lauro_villa, reports no visible fallout. Appendix C5 describes 70 cm at the villa locality while Fig. C11 explicitly records no exposed fallout inside the villa, possibly because of roofing. No assignment to this exact section is secure. IDs 235 and 236 pair a missing eruption with syn-eruptive lahars. At A05, IDs 337 and 431 give different absence labels at identical coordinates. AC3_36 and AC3_39 share coordinates but differ in lahar thickness, and Afragola IDs 183 and 239 both mark the eruption missing. No pair creates repeated quantitative evidence.
- The ledger retains all 448 blank primary records. These comprise 238 without an erosion assessment, 149 labelled missing, 51 with no visible fallout, seven marked eroded and three in anthropic fill. The [60 archive positions](archive-sites.json) cover 50 distinct no-visible-fallout positions, seven erosion records, two contradictions involving lahars and one disputed numerical attribution. No calibrated bed-recognition threshold, preserved host ceiling or intact surface is demonstrated for those positions. Transported ash cannot establish a local minimum. Blank entries elsewhere supply no evidence of zero deposition.
- At Vergine_castello, ID 240, 3.8 m in E at 4.19 km is the largest recorded main package. Sond_Palma and Stir boreholes also record several decimetres to more than a metre in E. The same source distinguishes lahars separately. The records remain minima subject to the compiler's facies attribution. The relatively thick ash at T36, Terzigno and Sant'Anastasia (33, 40 and 28 cm) is recorded in F. In particular T36 exceeds C3's representative 1–4 cm. The regional description supplies no defensible replacement for the site measurement. Closely spaced Stir, Saviano and Nola_Croce profiles keep distinct coordinates and profile numbers, although their preservation and mapping errors may be correlated.

## Geographic support

The accepted sites span 3.54–62.99 km. Of 123 positions, 122 lie within 25 km. Only ARIANO_2.14, ID 307, reaches the distal northeast. It has 5 cm in E, 7 cm in F, a separate 10 cm lahar in G and no erosion flag. This 12 cm point has disproportionate influence over a long unsampled interval. The measured-bed subset is confined to northeast and east sectors, with the north and northwest represented only by minima. No quantitative stations bracket the southern or western continuation. Sensitivity to removing the minima and to the distal point should be interpreted in light of this changing spatial support. [Coverage](coverage.csv) · [Numbered atlas](../../../eruptions/vesuvius-pollena-472/observations/README.md)

## How much the distal record changes the reconstruction

On the bearing from the summit through Ariano Irpino (61.89°), the last sampled point with at least 4 cm of median thickness lies 90 km from the summit. The test samples this ray every 5 km. Excluding the single distal observation shortens the reach by 35 km and reduces the integrated median map by about 40%. Treating only its 5 cm main bed as a defensible minimum gives an intermediate result. These are changes to the evidence used in separate fits.

| Input | Sites | Median map integral (km³) | 4 cm reach (km) | Median at Ariano Irpino (cm) |
|---|---:|---:|---:|---:|
| Accepted field data | 123 | 0.817 | 90 | 8.21 |
| Omit the 86 minima | 37 | 0.972 | 100 | 9.53 |
| Omit Ariano Irpino | 122 | 0.492 | 55 | 3.07 |
| Retain 5 cm at Ariano Irpino | 123 | 0.577 | 65 | 4.42 |
| Omit the three thick ash-only readings | 120 | 0.985 | 90 | 8.72 |

Omitting T36, Terzigno and Sant'Anastasia changes the local median at Terzigno from 99 to 253 cm despite the unchanged northeast reach. The 40 cm ash there constrains the fitted values near the summit under the convention of fitting minima as points. [Sensitivity results, including numerical checks and station predictions](wrapped-sensitivity.csv)

Run `python -m benchmarks.mediterranean_airfall --verify` to reconstruct and compare the transcription, ledger, probes, accepted tables and [checksums](provenance.json). [Case and results](../../../eruptions/vesuvius-pollena-472/README.md)
