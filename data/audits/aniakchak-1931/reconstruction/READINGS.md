# Evidence behind the T1 reconstruction

18 December 2026 UTC. This supplement revisits the [signed field inventory](../localities.csv). Keep the original 37 accepted observations and 65 other geolocated records. Four of the latter have stronger evidence for the presence of T1. None adds a thickness. The attribution here supersedes the earlier uncertainty for those four samples only. The [original classifications](../archive-sites.json) still identify the probes used in the experiment.

## Independent readings

The reference edition was `f8a75ce66628b250f79f56bb618107c5d55526d0`. Readers saved first answers before comparison. These are the requests, sources and substantive returns. No private scratch is needed for replay.

* A reader received only the [reading guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md), [Nicholson (2003)](https://scholarworks.alaska.edu/uaf_grad_geosci/91) with its N03 digest, printed page offset +14 and four targets. Identify T1 and qualifiers at 45, 50, 62 and AC-05 from pp. 25–26, A-1, A-2 and the logs, without proposed answers. The reader compared symbols at printed precision, cross-referenced ticks and adjacent stations, and retained incompatible readings. Locating logs by OCR exposed the longitude of 50 before inspecting the map. This was a fresh visual reading of the same survey.
* A separate reader assessed the same four plus 38 from the public [transcriptions](../../../sources/aniakchak-1931-t1/README.md) (`sections.csv`, `marks.csv`, `first-passes.csv`). The assignment identified incompleteness and absence as possible issues. This reader inherited editorial labels and could test interpretation only. Both readers agreed on the usable readings below.
* A third investigator looked for contradictory field evidence and independent depths in Alaska archives. The main return was the four probable occurrences and two sample windows below. I checked the original report, workbook and oxide table, compared the full chemical subset including uncertain units, and found an additional date conflict.
* The prediction reader received the reported table, masks and held-out predictions. Without a proposed ranking they identified the row convention and derived contrasts from the report bounds. I checked the ten matches separately from the input line numbers, compared both endpoints of each possible error difference and verified training, test and excluded sets against the [nine masks](../validation-masks.csv). A fifth reader traced publication dependencies at the reference revision without seeing the new fits. I checked the products against the actual release. Neither check supplies new observations.

I matched the [source digests](../../../sources/aniakchak-1931-t1/sources.csv), replayed the ten thesis panels, seven overlays and 191 marks, checked the Fig. 10 crops and returned to the original pages for disputed assignments. Use the [source replay](../../../sources/aniakchak-1931-t1/README.md) and [interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#aniakchak-1931-t1) to repeat the comparison. Figures 10 and 11 show different units. Printed pages below count from the thesis itself.

| Site and Appendix A pages | Reading and disposition |
|---|---|
| 38, 125–129 | Logged T2 reaches older volcanics. An unnumbered symbol on the crater line is hard to assign by itself. The log and wall discussion (pp. 42–48) support a non-detection. The model predicts 28.5 cm at this position, with pointwise quartiles 17.0 and 50.5 cm. Keep the contradiction visible. Exposure, erosion and detection threshold remain uncertain. |
| 45, 137–139 | The curved stroke beside 164 continues along the rim. The separate 150 labels a contour. T1 sums to 9 + 155 = 164 cm above ice, counted once. Retain as complete with a preservation warning. |
| 50, 140 | Explicit non-detection. The printed longitude −158.94856° is one degree west of the plausible −157.94856° supported by A-1 east of 158° W. Neither position securely identifies a Fig. 10 mark. Retain the [inferred position](../POSITION.md) for probing only. The model gives 0.676 cm there. Original GPS records could resolve this. |
| 62, 147 | Underlined 1 cm, distinct from 1.6 cm to the west at 61. The logged 0–2 cm includes zero. The arithmetic midpoint matches the map, but its construction is unknown. Preserve the local span and the reported minimum separately. |
| AC-05, 161 | Plain 0.2 cm is consistent with the logged 1–2 **mm**. Keep 0.1–0.2 cm. The 6–7 cm overlying bed is T2. |

## Rechecking the forecast failures

The [paired forecast comparison](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) implicated two nearby stations. On pp. 140–141, 51 has 2.8 cm, and 52 and 53 each have 1 cm on soil with underlined map labels. At 52 leave out 2 cm of reworked material above and retain the map repair of the longitude repeated from 51. At 53 leave out the separate 6 cm bed B. The failure at 53 persists without the position problem at 52. All three predictions are from a single distal test.

At site 31, [AVO sample ANI-31A](https://avo.alaska.edu/geochem/sample/63512) concerns 11–12 cm. Adding the other 3.5 cm in the opening fall (p. 122) recovers the registered 14.5–15.5 cm. Counting the sample as a second station or replacing the unit by one layer would misstate the evidence.

## Four likely T1 occurrences

Bacon et al. (2014), [USGS Professional Paper 1810, pp. 62–63](https://pubs.usgs.gov/pp/1810/downloads/pp1810.pdf#page=70), identify four basal dacitic pumices with T1 but omit their sample names in that discussion. The [B1 worksheet](https://pubs.usgs.gov/pp/1810/downloads/pp1810_appendixB_tablesB1B2.xlsx) and the text agree on a distinctive group. Use the registered PP1810 and PP1810B versions, recovered here via the public archive mirrors.

**Provisional correlation.** In B1 select column F equal to Q31t (36) or Q31t? (6), excluding Q31l (14). Keep recalculated SiO₂ in the inclusive 65–69 wt% range (J). In the [eleven retained rows](basal.csv), all four descriptions of basal material in H–I coincide with K₂O 2.315–2.370 wt%, Zr 191–195 ppm and Y 39 ppm. The seven others have at least 2.420, 206 and 40 respectively. Columns A, J, R, AB and AC give identifier, SiO₂, K₂O, Zr and Y. Round the oxides to two and three decimals respectively **after** selection. These are descriptive separations within this subset. The elements need not be independent, and the screen is retrospective.

| B1 worksheet row | Sample | Locality | Bearing and distance from Main Crater |
|---:|---|---|---:|
| 18 | 97ANB45f | Cobweb lava | 57°, 2.46 km |
| 28 | 98ANB65A | Above Half Cone | 10°, 2.77 km |
| 246 | NA93-94a | West of Bolshoi Dome | 64°, 4.71 km |
| 269 | NA94-20c | Southeast of Main Crater | 120°, 1.43 km |

Distances use the WGS84 inverse from the principal origin to B1 columns D and E (NAD83, positive west), treating datum differences as negligible at this scale. The [probe IDs](../localities.csv) prepend `PP1810B-` to the row. The southeast sample supports some fallout near the crater. It cannot resolve a non-detection on the wall itself.

**Unresolved chronology.** Browne et al. (2022), [PR126 Appendix F](https://dggs.alaska.gov/webpubs/data/pr126_Appendix-F.zip), SHA-256 `9d17049e72be00a3b4ec4a1ed9202cf831be4e68d80add149c01fa7fe21bb94f`. In `pr126-appendix_f_FeTi_oxides_data.csv` count the header as 1. Rows 176–187 place 97ANB-45f in the basal few centimetres. The separate 97ANB-45a (167–175) comes from 47–50 cm above the base. Rows 188–200 place 98ANB-65a in the basal 10 cm. Names, descriptions and coordinates support the links to B1 rows 18 and 28. But Appendix F's `emp_analysis_date` (11 November 1993 and 15/18 April 1995 respectively) predates the 1997 and 1998 collection years in B1 column B. Retain the discrepancy. These repeated oxide analyses describe sampling windows. They supply neither a T1 boundary nor a reliable minimum.

## Reproduce the sample check

With the two public downloads available locally, run the [optional source check](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks/aniakchak_1931_basal.py) from the repository root.

```sh
python -IS benchmarks/aniakchak_1931_basal.py /path/to/pp1810_appendixB_tablesB1B2.xlsx /path/to/pr126_Appendix-F.zip
```

The check authenticates the files before opening their contents, reconstructs the eleven B1 rows using the stored concentrations, checks the basal descriptions, then reports both chronology conflicts. Without the source files the [table tests](../../../../tests/test_aniakchak_1931_reconstruction.py) can check sample identity and chemical separation only. The USGS concentration subset is attributed above. This supplement retains factual findings and local replay instructions. Source pages, analyses of individual crystals and institutional copies stay outside the release.

## What could change the result

Searches for the 1931 opening ash, AC-05, Meshik, Port Heiden and Ugashik in AVO, USGS, DGGS, NPS and indexed historical reports, including Russian-language ashfall terms, yielded no additional located measurement isolated to T1. The complete [2011 article](https://doi.org/10.1016/j.jvolgeores.2011.08.002) was unavailable in this check. Seek the original trench and acquisition logs for 97ANB-45 and 98ANB-65, explicit subunit boundaries and the field books for the thin eastern and southwestern ash. Do not infer a T1 depth from undivided May ash, an oxide analysis or an unlabelled symbol.
