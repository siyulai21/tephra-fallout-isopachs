# Locating the Ho bed in Lago Unco

[Current eleven-section survey](POLLUX.md) · [Earlier inputs and ledger](https://github.com/siyulai21/tephra-fallout-isopachs/blob/bb9e0cd8e3077c2d956faf05f3087a1f28e83b70/data/audits/hudson-ho/README.md)

## Historical reconstruction · 26 December 2026

The [Unco revision](unco-provenance.json) has 9 stations. Angular Reach with regional flanks gives a median-map bulk volume of **22.329 km³**, compared with [22.170 km³](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e4827944417b22aa250871d175fcd3b98713c28c/eruptions/hudson-ho/results/angular-reach+regional-flanks/report.json) on the previous survey. [Three-scale map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/hudson-ho/results/angular-reach+regional-flanks/deposit.png) · [Holdout results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions/hudson-ho/results/angular-reach+regional-flanks/report.json)

The median at PC1103 E is 47.04 cm against the observed 60 cm. Both editions use nine lake records and outer-only validation within the geographic and distance designs. There is no eligible quadrant score. The proxy correction leaves the western flank and near-vent thickness unconstrained.

The tables give negative log loss by observation type and nominal 95% coverage for measurements. Lower loss is better. Coverage averages the individual fold percentages. Counts refer to held-out observations. A dash marks an unavailable score. The outer split uses distance. Membership unchanged.

**Revised survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 0.724 (9) | 87.5% | — | — | — |
| Outer distance band | 0.935 (3) | 100.0% | — | — | — |

**Previous survey**

| Held out | Measured loss (n) | 95% coverage | Minimum loss (n) | Upper limit loss (n) | Range loss (n) |
|---|---:|---:|---:|---:|---:|
| Geographic blocks | 0.726 (9) | 87.5% | — | — | — |
| Outer distance band | 0.940 (3) | 100.0% | — | — | — |

## One drive with two published positions

[Weller et al. (2014)](https://doi.org/10.1007/s00445-014-0831-9),
[Fig. 3](https://media.springernature.com/full/springer-static/image/art%3A10.1007%2Fs00445-014-0831-9/MediaObjects/445_2014_831_Fig3_HTML.gif),
explicitly labels the radiograph **Lago Unco PC1103 E**. Ho
straddles T8 and T9 between the 17,300 and 17,440 cal yr BP markers.
The [drive transcription](drives.csv) of Table 2 gives T8 at 78 cm to
T9 at 38 cm. Keep the bounded 60 cm bed, once. The other 60 cm
reading in PC1103 D spans T8 at 30–90 cm and supplies no separate
control here.

[BOOM](https://github.com/consuelola/BOOM/blob/6971f2dc2d5cf945006a06a680e35bda24564218/assets/Data/BOOMDataset.csv)
locates both sets of samples in **PC1103 E**. Its [published dataset
description](https://doi.org/10.1016/j.quascirev.2023.108254) and
the [analysis crosswalk](analyses.csv) identify the compilation.
Record numbers below count the CSV header as 1.

| Records | Materials and cross-check | Latitude, longitude |
| --- | --- | --- |
| 11324–11326 | T8 UCIAMS-122978 and CAMS-159614 about 30 and 25 cm above Ho, T9 CAMS-159613 about 20 cm below Ho | −45.574722°, −71.718888° |
| 16378, 16424–16425 | T9 bulk ash and [Weller et al. (2015)](https://doi.org/10.1007/s00445-015-0991-2) CS-2612 in T8 and CS-2700 in T9 | −45.571848°, −71.716663° |

The dated-sample position falls in the lake. The chemistry position
falls on grassland. Use the former as a **lake proxy**, 364 m
southwest of the latter. This is a choice between published coordinates
for the same drive. It is not a relocation to a pixel centre.
The original paper identifies the core and bed. The decimal positions
come from the compiled records, not an independently surveyed GPS log.
The ash aliquot widths and organic sampling intervals do not measure
fallout.

## Independent spatial checks

For each position inspect [ESA WorldCover 2020](https://doi.org/10.5281/zenodo.5571936)
v100 and [2021](https://doi.org/10.5281/zenodo.7254221) v200 in
S48W072. Use the containing cell in the unresampled geographic
grid. For longitude λ and latitude φ the zero-based column and row are
`floor((λ + 72) × 12000)` and `floor((−45 − φ) × 12000)`. In a
241 × 241 cell window centred on that cell, take the shortest WGS84
geodesic from the reported point to a cell centre of opposite water
status. Class 80 denotes permanent water and 30 denotes grassland.

| Position | Row, column | Classes in 2020 / 2021 | Distances in 2020 / 2021 |
| --- | --- | --- | --- |
| Dates | 6896, 3373 | 80 / 80 | 76 / 66 m to non-water |
| Chemistry | 6862, 3400 | 30 / 30 | 161 / 180 m to water |

The two modern grids check location, not late-glacial shorelines.
The coarser GSHHG field remains land at both points. © ESA WorldCover
project 2020 and 2021, CC BY 4.0. Contains modified Copernicus Sentinel
data processed by the ESA WorldCover consortium.

Replaying all seven [withheld-point checks](positions.csv) on
[Fig. 2](https://media.springernature.com/full/springer-static/image/art%3A10.1007%2Fs00445-014-0831-9/MediaObjects/445_2014_831_Fig2_HTML.gif)
first reproduced the earlier offsets of 79–474 m. Unco's own offset
increases from 79 m to 309 m after the move. All offsets now span
155–525 m. The regional station symbol therefore leaves genuine
position uncertainty. The core identifier and both water checks
carry more weight here than the regional map centre. No contour
was used.

## Scope of the review

At Mellizas the retained point is in water in both years. At El Toro
both candidate positions are in water on different lakes and the
original drive assignment remains decisive. No separate drive
position for the other repeated Ho readings was established.
The Shaman candidates do not resolve to permanent water in either
year. Retain the published whole-minute proxy rather than guessing a
core position in the intermoraine depression. This check supplies no
basis for revising the Shaman correlation. The forward search from
Weller, the Castor study and the upper Cisnes sequence, including
Spanish repository records, supplied no new separately measured bed.

The publisher’s Table 1 and 2 HTML pages were unavailable on this
pass. The retained editions in the [source manifest](provenance.json)
and local transcriptions were checked against the retrieved figures
and the six BOOM rows. The retrieved SHA-256 fingerprints match the
registered editions of BOOM, Fig. 2 and Fig. 3.

## Ho and the older Z3 horizon · 28 December 2026 UTC

**Keep PC1103E at 60 cm and PC1106A at 68 cm, with an unresolved basal-depth conflict in both logs.** The [drive register](drives.csv) preserves Weller et al. (2014) Table 2. The later chemistry sheets locate samples of a separate eruption inside those nominal depth spans. The widths attributed to Ho are more defensible than an assumption that every centimetre between the printed offsets belongs to Ho. Neither site supplies two Hudson phases. The [eleven-section survey](POLLUX.md) and phase rows remain unchanged.

[Weller et al. (2015)](https://archimer.ifremer.fr/doc/00497/60839/64295.pdf), Table 1 p. 5, Table 6 p. 14, Fig. 8 p. 17, group Z p. 21 and [Table S2](https://archimer.ifremer.fr/doc/00497/60839/64305.xlsx) rows 63–64 distinguish high-abundance Hudson Z2 (Ho or H0) from low-abundance mafic Z3 (Macá, Cay or a minor centre). Read rows 3–7 of the following analytical tables by column. In [BOOM](https://github.com/consuelola/BOOM/blob/6971f2dc2d5cf945006a06a680e35bda24564218/assets/Data/BOOMDataset.csv), the corresponding Z3 rows have unknown volcano and event codes but identify Z3 in the comments. Repeated chemical analyses add no thicknesses.

* **Unco.** [S7](https://archimer.ifremer.fr/doc/00497/60839/64310.xlsx) B1 identifies PC1103 E. AG–AH place Ho in T8 at 90 cm and T9 at 0–3 cm (CS-2612, CS-2700). AI identifies Z3 at T9 37 cm (CS-2613, BOOM 16663). AJ–AK put Mentolat MEN0 at 42 and 43–45 cm. The Ho base reported in 2014 at T9 38 cm would cross that Z3 sample. The later Table 1 gives **58 cm** for Ho and 1 cm for Z3 at Unco. Its Fig. 8 and S7 identify E, so 58 cm is a credible sensitivity value. Table 1 specifies only the lake, and neither the chemical samples nor the schematic supplies revised top and base offsets for E. Retain the drive-specific 60 cm also reported in D. Infer complete coverage from the bracketing sediment, with uncertainty in width.
* **Las Mellizas.** [S8](https://archimer.ifremer.fr/doc/00497/60839/64311.xlsx) covers both A and B. AK identifies Ho in A T6 at 97 cm (CS2031). AL–AN identify Z3 in A T7 at 62–64 cm (CS2032 and repeats, BOOM 16676–16678). AO–AP give MEN0 at 73–76 cm. The 2014 description of Ho entirely within T7 from its start through 68 cm conflicts at both ends. The later Table 1 still reports 68 cm for Ho with a separate 2 cm Z3. Retain the reported Ho thickness and partial coverage. [S1](https://archimer.ifremer.fr/doc/00497/60839/64304.xlsx) rows 14–16 and 19–20 put the Unco dated samples on either side in E, but the upper Mellizas sample in A and the lower in B. The latter cannot verify recovery across the A join.

The 2015 Methods describe nominal metre advances in multiple cores per lake. The discussion of mixing on p. 15 explains the loss of internal structure. No verified common depth correction, overlap length or compaction factor joins these sources. Subtracting a Z3 width would assume the exact amount of overlap and ignore intervening mud. The [2018 online chronology](https://doi.org/10.1017/qua.2018.81), Figs. 2–3 and Table 5, places Ho at 18,459 ± 497 and Z3 at 18,497 ± 712 cal yr BP. The uncertainty overlaps. The two ages cannot identify a single eruption.

The eight [Cambridge supplements](https://www.cambridge.org/core/product/identifier/S0033589418000819/type/journal_article) 001–008 show Espejo, Quijada, Churrasco, Élida, Mellizas, El Toro, Tranquilo and Unco. [005](https://static.cambridge.org/content/id/urn:cambridge.org:id:article:S0033589418000819/resource/name/S0033589418000819sup005.tif) and [008](https://static.cambridge.org/content/id/urn:cambridge.org:id:article:S0033589418000819/resource/name/S0033589418000819sup008.tif) label Ho across the respective T6–7 and T8–9 breaks, above green Z3 and blue MENo. Supplement 010, S2 rows 65–66, gives modeled medians and 1σ for Ho and Z3 of 18,487 ± 233 and 18,509 ± 261 at Mellizas (L–M), 18,417 ± 183 and 18,432 ± 257 at Unco (N–O). The LLT cells show a dash alongside Ho and an age alongside Z3, despite the explicit LLT Ho in supplement 009 row 22, Figs. 2–3 and the model code in 012. Do not silently move the age, infer an absent bed or use an age-model depth as thickness.

Crossref, OpenAlex and DataCite searches included `PC1106A`, `Lago Unco Lago Mellizas Patagonia`, `Hudson ceniza volcánica tefra tardiglacial Patagonia Coyhaique glacial Aysén 18` and `Lago Castor Ho 18 ka tephra Hudson Aysen`. The named lakes returned previously reviewed surveys. The Colorado dissertation download and Moreno et al. (2025) full text were unavailable. Fresh 2014 Figs. 2–4 matched the [recorded hashes](pollux-provenance.json). The publisher table pages were unavailable. The subsequent [Archimer workbooks](https://archimer.ifremer.fr/doc/00497/60839/) 64304–64314 include two identical copies of Tranquilo S10 at 64312–13. The S5, S6 and S10 chemistry windows cannot independently replace the reported widths at Churrasco, Élida and Tranquilo. Reopen with corrected basal picks or a drive overlap log.

| Additional source | SHA-256 |
|---|---|
| 64310.xlsx | `219793d5c98c4ddefe674f899ed9a151cf17d402c3432a251add499d84aaab5d` |
| 64311.xlsx | `da38fe43de927d2003d548f34ba631f2b90a038dd9ac3c2efe6e1c9719169dfd` |
| S0033589418000819sup005.tif | `5cf727981bbbb6b64484986937d381d457fe233ba486e891d0da1e8c1e36b832` |
| S0033589418000819sup008.tif | `6ecb986fbc8066b9ae2b665e1ebb0f537615ba3070f1597478747517b95b5a24` |
| S0033589418000819sup012.docx | `d62a860f57273151163d1c9e193e6451f78114cec9dc3285f79ae6b5e0c3bcd2` |

### Sensitivity to the Unco alternative

Changing only PC1103E from 60 to 58 cm gives 15.040 km³ in an exploratory SPS refit, compared with 15.085 km³ in the matching 11-site control (385 radii, 1,440 angles). Both anchor at 2.378 cm. This tests the width discrepancy and cannot distinguish the two beds. Keep the drive-specific inventory pending a corrected log.
