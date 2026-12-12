# Mocho-Choshuenco field records

[Neltume](../../audits/mocho-neltume/) · [Pirehueico](../../audits/mocho-pirehueico/) · [Huilo](../../audits/mocho-huilo/) · [Enco](../../audits/mocho-enco/)

## Which events qualify

[Rawson et al. (2015)](https://doi.org/10.1016/j.jvolgeores.2015.04.003) distinguish four large explosive sequences. Their Table 6 gives the age ranges and reconstructed component volumes. [Thornhill (2026), chapter 1](https://etheses.whiterose.ac.uk/id/eprint/39727/) explicitly assigns VEI ≥5 to Neltume, Pirehueico and Huilo. [Cottet (2020), pp. 210–211](https://doi.org/10.35537/10915/100076) assigns VEI 5 to Enco. Enco includes a substantial pyroclastic density current. Only its scoria fall enters this survey. We apply the threshold to eruptions and treat the volume of each mapped component as a separate question. We do not translate magnitude or the model output into VEI.

All four fits use the [Smithsonian complex reference point](https://volcano.si.edu/volcano.cfm?vn=357130) at 39.927° S, 72.027° W. Individual source locations within the complex are uncertain. This shared origin affects distances and azimuths most strongly at nearby outcrops. The reconstructed contours in Figure 7 provide no new sites.

## Matching the two primary registers

On 12 December 2026 we checked the journal article, the authors' supplementary archive, the Oxford thesis and subsequent Chilean and Argentine studies by unit, deposit name and locality identifier. The [original workbook](Supplementary_material_Rawson.xlsx) is the [Figshare v1 deposit](https://doi.org/10.6084/m9.figshare.1360020.v1), [file 1993966](https://ndownloader.figshare.com/files/1993966). Its checksum is in each provenance file. SD1 identifies photographed columns. The analytical sheets and radiocarbon archive constrain identification and age. Spot analyses, standards, clast dimensions and dated samples add no independent bed thicknesses.

Use SD6 column A for site, B/C for latitude/longitude and **F for thickness in cm**. Columns D/E describe maximum pumice and lithic size. Column G flags chemistry. The remaining clast axes use mm. A blank F supplies no numerical inequality, even for a large individual clast. The site keys use one-based worksheet row numbers.

| SD6 block | Records | [Table A.6](table-a6.csv) | SD6 rows without an appendix counterpart |
|---|---:|---:|---|
| MC4 | 87 | 85 | 81, 82 |
| MC5 | 31 | 29 | 115, 129 |
| MC9 | 43 | 40 | 147, 164, 167 |
| MC15C | 53 | 50 | 185, 220, 221 |

The [Oxford thesis](https://doi.org/10.5287/ora-demp9voxd), pp. 149–153, supplies an independent check on transcription of the same field campaign. Its printed coordinates have two decimal places. All 204 matched thickness tokens agree, including blanks, ranges and inequalities. The crosswalk preserves punctuation, zero padding and both names. Row 24 is a composite column. Row 28 is CLD160 in SD6 and the later field catalogue, printed CLD060 in A.6. Row 47 is the second printed 130121-07, identified as 130121-05 by its position in SD6. Row 67 has a P suffix. A.6 drops a separator at row 128. Repeated locations 26, 27, 58, 221 and 225 remain in their ledgers with the companion decisions.

At rows 29, 37, 44, 57 and 101 the coordinate differences exceed ordinary rounding. Retain SD6 after checking the traverses, repeated sections and [regional crosswalk](fontijn/). Rows 107, 110 and 121 repeat latitude in the longitude cell. Only 110 and 121 can be repaired by matching the same outcrop across units. The appendix location at 107 remains a sensitivity test. Row 147 also has a matching position in row 127 and no thickness. SD6 places type column E almost on top of C. At rows 109 and 138 use the minute position of E in the section register. Each audit preserves original and interpreted positions separately. The extra precision in converted decimal coordinates is arithmetic.

## Evidence beyond SD6

The [additional sections](sections.csv) retain the printed coordinates or a documented registration, contact description, reference and decision. Decimal minutes and seconds are converted before taking south and west as negative. Cross-check the [Fontijn compilation](fontijn/), [Palguín profiles](fontijn/sections.md) and [Liquiñe terrace](liquine/) for the field registers, original images and readings used here. The latter two use figures only for the missing field. Thornhill's sample list (Table 2.1 and §§2.3.3–5) adds sampling localities. A chemical match alone cannot delimit primary contacts. Several samples revisit Rawson sections.

Cottet §§3.3–3.4, Table 4 and pp. 196, 210–211 supply Argentine lake and outcrop observations. Figure 133 helps match horizons. We take numerics from the logs and text. At Carirriñe the nine overlapping Livingstone sections form **one 686.2 cm composite** from Ca3a-180418 and Ca3b-180418. Page 88 gives 39°47′21.56″ S, 71°40′45.14″ W and 39°47′21.84″ S, 71°40′45.20″ W respectively. Use Ca3a as the reference for this composite. Ca1 and Ca2 from 2017 are short surface records (53 and 50 cm). They provide no separate deep observations. The much shorter Huaca Mamuil and Huechulafquen chronologies do not test the four horizons. Field sections and cores can preserve different amounts because of erosion, compaction, catchment input or focusing. No generic correction is applied.

## File identification and replay

| Record consulted | SHA-256 of PDF |
|---|---|
| [Rawson et al., journal copy](https://biblio.ugent.be/publication/6715824/file/6715832.pdf) | `374aba5152e2cd4d4c65f04b0750ff0d174dc19d5560f24e6bb36a3743b84c0d` |
| [Rawson, Oxford thesis](https://doi.org/10.5287/ora-demp9voxd) | `70a015bfca6fb3e7b1fb10affe29f672453255f888716029a6716c1f4c47287e` |
| [Cottet, La Plata thesis](https://doi.org/10.35537/10915/100076) | `3f68452e1b176855f5486954439ad1c3fcb3f8f4f80a0b505bc6ae7ef011dd81` |
| [Thornhill, Leeds thesis](https://etheses.whiterose.ac.uk/id/eprint/39727/) | `15ff8063d036a04aa1d57ba294c7e0d5bc2b88ae388df04c330e5f902d2043e9` |
| [Feignon et al. (2022)](https://doi.org/10.1007/s00445-022-01550-y) | `5c6bc7e3fb950dcade7ef5021636c4d07bd72a297a3272afcffe7a6feeef209f` |

The two CSVs are hand transcriptions. The following commands replay local source sheets, registration receipts, decisions and released inputs without a network connection.

```sh
python -m benchmarks.fontijn_airfall --verify
python -m benchmarks.liquine_registration --verify
python -m benchmarks.mocho_airfall --verify
```
