# Field and core checks · 1 January 2027 UTC

## Comparison design

Compare the registered Steered Phase Shapes fields with the [previous catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/tree/9d0edae89). Use the existing four spatial blocks and outer quarter. Score absolute log distances separately for measurements and each kind of bound. Pair unchanged sections under the revised splits to distinguish changes in the test sample from changes in prediction. Report adverse results. Do not select observations by their effect on the fit.

These checks test the interpretations adopted from the logs. Compare bulk volumes in km³, phase support and the reach of the extrapolated tail. The working positions for the villages, river exposure and Japanese districts are approximate. No vent moved.

* [Bishop](bishop-tuff/field.md) already has omission, position, ceiling and clustered-hole comparisons. Check the same registered inputs after adding the Tecopa reports to the archive.
* [Aniakchak](aniakchak-1931/FIELD.md) — omit both village proxies, substitute parent totals at 16, 44 and 60, or restore the four earlier ambiguous T2 assignments.
* [Novarupta](novarupta-1912/NORTH-PACIFIC.md) — drop the PP24 remainder and PP117 separately and together. Replace the Lethe thickness with the alternative 300 cm at the same nominal location.
* [Shikotsu](shikotsu-1/kasugai.md) — omit the four new sections, treat both closed ranges as minima, or restore the earlier S046 and S091 rows.
* [Tōya](toya/README.md#discontinuous-beds-at-kurikoma-and-takushin) — restore the continuous-bed interpretation at both sites or omit T034.
* [Taupō](taupo-232/BARKER.md#matching-the-split-cores) — omit TAN0810-11 and -12 together, omit the conditional ceiling alone or reduce the 3 cm reading to a minimum.
* [Ōruanui](taupo-oruanui/PACIFIC.md#rock-garden) — omit GeoB20824-4 or use a 2 cm minimum. The exploratory Rock Garden test and earlier Bishop comparisons were known before this batch.

## Results

The rolling batch adds 19 phase readings and revises 12. Of the 19 additions, 17 also enter the survey. Novarupta adds a remainder at an existing section and a surviving partial package at PP117. The Bishop archive gains 52 reports and transfers two earlier reports to the measured or bounded set. Eleven new Tecopa records remain outside the fit. The [master table](../all-observations.csv) now has 10,793 rows.

Volumes in km³ compare the previous edition with the revised inputs. Single fits whole sections. Tail is the part of Single beyond the mapped core. Joint includes any supported unassigned component. The last two columns give mean absolute log error for held-out whole-section measurements in Single. Smaller errors indicate closer predictions.

| Eruption | Single | Tail | Joint | Spatial blocks | Outer quarter |
|---|---:|---:|---:|---:|---:|
| Bishop | 278.312 → 290.366 | 102.279 → 111.100 | 146.708 → 530.514 | 3.160 → 2.638 | 2.715 → 2.390 |
| Aniakchak | 0.377 → 0.378 | 0.122 → 0.124 | 0.534 → 0.529 | 0.884 → 0.854 | 0.167 → 0.380 |
| Novarupta | 32.904 → 32.187 | 13.384 → 13.127 | 33.266 → 31.475 | 1.000 → 0.947 | 0.727 → 0.776 |
| Shikotsu | 358.834 → 359.066 | 44.645 → 44.683 | 196.623 → 195.308 | 0.630 → 0.632 | 1.237 → 1.182 |
| Taupō | 27.471 → 28.799 | 15.877 → 16.785 | 23.199 → 26.165 | 1.562 → 1.532 | 2.965 → 3.032 |
| Ōruanui | 287.413 → 260.252 | 156.380 → 139.642 | 198.144 → 200.058 | 1.666 → 1.844 | 4.009 → 4.269 |
| Tōya | 36.226 → 38.426 | 8.176 → 8.886 | — | 0.947 → 0.965 | 0.429 → 0.415 |

### Fixed test sections

Apply the revised masks by SectionID to each edition, train on the respective complements and pair only unchanged held-out sections. These checks isolate changes in predictions at common sites. Nearby holes can share a depositional environment. Rows give counts and mean absolute log errors for Single. The [catalogue scores](../../comparisons/joint-scores.csv) also separate Joint results by evidence type.

| Eruption | Block measurements | Outer measurements | Block minima | Block ranges | Block ceilings |
|---|---:|---:|---:|---:|---:|
| Bishop | 5 · 3.127 → 2.954 | 5 · 3.445 → 2.429 | 30 · .285 → .200 | 1 · 1.316 → 1.734 | 5 · .000 → .130 |
| Aniakchak | 2 · .884 → .854 | 1 · .382 → .380 | 54 · .792 → .808 | — | — |
| Novarupta | 75 · 1.000 → .947 | 25 · .727 → .776 | 58 · .546 → .436 | 9 · 1.237 → .946 | 2 · .073 → .032 |
| Shikotsu | 246 · .631 → .632 | 63 · 1.188 → 1.182 | 77 · .129 → .129 | 145 · .381 → .381 | 4 · .299 → .299 |
| Taupō | 20 · 1.562 → 1.546 | 20 · 2.965 → 2.965 | 271 · .290 → .290 | 6 · 1.206 → 1.193 | 33 · .000 → .000 |
| Ōruanui | 45 · 1.825 → 1.846 | 18 · 4.009 → 4.269 | 27 · .515 → .577 | 4 · 1.018 → .928 | 8 · .675 → .619 |
| Tōya | 75 · .950 → .965 | 20 · .410 → .415 | 11 · .421 → .424 | 57 · .273 → .273 | 16 · .023 → .021 |

The outer sample matters. Aniakchak has just one common outer measurement. Taupō's 20 common measurements give the same outer score. At Tōya the common outer sites worsen slightly even though the published score improves.

### Field interpretations and sensitivity

The pairs below give Single / Joint volumes in km³. These are local perturbations of the registered inputs. All six existing Joint reconstructions retain their named layers.

* **Bishop.** Five of eight positive residuals come from holes in two basins. Retaining one hole per basin gives 287.2 / 156.9. The current Joint tail alone accounts for 359.7 km³. Independent southern sites matter more for interpreting that change than another hole in the same basin. The Tecopa archive adds no constraint to the 51 sections. See the [field comparisons](bishop-tuff/field.md) for individual ceilings and position tests.
* **Aniakchak.** Omitting both 5 mm remnants gives .377 / .529. Substituting parent totals gives .378 / .529 and restoring four ambiguous assignments gives .378 / .534. The village positions remain approximate. Single predicts .21 cm near Ugashik against a .5 cm minimum.
* **Novarupta.** Omitting the Mageik remainder gives 32.58 / 31.44, omitting Lethe 32.50 / 32.28 and omitting both 32.90 / 33.27. Substituting 300 cm at Lethe gives 32.12 / 31.25. Single predicts 77 cm there against at least 200 cm. The 26 cm pooled minimum at Mageik depends on the approximate total and the largest plausible E thickness.
* **Shikotsu.** Omitting all four logs gives 358.84 / 196.62. Using minima for both ranges gives 358.60 / 196.74 and restoring the two earlier ties gives 359.07 / 195.31. Both fields exceed Ninomiya's 183–203 cm interval. The locality proxy and bed correlation warrant separate checks.
* **Taupō.** Omitting both cores gives 30.27 / 28.00. Omitting only the host ceiling gives 30.23 / 26.66. Weakening the 3 cm bed to a minimum gives 30.12 / 27.90. Single predicts 3.04 and 3.03 cm at TAN0810-11 and -12. The first core's host interval can include sediment.
* **Ōruanui.** Omitting Rock Garden restores 287.41 / 198.14. Treating 2 cm as a minimum gives 284.92 / 198.21. Both contacts support the measurement. Even after refitting, Single predicts 14.68 cm and Joint 26.21 cm there. This mismatch and the worse outer score argue for independent slope cores before interpreting the smaller Single volume as better constrained.
* **Tōya.** Reinstating both continuous beds gives 36.23. Omitting T034 gives 39.58. The patchy 3 cm reading still supplies a lower limit on the whole. T017's 10 cm ceiling applies to the surviving patch alone.

### Map review

Compared 62 fields with the preceding edition and inspected the Atlas at three scales. Peaks stay at the vents. Ten flagged levels required closer inspection. Rechecked the three affected eruptions on a 433 × 720 mesh, sweeping nearby thicknesses at 1/12 octave and refining around local maxima at 1/60 octave. The turns persist without detached loops. Keep the following limits on interpretation.

* At Novarupta the 32 cm southeast shoulder turns outward by 95° in Single and 91° in Unassigned at the 5% scale. S9 and 651K1 record 24 and 26 cm. Single predicts 30 cm at Narrow Cape against 9 cm. The tip is poorly constrained. The 0.1–4 cm named subtotal turns inward northeast of the vent between northwest E and southeast A. The fine mesh gives 26–33° at 5%, with a short-scale signal at .25 and .5 cm. This waist reflects the sum of overlapping fans.
* At Taupō the 64 cm shoulder turns inward by 22° about 12.5 km east of the vent, much as before. RNC-059 and RNC-168 preserve minima of 70.8 and 239.7 cm. The exact bend between those sites is uncertain.
* At Ōruanui the 4 cm southern indentation shifts from roughly 146 km east and 520 km south to 170 km east and 502 km south. The 5% turn increases from 33° to 35°. U950 and U951 preserve 6 and 2 cm, with 7 cm farther southeast at U939. The nearest control is 122 km from the bend. Treat its position as interpolation.
