# Pacific Rim core and outcrop checks · 31 December 2026

[Previous edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/0a5f2b64796418e24049d911125cc893a81a5e09) · [Revised inputs](https://github.com/siyulai21/tephra-fallout-isopachs/tree/1f3469de968c7978a230ae9a9f4985b58477ee0f/data/inputs)

The phase registers gain **18 sections** with eight measured beds, eight intervals and two conditional ceilings. Seventeen sections appear complete. At Tawaramoto only the basal bed qualifies, so 4 cm sets a section minimum. The [master survey](../all-observations.csv) gains **13** rows, reaching 10,658. The five Kikai markers enter the section fits and phase download only. The original Kikai survey targets Unit A.

## Evidence and exceptions

* [Los Chocoyos](los-chocoyos/README.md#where-the-cores-were-taken) · **24** station coordinates restored from 25 Lamont split logs. The 37–1,554 m differences concern rounding, with no evidence for a change of bed identity.
* [Glacier Peak G](glacier-peak-g/README.md#otokomi-lake-and-upper-smith-draw) · Otokomi C1 has 1 cm above 4 mm of St Helens Jy. The deeper Smith Draw G layer gives ≤10 cm if retained. A possible recurrence is excluded. [Glacier Peak B](glacier-peak-b/README.md) gains neither bed.
* [Mazama](Mazama/README.md#smith-draw-and-saltese-flats) · A different wall at Smith Draw records 25 cm of layer O. Saltese Flats supplies a conditional ≤71 cm. The host may also contain concentrated or redistributed ash.
* [Aira](aira-osumi/hikami.md) · Hikami and NEXCO20 give 20 and approximately 30 cm. [Kikai](kikai-akahoya/kinki.md) · Lake Biwa, Yokoōji, two Midorogaike reports at a shared pond proxy and Tawaramoto add undivided ash. The grouped Midorogaike value enters once.
* [Tōya](toya/tokachi-loam.md) · Five lower vitric bands in Tokachi. The higher HP-I lenses and the possible repeat of the 10 cm Biraotori bed at Rakko (12 cm) remain [Aso-4 occurrences](Aso-4/occurrence-review/tokachi.md#rakko-and-the-tokachi-loam).
* [Shikotsu](shikotsu-1/tokachi-loam.md) · Two new Spfa1 ranges at Kami-Bisei and Nakanokawa. At Kuriyama S076 the original location and section resolve **one unknown attribution** to Spfa1. Its thickness stays 60 cm. Count each revised observation once, for **43** changes in total.

## Published fits

Volumes are bulk km³. Tail gives the current Single share beyond the join. The last four columns compare mean absolute natural-log errors on withheld measured sections, lower being better. The fitted stations and folds can change between editions. See [Single volumes](../../comparisons/principal-volumes.csv), [Joint volumes](../../comparisons/joint-volumes.csv) and [Joint scores](../../comparisons/joint-scores.csv).

| Eruption | Single | Joint | Tail | Single blocks | Single distal | Joint blocks | Joint distal |
|---|---:|---:|---:|---:|---:|---:|---:|
| Los Chocoyos | 686.272 → 686.471 | 780.560 → 780.782 | 53.4% | 1.1200 → 1.1198 | 0.7992 → 0.7994 | 1.1226 → 1.1224 | 0.6839 → 0.6840 |
| Glacier Peak G | 31.682 → 31.316 | — | 71.8% | 0.9883 → 1.0633 | 0.9267 → 0.9824 | — | — |
| Mazama | 142.324 → 141.787 | 140.999 → 140.381 | 24.1% | 0.8570 → 0.8410 | 0.7924 → 0.7733 | 1.1054 → 1.0921 | 0.7737 → 0.7458 |
| Aira | 290.775 → 290.511 | 267.822 → 269.045 | 31.6% | 0.8063 → 0.7990 | 0.5402 → 0.5466 | 0.7144 → 0.7073 | 0.5626 → 0.5677 |
| Kikai-Akahoya | 112.338 → 111.232 | 174.353 → 170.893 | 24.0% | 1.3334 → 1.4101 | 1.5673 → 1.2832 | 1.0220 → 1.1693 | 1.0108 → 0.9698 |
| Tōya | 32.612 → 36.226 | — | 22.6% | 1.0157 → 0.9467 | 0.4265 → 0.4287 | — | — |
| Shikotsu | 358.813 → 358.796 | 198.739 → 178.986 | 12.4% | 0.6272 → 0.6280 | 1.2342 → 1.4277 | 0.6696 → 0.6721 | 1.8615 → 1.8203 |

## Local comparisons

Use the [publisher's](../../scripts/publish_phases.py) current block and distance folds. Transfer held-out IDs to the previous edition, refit each training set at 161 × 240 and compare only identical held-out readings, ignoring citation and site text. Review volume shifts above 10% and increases above 0.02 in mean error per observation type. Alternatives below use the same primary section settings. No controls were tuned.

* **Tōya** rose 11.1%. Keeping only S and M from the five new profiles gives 33.86 km³. Moving Nakanokawa to the inset estimate gives 36.13. Exploratory single-site omissions give 35.14–36.03. Single predicts 9.57 cm at K and 9.03 at NR, below 15 and 14 cm minima of the graphical ranges. Across 76 matched block measurements error improves 1.033 → 0.947 but 15 distal ranges worsen 0.250 → 0.275.
* **Shikotsu** loses 19.65 km³ in unassigned Joint fallout and 0.10 in Spfa1. Reverting S076 alone gives 195.05 km³. Omitting only the two new sections gives 179.03. Omitting S076 and Nakanokawa together gives 193.89. Moving Nakanokawa to the inset gives 178.48. Single predictions of 36.5 and 38.2 cm fall short of both new ranges. Distal Single error rises for the same 62 measurements, six minima (1.559 → 1.930) and 47 ranges (0.435 → 0.476). S197, S191 and I00-J5 show the largest respective changes. Distal Joint error improves for the same measurements.
* **Glacier Peak G** remains dominated by extrapolation. Omitting Otokomi gives 32.28 km³, omitting Smith Draw gives 30.82, treating Otokomi as a ceiling gives 31.42 and relaxing the Smith Draw ceiling to 20 cm gives 30.91. Matched block error worsens for 31 measurements (0.989 → 1.084) and nine ranges (0.722 → 0.781). G09-136 and G09-031 change most. The same seven distal measurements also worsen.
* **Kikai** has little paired change despite the shift in published scores. Block error rises by 0.003 or less on 122 matched measurements. On 76 matched distal measurements it is unchanged to four decimals for both maps. Omitting Tawaramoto and K2c–e gives 111.42 / 171.68 km³. Also treating the other three as ceilings gives **143.16 / 168.80**. Exploratory tests changing one complete marker at a time to a ceiling with all sections retained give 111.58–112.25 Single, far smaller changes. The sensitivity depends on the combined loss of measured thicknesses.
* **Mazama** predicts 7.15 cm at the 25 cm Smith Draw bed. Possible focusing deserves follow-up. A ceiling gives 142.36 / 141.04 km³. Omitting Saltese alone gives 141.78 / 140.38. **Aira** with both boreholes as ceilings gives 291.15 / 267.16. **Los Chocoyos** with the nine shifts over 500 m reversed gives 686.11 / 780.43. Omitting disturbed P15 and P18 gives 683.92 / 777.78.

## Map and export checks

All five joint maps keep their component sets. The outermost contour encloses 102/102 Single stations at Los Chocoyos, 58/62 at Glacier Peak G, 463/477 at Mazama, 333/348 at Aira, 461/470 at Kikai, 157/161 at Tōya and 459/473 at Shikotsu. Joint counts in table order are 102/102, 474/477, 339/348, 447/470 and 462/473. All displayed levels resolve as single loops. Inspecting all three scales with and without stations shows broad extrapolation east of Glacier Peak and southeast of Shikotsu. Tōya has only three levels (4–16 cm), with no new proximal control.

The browser check matched all 43 revised popups to their section constraints, all 2,617 phase readings to their source tables and the full master download to the survey. The Atlas index gives all seven edits the input commit time. The six previous surveys pick up their publication merge time on the first-parent history.
