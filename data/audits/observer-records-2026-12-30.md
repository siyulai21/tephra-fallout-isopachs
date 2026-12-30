# Historical fallout and buried beds · 30 December 2026 UTC

There are 52 new fitted sections and two revised observer locations and thicknesses. Counts refer to unique section records. [Novarupta](novarupta-1912/NORTH-PACIFIC.md) and [St. Helens](mount-st-helens-1980/COOP.md#beyond-melstone-and-south-of-the-main-axis) have search results only. Water transport precludes using the Rangitawa cave thicknesses in [Suresh et al., Figs. 2–3](https://doi.org/10.1130/G53695.1). The French repository records for Pelée yielded no new log. The thin Lengai crust in Belton (2010) has no secure base for the complete fall.

## Comparison plan fixed before publication

Compare to `7dee9394`. Keep all vents, the current SPS policy, holdout definitions and mapping criteria fixed. Apply the updated four spatial blocks and outer quarter of unique radii to both editions by section ID, moving all readings of a section together. Pair errors only for unchanged observations predicted in both runs. Compare measured absolute log errors separately from one-sided and interval violations. Report lost support, tail extent and volume sensitivity alongside the unpaired published scores. Repeated splits overlap. No tuning to scores or published contours.

Omit new sections together per eruption, retaining the Spurr corrections. Check these alternatives with the same reconstruction, without changing publication choices.

* [Fuji](fuji-1707/village-returns.md#named-villages-without-a-terminal-date) — omit the 14 Kanagawa records, the three southern two-sun entries, the conversion pair, the reports differing by a factor of two or more, and the Fukazawa village estimate separately. All 42 new lower bounds require local accumulation without concentration.
* [Taupō](taupo-232/WAIROA.md) — omit the Wairoa cluster, treat its four buried beds as minima, and omit the Puruki Y5 minimum separately.
* [Spurr](spurr-1992/README.md#cooperative-observers-at-four-stations) — revert both June corrections together and singly. Omit each September addition and test either reading of the overwritten Tahneta fraction.
* [Aniakchak](aniakchak-1931/FIELD.md#two-dated-ashfalls-in-the-weather-bureau-records) — omit each Alaska station separately. Neither observation dates an individual phase.
* [Sunset Crater](sunset-crater-1085/README.md) — weaken the 122 cm Cinderhill minimum to the 10 cm segment within the photographed scale. Exclude the amphitheater from both fits.

## Published results

The [revised inputs](https://github.com/siyulai21/tephra-fallout-isopachs/tree/39830e38/data/inputs) bring the [master survey](../all-observations.csv) from 9,864 to 9,916 rows. All five joint maps retain their supported phases. Bulk volumes below are in km³. Single includes its extrapolated tail. Joint estimates the deposit separately.

| Eruption | Added / revised | Single | Single tail | Joint |
|---|---:|---:|---:|---:|
| [Fuji](../../eruptions/fuji-1707/README.md) | 42 / 0 | 0.508050 → 0.655687 | 0.183055 → 0.248014 | 2.090629 → 2.384600 |
| [Taupō](../../eruptions/taupo-232/README.md) | 5 / 0 | 107.493441 → 93.340888 | 62.742312 → 55.303242 | 87.370958 → 73.670388 |
| [Spurr](../../eruptions/spurr-1992/README.md) | 2 / 2 | 0.966676 → 1.159805 | 0.673204 → 0.823407 | 0.598330 → 0.629359 |
| [Aniakchak](../../eruptions/aniakchak-1931-t1/README.md) | 2 / 0 | 0.331218 → 0.377228 | 0.097296 → 0.122352 | 0.534080 → 0.534080 |
| [Sunset Crater](../../eruptions/sunset-crater-1085/README.md) | 1 / 0 | 0.663719 → 0.661506 | 0.371536 → 0.242598 | 0.494173 → 0.494253 |

### What drives the changes

* **Fuji.** Without the 14 Kanagawa reports Single falls to 0.570 km³. Omitting the southern trio, conversion pair, conflicting ranges or Fukazawa individually gives 0.637, 0.661, 0.659 and 0.655. The 8 cm contour reaches 73 km east but 25 of 42 new minima still exceed the fitted thickness. CD06-113 gives at least 21 cm against 6.60 cm fitted. The last supported Single level falls from 256 to 128 cm. The joint tail alone contributes 1.935 km³. The new village records have no reliable end date or phase split.
* **Taupō.** The four Wairoa beds drive most of the contraction. Their 10.16–20.32 cm thicknesses assume intact local preservation. WT has the weakest identification. Omitting all four for possible redistribution gives Single / Joint 107.44 / 86.87 km³. Treating them as minima to allow for loss gives 109.54 / 95.12. Omitting only Puruki gives 93.16 / 73.48. The eastward reach beyond the new pits remains poorly tested.
* **Spurr.** All 63 numerical whole sections give minima. The 0.5 cm contour reaches north in Single and east in Joint. Removing both September reports gives Single 0.882 km³. Removing Willow West alone gives 0.956 and removing Tahneta Pass gives 1.078. Reading Tahneta as ⅛ or ¼ inch gives 1.160 or 1.270 (Joint 0.612 or 0.636). Keep the September interval. Restoring both old June reports gives Single 1.254, Finger Lake alone 1.140 and Manley Hot Springs alone 1.275. More than 70% of Single comes from its tail.
* **Aniakchak.** Dillingham and Chignik gave at least 0.3175 and 0.635 cm. Single predicts only 0.00737 and 0.07437 cm there. Omitting Dillingham gives 0.381 km³ and omitting Chignik gives 0.383. The stations constrain the total without identifying a phase. Joint stays at 0.534 and T3 lacks a separate map. The longest 4 cm radius points just west of north. The model underestimates fallout on both sides of the vent.
* **Sunset Crater.** Single predicts 360 cm at Cinderhill, compatible with the 122 cm minimum. The small net volume change hides growth in the mapped core from 0.292 to 0.419 km³ offset by a smaller tail. The weaker 10 cm bound gives Single 0.657 and Joint 0.494. Joint extends farther southeast.

### Held-out sections

Cells show paired count and mean absolute natural-log error before → after. A prediction within an interval or on the allowed side of a limit scores zero. Each fold uses the same held-out section IDs in both editions where available, with a 161 × 240 reconstruction grid. The 54 new or revised sections do not enter these pairs. Blocks and outer tests overlap. All eligible whole sections received predictions. Seven Taupō, eight Spurr and one Aniakchak section lack a numerical total constraint.

| Constraint | Single blocks | Single outer | Joint blocks | Joint outer |
|---|---:|---:|---:|---:|
| Measured | 84 · 0.9478 → 1.1703 | 23 · 2.2721 → 2.2609 | 84 · 1.3759 → 0.9358 | 23 · 2.0603 → 2.0783 |
| Minimum | 601 · 0.3029 → 0.2684 | 113 · 0.9056 → 0.8292 | 601 · 0.4456 → 0.4041 | 113 · 0.8990 → 0.8355 |
| Range | 28 · 0.5837 → 0.6749 | 4 · 2.4772 → 2.2822 | 28 · 0.8833 → 0.4049 | 4 · 2.1998 → 2.1187 |
| Upper | 31 · 0.0000 → 0.0000 | 31 · 0.0000 → 0.0000 | 31 · 0.0000 → 0.0000 | 31 · 0.0000 → 0.0000 |

Matched measurements worsen in Single blocks and improve in Joint blocks, largely at Taupō. The outer changes are small. The next table follows measurements at Fuji and Taupō and minima at the other three eruptions.

| Eruption | Single blocks | Single outer | Joint blocks | Joint outer |
|---|---:|---:|---:|---:|
| Fuji | 67 · 0.571 → 0.593 | 8 · 1.181 → 1.139 | 67 · 0.660 → 0.705 | 8 · 0.488 → 0.540 |
| Taupō | 12 · 3.141 → 4.559 | 12 · 3.531 → 3.531 | 12 · 5.671 → 2.336 | 12 · 3.465 → 3.465 |
| Spurr | 59 · 0.672 → 0.580 | 13 · 2.244 → 2.331 | 59 · 0.756 → 0.730 | 13 · 1.946 → 1.570 |
| Aniakchak | 58 · 0.542 → 0.530 | 13 · 1.133 → 1.133 | 58 · 0.317 → 0.316 | 13 · 1.074 → 1.074 |
| Sunset Crater | 104 · 0.143 → 0.135 | 25 · 0.116 → 0.094 | 104 · 1.568 → 1.568 | 25 · 1.873 → 1.872 |

The matched minima understate the challenge in Alaska. For the **new** Dillingham and Chignik minima, Single falls short by 4.33 and 9.08 log units in blocks and 3.41 and 5.80 in the outer test. The following [Single](../../comparisons/principal-volumes.csv) and [Joint](../../comparisons/joint-scores.csv) scores use each edition's own splits and measured sections, so differences also reflect changes in the test set. Spurr has no measured total.

| Eruption | Single blocks | Single outer | Joint blocks | Joint outer |
|---|---:|---:|---:|---:|
| Fuji | 0.592 → 0.593 | 0.998 → 1.139 | 0.667 → 0.705 | 0.641 → 0.540 |
| Taupō | 3.705 → 3.776 | 3.782 → 2.886 | 3.020 → 1.959 | 3.529 → 2.933 |
| Spurr | – | – | – | – |
| Aniakchak | 0.330 → 0.884 | 0.652 → 0.167 | 0.380 → 0.852 | 0.061 → 0.305 |
| Sunset Crater | 0.689 → 0.710 | 0.136 → 0.175 | 0.550 → 0.550 | 0.798 → 0.798 |

Some individual packages lack Joint predictions. In blocks the available counts are Fuji 325/386 measured, Spurr 33/39 measured and 21/23 ranges, Aniakchak 48/50 minima and Sunset Crater 173/183 measured (outer 38/42). Taupō has 1,028/1,061 measurements, 127/138 minima, 86/87 ranges and 12/45 ceilings in blocks. Outer counts in that order are 119/125, 2/4, 3/4 and 4/5.

### Atlas review

Checked the full, regional and near-vent views with and without points. All 66 levels enclose the vent in a single path. Each list follows the levels from thin to thick. Reach gives the farthest WGS84 vertex in km and bearing clockwise from north. Counts give thick readings or minima outside / thinner measurements inside / incompatible intervals or ceilings on either side. These diagnostics use the fitted observations.

| Field | Levels (cm) | Reach / bearing | Conflicts by level |
|---|---|---|---|
| Fuji Single | 8, 16, 32, 64, 128 | 73.1/89°, 59.4/89°, 42.6/89°, 28.9/89°, 16.6/87° | 4/0/0, 6/4/1, 11/6/0, 15/7/1, 16/4/6 |
| Fuji Joint | 32, 64, 128, 256 | 47.7/86°, 32.7/86°, 19.9/86°, 9.1/86° | 2/11/2, 2/19/3, 4/17/2, 4/0/0 |
| Taupō Single | 8, 16, 32, 64, 128 | 340.6/74°, 146.1/76°, 70.4/115°, 44.5/126°, 12.1/142° | 3/1/0, 9/2/0, 11/0/0, 38/0/0, 34/0/0 |
| Taupō Joint | 16, 32, 64, 128, 256, 512, 1024 | 154.8/73°, 78.7/93°, 53.4/115°, 36.7/116°, 23.3/117°, 13.0/116°, 5.8/132° | 1/3/0, 2/0/0, 1/0/0, 0/0/0, 1/0/0, 0/0/0, 0/0/0 |
| Spurr Single | 0.5, 1, 2, 4, 8, 16, 32, 64 | 103.7/9°, 54.0/357°, 33.4/350°, 21.3/345°, 13.4/339°, 7.8/332°, 3.3/322°, 1.1/308° | 2/0/0, 1/0/0, 1/0/0, 3/0/0, 1/0/0, 0/0/0, 0/0/0, 0/0/0 |
| Spurr Joint | 0.5, 1, 2, 4, 8, 16, 32, 64 | 140.8/83°, 84.2/82°, 49.3/82°, 30.4/83°, 18.5/84°, 10.9/83°, 5.6/82°, 1.7/80° | 2/0/0, 0/0/0, 0/0/0, 1/0/0, 0/0/0, 0/0/0, 0/0/0, 0/0/0 |
| Aniakchak Single | 4, 8, 16, 32, 64, 128 | 29.8/349°, 21.6/349°, 16.5/348°, 12.5/347°, 8.6/346°, 4.4/348° | 0/0/0, 0/0/0, 1/0/0, 0/0/0, 1/0/0, 3/0/0 |
| Aniakchak Joint | 8, 16, 32, 64, 128, 256, 512 | 22.1/98°, 16.8/355°, 13.3/352°, 10.1/345°, 7.6/337°, 5.1/331°, 2.2/325° | 0/0/0, 0/0/0, 0/0/0, 0/0/0, 0/0/0, 0/1/0, 0/0/0 |
| Sunset Crater Single | 8, 16, 32, 64, 128, 256 | 26.5/68°, 21.5/75°, 16.8/84°, 12.1/100°, 8.0/110°, 4.3/114° | 0/0/0, 0/0/0, 0/1/0, 2/0/0, 1/0/0, 2/0/0 |
| Sunset Crater Joint | 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256 | 65.5/111°, 53.2/112°, 43.2/112°, 34.6/111°, 27.8/111°, 22.3/112°, 17.1/112°, 12.3/113°, 7.8/113°, 3.8/112° | 12/0/0, 18/0/0, 23/0/0, 24/0/0, 25/0/0, 12/0/0, 5/1/0, 7/0/0, 4/0/0, 2/0/0 |
