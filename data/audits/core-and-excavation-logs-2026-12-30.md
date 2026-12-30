# Lake cores, pastures and archaeological logs · 30 December 2026 UTC

The batch adds 29 readings in 22 separate sections. It corrects two Satsuma qualifiers and narrows 20 Hudson attributions. Counts exclude derivative tables and repeated attributes. The search covered nine eruptions. No additional secure thickness emerged in the Aira, Aso-4, Calbuco, Reventador or Glacier Peak B searches. The [Mazama exclusions](Mazama/README.md#other-markers-checked-on-30-december-2026-utc) include the shared lake records. At Calbuco the station matches were uncertain and the Reventador glacier report was inaccessible.

## Comparison plan fixed before publication

Compare with `7e7b9842`. Keep the same vents, Steered Phase Shapes policy and display criteria. Pair the four geographic blocks and outer quarter of unique radii from updated section positions, removing all readings of each held section in both editions. Compare absolute log errors on unchanged common predictions, separately for measurements and violations of limits and ranges. Report unsupported cases, tail extent and unpaired published scores. Overlapping splits do not give independent replications. Inspect all three map scales. Do not tune evidence to prediction or volume.

* [Hudson](hudson-1991/PHASES.md#matching-one-ash-bed-across-southern-cores-and-pastures) — restore unknown affiliation for all 20 correlations, then for lake and pasture records separately. Direct samples keep their original attribution.
* [Satsuma](sakurajima-satsuma/osumi.md) — omit the new profiles, test both earlier GSJ point treatments and omit both ceilings. Test each of the two nearby Mikaeri profiles alone. Weaken the six inferred complete additions to minima and check the full pre-batch register.
* [Kikai](kikai-akahoya/futagozuka.md) — omit all additions, omit Mikaeri, omit the eight partial columns together, or make the three apparently complete stacks partial. Keep the opening survey fixed.
* [Mazama](Mazama/README.md#burnt-knob-and-beauty-lake-cores) — omit both additions, then each alone. Test 47 cm at Burnt Knob and 4.5 cm at Beauty separately. These alternative ceilings test sensitivity to the sampling windows.

## What changed

The links below lead to the current case pages. Volumes are bulk km³. The Single tail is part of the whole field. Joint sums mapped units and unassigned material. A new reading enters the phase download even when it cannot bound the full column. The [survey](../all-observations.csv) gains nine Satsuma and two Mazama rows, from 9,916 to 9,927. Kikai's 189-row opening survey and Hudson's field totals are unchanged.

| Eruption | Added / revised sections | Single | Single tail | Joint |
|---|---:|---:|---:|---:|
| [Hudson](../../eruptions/hudson-1991/README.md) | 0 / 20 | 5.451508 → 5.451508 | 2.353883 → 2.353883 | 5.524608 → 5.435554 |
| [Satsuma](../../eruptions/sakurajima-satsuma/README.md) | 9 / 2 | 8.150428 → 8.336322 | 3.994746 → 4.034803 | 7.020950 → 7.926600 |
| [Kikai](../../eruptions/kikai-akahoya/README.md) | 11 / 0 | 132.329106 → 134.057041 | 34.248644 → 34.608129 | 166.952845 → 163.894400 |
| [Mazama](../../eruptions/mazama/README.md) | 2 / 0 | 148.579062 → 148.431129 | 34.552519 → 34.467679 | 143.582625 → 143.549168 |

### Holdout tests

Published mean absolute log error on measured sections. Each edition uses its own eligible sites and folds. Lower scores indicate smaller errors. See [Single](../../comparisons/principal-volumes.csv) and [Joint](../../comparisons/joint-scores.csv) for the denominators and other qualifiers.

| Eruption | Single blocks | Single outer | Joint blocks | Joint outer |
|---|---:|---:|---:|---:|
| Hudson | 0.379 → 0.379 | 0.573 → 0.573 | 0.431 → 0.439 | 0.475 → 0.491 |
| Satsuma | 0.875 → 0.849 | 1.083 → 1.125 | 0.580 → 0.679 | 0.964 → 0.945 |
| Kikai | 1.444 → 1.497 | 1.843 → 1.680 | 1.104 → 1.120 | 0.948 → 1.117 |
| Mazama | 0.882 → 0.882 | 0.754 → 0.754 | 1.095 → 1.095 | 0.732 → 0.732 |

Matched section counts and mean errors on the same folds. Restrict each comparison to unchanged evidence and predictions available in both fits. This excludes Hudson's 20 revised attributions even though the measured widths are unchanged.

| Measured | Single blocks | Single outer | Joint blocks | Joint outer |
|---|---:|---:|---:|---:|
| Hudson | 77 · 0.420 → 0.420 | 19 · 0.616 → 0.616 | 77 · 0.454 → 0.463 | 19 · 0.514 → 0.534 |
| Satsuma | 62 · 0.905 → 0.861 | 16 · 1.209 → 1.149 | 30 · 0.647 → 0.639 | 16 · 1.012 → 0.912 |
| Kikai | 118 · 1.493 → 1.505 | 67 · 1.924 → 1.680 | 118 · 1.119 → 1.136 | 67 · 1.036 → 1.117 |
| Mazama | 93 · 0.882 → 0.882 | 39 · 0.754 → 0.754 | 93 · 1.096 → 1.095 | 39 · 0.732 → 0.732 |

Pooled by reading across these cases. A bound scores zero on its permitted side and absolute log distance to the nearest endpoint outside it.

| Kind | Single blocks | Single outer | Joint blocks | Joint outer |
|---|---:|---:|---:|---:|
| Measured | 350 · 0.9904 → 0.9867 | 141 · 1.3431 → 1.2203 | 318 · 0.9065 → 0.9141 | 141 · 0.8786 → 0.9084 |
| Minimum | 405 · 0.2705 → 0.2708 | 17 · 1.3309 → 1.2969 | 399 · 0.1245 → 0.1322 | 17 · 0.8461 → 0.8956 |
| Range | 70 · 0.9963 → 0.9936 | 23 · 1.0301 → 1.0583 | 66 · 1.0515 → 1.0523 | 23 · 0.8885 → 0.8561 |
| Upper | 194 · 0.1114 → 0.1121 | 70 · 0.1710 → 0.1702 | 192 · 0.0993 → 0.0994 | 70 · 0.1718 → 0.1631 |

All eligible measured sections have Single predictions. Satsuma Joint scores only 34 of 66 blocked measurements, 3 of 10 minima, 9 of 13 ranges and 2 of 5 upper limits. Only 4 of 79 measured packages have blocked predictions there. Kikai Joint has 277 of 330 blocked package measurements and no prediction for the nine package ranges. Support changes with training data. A pooled change is descriptive and can conceal losses within a case.

## Geological checks and sensitivity

These comparisons use the committed input decisions in `eab81cfe`. Reconstructing on temporary registers keeps the same SPS settings. All published joint layers remain available. Checked each of 62 whole and joint contour levels for a single ring around the vent and inspected the full, regional and near-vent maps with and without sites. Line positions are predictions, including beyond the sampled sectors.

* **Hudson.** The SE 2 cm Single contour reaches about 460 km. At 8 cm the Joint contour misses 27 sites measuring at least that much or supplying that minimum, while enclosing 30 thinner measurements. Local preservation and pooling remain important. Restoring unknown affiliations leaves Single fixed. Joint is 5.525 with all 20 restored, 5.443 with just the cores restored and 5.560 with just the pastures restored. The new links give four correlated groups, with no independent station-level chemistry at the 20 sites.
* **Satsuma.** The 8 cm contour extends about 140 km SSE in Single and 112 km in Joint. Both extend offshore beyond the excavation coverage. The Joint increase mostly enters the unassigned volume (5.344 → 6.224). The 40 at eastern Mikaeri compares with a Single prediction of 17 cm. Omitting that profile gives 8.123 / 7.523 (Single / Joint), omitting the western ceiling gives 8.409 / 7.970. Without either GSJ ceiling the estimates are 8.343 / 7.894. Reinstating both old points gives 8.458 / 8.032. Keeping only the corrections gives 7.757 / 6.764. Weakening the six complete additions gives 8.234 / 7.736.
* **Kikai.** The 2 cm contours extend about 922 / 1,033 km east over sparse marine control. D alone places 19.01 of its 21.01 beyond its join. Removing the eight partial additions gives 133.062 / 187.680. Weakening the three complete columns gives 134.610 / 162.484. Removing Mikaeri alone gives 133.821 / 187.739. Kisakibaru's component ceiling supplies no whole-deposit constraint.
* **Exploratory Mikaeri check.** Keeping the same 25 cm minimum as one undivided bed gives 134.057 / 187.805. D then lacks a standalone map and unassigned material rises from 136.57 to 181.59. Testing VIc alone gives Joint 187.65 without D. VIb alone gives 163.16 with D. Thus the regional correlation of the 15 cm ash strongly affects separation of the fields. The published fit retains the stratigraphic pair. Independent confirmation of D here would be especially valuable.
* **Mazama.** The 1 cm contours extend about 1,896 / 1,860 km NE. Both withheld ceilings are satisfied in blocks, and Beauty also in the outer quarter. Removing Burnt Knob gives 148.427 / 143.547 and removing Beauty gives 148.607 / 143.597. Testing the 47 cm excision gives 148.432 / 143.552. A 4.5 cm Beauty ceiling gives 148.477 / 143.563. Local focusing and erosion still limit interpretation.
