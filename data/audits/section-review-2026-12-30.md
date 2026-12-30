# Road cuts, cores and excavation logs · 30 December 2026 UTC

**49 new physical sections, 16 revised interpretations and 15 source checks.** The 16 comprise seven field qualifiers, five partial sections and four walls split into beds. Fourteen Hudson station ties and one Bunmei measurement now have direct support without changing the earlier numerical reading. The [survey](../all-observations.csv) gains 41 positions. Eight excavation logs share existing site coordinates. The [phase registers](../inputs/README.md) keep those sections separate. The net change is 62 phase rows. The table counts each affected section once.

[Starting revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/50c7c3ea93204a207a7072a3a944c1cffd742972) → current directional SPS, estimated bulk km³. Single and Joint are alternative estimates. The tail is included in Single. No vent moved.

| Case | Added / revised or verified | Single | Of which tail | Joint |
|---|---:|---:|---:|---:|
| [Taupō](../../eruptions/taupo-232/README.md) | 31 / 0 | 104.36 → 107.49 | 60.33 → 62.74 | 91.98 → 87.37 |
| [Novarupta](../../eruptions/novarupta-1912/README.md) | 7 / 0 | 31.90 → 32.90 | 12.90 → 13.38 | 31.78 → 33.27 |
| [Mount St. Helens](../../eruptions/mount-st-helens-1980/README.md) | 1 / 0 | 1.1670 → 1.1663 | 0.0616 → 0.0682 | 1.1488 → 1.1491 |
| [Hudson](../../eruptions/hudson-1991/README.md) | 2 / 14 | 5.4548 → 5.4515 | 2.3556 → 2.3539 | 5.5606 → 5.5246 |
| [Calbuco](../../eruptions/calbuco-2015/README.md) | 0 / 7 | 0.3486 → 0.3564 | 0.0702 → 0.0735 | 0.3056 → 0.3227 |
| [An-ei](../../eruptions/sakurajima-anei/README.md) | 0 / 5 | 1.9533 → 2.1220 | 1.4301 → 1.5602 | – |
| [Bunmei](../../eruptions/sakurajima-bunmei/README.md) | 3 / 1 | 0.7043 → 0.7039 | 0.1742 → 0.1751 | – |
| [Sueyoshi](../../eruptions/sakurajima-p11/README.md) | 3 / 2 | 0.4456 → 0.4424 | 0.1422 → 0.1410 | – |
| [Satsuma](../../eruptions/sakurajima-satsuma/README.md) | 2 / 2 | 8.1347 → 8.0494 | 3.8882 → 3.8378 | 7.6064 → 7.5965 |

## Evidence and sensitivity

For the following tests, vary the specified rows in a temporary copy of the new phase table. Reconstruct with `evidence.reconstruct` and `scripts.publish_phases.primary(slug)`. Omission removes every component of the named sections. Results are Single / Joint in km³. These comparisons test sensitivity to evidence choices and shared assumptions. They give no probability of those assumptions being true.

* [Taupō](taupo-232/PULLAR.md). The 31 Kaingaroa profiles record Taupō material beneath Kaharoa. Pumice, soil and possible flow enclose the fall. The ceilings span 20–130 cm and depend on preservation and packing. Single predicts 10.37–17.69 cm there. Both models satisfy all 31 upper limits even on holdout. These permissive bounds still change spatial support and the joint calibration. Doubling the ceilings gives 105.27 / 90.73. Removing thin sections 6 and 19 gives 106.61 / 86.83. Omitting Bonisch 84–88 gives 107.02 / 87.32. Setting section 22 to 40 cm gives 107.42 / 87.34. Removing all 31 restores 104.36 / 91.98. The tail supplies 58% of Single. The distal log errors remain large.
* [Novarupta](novarupta-1912/NORTH-PACIFIC.md). The seven Kodiak ash minima fit below the predicted thicknesses. Spatial holdout misses some, with mean one-sided log errors of 0.244 / 0.389 on these minima. Keeping only the wider sampled interval at RW-S31516 and RW-S31520 (5.08 and 10.16 cm) gives 32.86 / 33.15. Omitting RW-S31530 near the KAL profile gives 32.74 / 33.06. Omitting all seven restores 31.90 / 31.78. The historical locations are approximate.
* [Mount St. Helens](mount-st-helens-1980/HEARD.md#a-measured-ash-component-at-wasku). Wasku gives a conditional minimum of 0.6 cm of ash in litter. The fit gives 3.01 cm. Halving the floor gives 1.1662 / 1.1489. Omitting it for uncertain date or retention gives 1.1670 / 1.1488.
* [Hudson](hudson-1991/PHASES.md). Magdalena LM01a and LM02 give conditional ceilings of 11 and 9 cm. Both predictions from Single are close to 7 cm. Doubling both ceilings gives 5.448 / 5.548. Removing them gives 5.455 / 5.561. At these and 14 previous stations, individual glass analyses support Phase II. A contribution from Phase I remains possible.
* [Calbuco](calbuco-2015/VALLE_ULMOS.md#seven-distal-field-limits-on-5-july). At CAL073–079 the field descriptions question even 1 mm. Single exceeds the resulting 0.1 cm ceilings at 073–075. Spatial holdout errors on the seven limits average 0.533 / 0.383. At twice the limits the volumes are 0.377 / 0.342. Removing the seven gives 0.418 / 0.372. Reinstating seven nominal 0.05 cm measurements gives 0.349 / 0.306.
* [An-ei](sakurajima-anei/katsume.md). Early village readings constrain accumulation up to the observation. Converting them to section minima increases Single despite missing four floors in the final map. Mean spatial holdout shortfall on the five minima is 1.047. Restoring complete status gives 1.953. Omitting the four Katsume entries gives 1.761. Omitting Matsuyama as well gives 1.356. The tail supplies 74% of the current estimate.
* [Bunmei](sakurajima-bunmei/kiriki.md), [Sueyoshi](sakurajima-p11/kiriki.md) and [Satsuma](sakurajima-satsuma/kiriki.md). The excavation plans lack geodetic control for internal offsets. Remove just the new trenches to give 0.7043, 0.4456 and 8.135 / 7.606. Remove the Kiriki representative as well to give 0.7045, 0.4473 and 8.106 / 7.564. Single gives 15.63 cm at the Bunmei proxy, below the intact 21, 25 and 28 cm profiles. Omitting just the 2 cm remnant gives 0.7004. Local units cannot be extrapolated independently from a single excavation. All six supported joint maps remain available.

## Holdouts

Mean absolute natural log error for **unchanged measured sections**. In each new spatial block or distal fold I withheld the same section IDs in the old and new registers. Each fit used only its training rows, the primary configuration and the publication holdout resolution, 161 × 240. Exclude changed numerical, phase and coverage fields from the paired score, retain unchanged readings with stronger references and intersect available predictions. Cells give paired count and earlier → current error. A dash means no supported joint map.

| Case | Single block | Single distal | Joint block | Joint distal |
|---|---:|---:|---:|---:|
| Taupō | 12 · 3.546 → 3.705 | 12 · 3.782 → 3.782 | 12 · 2.701 → 3.020 | 12 · 3.529 → 3.529 |
| Novarupta | 75 · 0.994 → 1.000 | 25 · 0.738 → 0.727 | 75 · 1.075 → 1.086 | 25 · 0.856 → 0.832 |
| Mount St. Helens | 185 · 1.275 → 1.275 | 55 · 1.806 → 1.806 | 141 · 1.337 → 1.337 | 55 · 1.793 → 1.793 |
| Hudson | 97 · 0.379 → 0.379 | 22 · 0.573 → 0.573 | 97 · 0.432 → 0.431 | 22 · 0.481 → 0.475 |
| Calbuco | 201 · 0.701 → 0.692 | 31 · 0.939 → 0.939 | 201 · 0.634 → 0.610 | 31 · 1.122 → 1.122 |
| An-ei | 82 · 1.250 → 1.240 | 16 · 2.634 → 2.634 | – | – |
| Bunmei | 106 · 1.497 → 1.488 | 24 · 0.527 → 0.517 | – | – |
| Sueyoshi | 49 · 0.506 → 0.509 | 10 · 0.581 → 0.581 | – | – |
| Satsuma | 59 · 0.899 → 0.902 | 16 · 1.150 → 1.079 | 32 · 0.694 → 0.695 | 16 · 1.089 → 1.110 |

**Published measured scores** use each edition’s own folds. Their differences can reflect a change of membership. For example, the Calbuco distal measured set falls from 38 to 31, while errors on the same 31 barely change. At Taupō the apparent improvement in Single reverses on matched spatial folds, and both joint and single distal errors are unchanged at displayed precision. The new limits do not establish improved predictability.

| Case | Single block | Single distal | Joint block | Joint distal |
|---|---:|---:|---:|---:|
| Taupō | 4.051 → 3.705 | 4.752 → 3.782 | 2.832 → 3.020 | 3.692 → 3.529 |
| Novarupta | 0.871 → 1.000 | 0.972 → 0.727 | 0.945 → 1.086 | 1.133 → 0.832 |
| Mount St. Helens | 1.275 → 1.275 | 1.806 → 1.806 | 1.312 → 1.337 | 1.793 → 1.793 |
| Hudson | 0.379 → 0.379 | 0.573 → 0.573 | 0.424 → 0.431 | 0.481 → 0.475 |
| Calbuco | 0.718 → 0.692 | 0.972 → 0.939 | 0.649 → 0.610 | 1.076 → 1.122 |
| An-ei | 1.246 → 1.240 | 2.461 → 2.634 | – | – |
| Bunmei | 1.497 → 1.473 | 0.527 → 0.517 | – | – |
| Sueyoshi | 0.504 → 0.507 | 0.529 → 0.500 | – | – |
| Satsuma | 0.878 → 0.860 | 1.150 → 1.079 | 0.679 → 0.644 | 1.089 → 1.110 |

All eligible Single sections scored. Joint block predictions cover 141/185 measured sections at St. Helens and 36/63 at Satsuma. Across evidence types and both designs, joint section coverage is 308/384 and 59/97 there and complete in the other four cases. Individual package coverage across both designs is 1,418/1,503 at Taupō, 18/89 at Novarupta, 1/23 at St. Helens, 31/58 at Hudson, 81/88 at Calbuco and 4/70 at Satsuma. [Scores and denominators by kind](../../comparisons/joint-scores.csv) · [Volumes, coverage and warnings](../../comparisons/principal-volumes.csv).
