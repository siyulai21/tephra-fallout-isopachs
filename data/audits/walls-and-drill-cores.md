# Excavations and drill cores · 31 December 2026

[Registered inputs and comparison plan](https://github.com/siyulai21/tephra-fallout-isopachs/commit/306412214233c244bda2d4ef49b95a3e73053b4c) · [Single volumes](../../comparisons/principal-volumes.csv) · [Joint volumes](../../comparisons/joint-volumes.csv) · [Atlas](https://siyulai21.github.io/tephra-fallout-isopachs/)

The [master survey](../all-observations.csv) gained 37 sections, comprising three measurements, 17 ranges, 12 minima and five conditional ceilings. Two Minoan thickness constraints changed and one station moved. The source note for V10-58 changed without affecting the numbers. The [Rock Garden check](whakamaru-rangitawa/README.md) excludes three Onepuhi candidates from Rangitawa.

## Published results

All volumes are bulk km³. Single uses whole sections and Joint sums the supported components, including unassigned ash. The tail is the revised Single contribution beyond the segmented join. Counts give locations inside the outer line of each revised map. Some sections have no usable whole-section constraint.

| Field audit | Single before → after | Tail | Joint before → after | Single enclosed | Joint enclosed |
|---|---:|---:|---:|---:|---:|
| [Sakurajima Satsuma](sakurajima-satsuma/osumi.md) | 7.798 → 7.507 | 3.908 | 8.902 → 8.372 | 176/179 | 171/179 |
| [Los Chocoyos](los-chocoyos/README.md) | 681.731 → 686.272 | 366.302 | 775.822 → 780.560 | 102/102 | 102/102 |
| [Minoan](Minoan/occurrence-review/README.md) | 32.195 → 32.021 | 4.615 | 34.337 → 32.371 | 184/190 | 184/190 |
| [Bishop Tuff](bishop-tuff/README.md) | 130.797 → 130.186 | 32.258 | 146.708 → 146.708 | 34/36 | 35/36 |
| [Mazama](Mazama/CORE-LOGS.md) | 147.402 → 147.124 | 34.129 | 142.687 → 142.798 | 454/468 | 465/468 |
| [B-Tm](B-Tm/two-phase/shimokita.md) | 32.045 → 32.036 | 5.675 | 27.436 → 27.427 | 165/171 | 165/171 |
| [Aso-4](Aso-4/occurrence-review/README.md) | 599.470 → 599.000 | 368.291 | — | 129/132 | — |

## Prediction on matched sections

The table gives mean absolute natural-log errors on measurements with the paired count in parentheses. Lower is better. Use the revised geographic blocks and outer quarter from `folds`. For each split hold out those same section IDs from both editions, including every reading of each ID. Train from the remaining rows of that edition with the published options and validation grid. Keep only identical targets scored in both editions, ignoring changes to site names and citations. The seven prior phase files are unchanged between `e6842e21` and the rebased parent `9abb4c74`. These development tests do not independently validate the phase partition. Different target sets and fold boundaries in the case pages can change the unpaired comparison.

| Eruption | Single blocks | Single distal | Joint blocks | Joint distal |
|---|---:|---:|---:|---:|
| Satsuma | 0.912 → 0.919 (67) | 1.392 → 1.193 (19) | 0.712 → 0.700 (18) | 0.867 → 0.814 (19) |
| Los Chocoyos | 1.135 → 1.129 (63) | 0.811 → 0.799 (20) | 1.135 → 1.129 (58) | 0.708 → 0.684 (20) |
| Minoan | 0.883 → 0.896 (84) | 0.936 → 0.891 (34) | 1.049 → 1.041 (84) | 0.707 → 0.784 (34) |
| Bishop | 4.760 → 4.760 (3) | 4.379 → 4.379 (3) | 1.709 → 1.709 (3) | 1.830 → 1.830 (3) |
| Mazama | 0.8540 → 0.8547 (93) | 0.8030 → 0.8031 (36) | 1.110 → 1.107 (93) | 0.7781 → 0.7782 (36) |
| B-Tm | 0.5984 → 0.5988 (85) | 0.6957 → 0.6944 (21) | 0.6384 → 0.6389 (77) | 0.8062 → 0.8077 (21) |
| Aso-4 | 1.0337 → 1.0327 (93) | 0.8422 → 0.8405 (24) | — | — |

**Bound violations.** Keep one-sided and range scores separate. The 21 matched distal Satsuma intervals improve from 0.827 to 0.732 in Single, while three minima worsen from 0.396 to 0.451. The single distal Minoan minimum D26-171 worsens from 0.347 to 0.871 in Joint, with zero violation in Single. For eight Minoan distal intervals, Joint rises from 0.360 to 0.457. Mazama’s 68 matched outer ceilings give 0.1862 → 0.1861 in Single. The Los Chocoyos distal minimum at DSDP619 remains poorly predicted (2.439 → 2.431).

## What controls the result

The following alternatives change only the indicated rows on copies of the phase tables. Use the same SPS settings and integration rule throughout. No site was removed on the strength of its residual.

* **Satsuma.** The mapped core changes by less than 0.001 km³. The tail accounts for almost the entire decrease. Omitting the 20 Nagayoshi profiles while retaining the seven 鳴野原 A profiles gives **10.585 Single and 9.930 Joint**, a 41% increase in Single. Omitting only 鳴野原 A gives 7.653 and 8.786. With just one new vertical per excavation, CD4 and T1 give 7.715 and 8.774, or CD12 and D6 give 7.777 and 8.919. Shifting the latter excavation’s centroid to the abstract coordinates gives 7.531 and 8.537. Treating all 16 two-sided additions as minima gives 8.272 and 9.627. Dense exposures across two short walls or trench systems cannot settle offshore extent. The broad southern reach needs independent checks.
* **Los Chocoyos.** At 844B the logged 6 cm compares with a Single prediction of 3.96 cm. At 1241A the two log readings give one 5–6 cm interval against 4.32 cm. Omitting 844B gives 686.418 and 781.017. Omitting 1241A gives 681.601 and 774.524. Removing both restores the previous values. Weakening both to minima increases Joint to 884.612 while Single reaches 687.923. The correlation to LCY follows the paper desk’s Table 2 check. The logs constrain undivided ash and the long Pacific and Caribbean extensions remain uncertain.
* **Minoan.** At V10-49 the 0.5 cm lamina could have another origin. At V10-50 the coarse 49 cm above possible flow-in exceeds the Single prediction of 13.48 cm. The estimates depend on the log correlations and limited redistribution. Omission gives 32.038 and 32.372 without V10-49, 31.855 and 34.233 without V10-50, or 31.870 and 34.234 without both. Restoring the former 52 cm alone gives 32.142 and 32.624. Restoring only the former basal 80 cm gives 32.068 and 32.310. Restoring both gives 32.194 and 34.334. Returning V10-52 to its earlier position as well recovers the prior publication. These effects interact. V10-58 remains a 59 cm minimum. The Joint map reaches farther northeast and scores worse offshore on the common distal measurements.
* **Bishop.** Saltair adds a conditional ceiling for the lower bed only. Its 30 cm reflects possible concentration and uncertain primary fraction. Scoring it as an exact measurement instead would raise Single by **20.4% to 156.798**. The accepted fit predicts 2.49 cm. Omission gives 130.797. Joint stays at 146.708 in all three cases. At the 0.5 cm floor only 94.4% of sites are enclosed by Single. I26 and I34 have predictions of 0.490 and 0.370 cm. The broad eastward reach is poorly constrained. Three measured distal targets leave large prediction errors.
* **Mazama.** The 6 cm Bog A peat bed and four conditional ceilings extend northern coverage. Kananaskis uses a same-day location proxy and the Calgary correlation is tentative. Single-site omissions give Single 146.789–147.382 and Joint 142.343–142.964. Dropping all five restores the earlier values. Treating Bog A as a ceiling gives 146.523 and 142.217. The northeastern continuation beyond the Canadian sites remains an extrapolation.
* **B-Tm.** Omitting the 1 cm Noboribetsu trench restores the earlier values. Omitting the nearby JMA-V105 borehole as well gives 32.013 and 27.399. The two sites cannot independently identify the phases. Two outward turns persist in both total maps. No new turns appear in their thin levels.
* **Aso-4.** Omitting the Tokuji remnant restores 599.470. The preserved 2–3 cm at the school exposure gives only a 2 cm minimum after surge truncation, consistent with the 20.46 cm prediction. The northern extension and 61.5% tail share still depend on extrapolation. The 4X link remains provisional. The [Nagano bulletin contents](https://www.pref.nagano.lg.jp/kanken/johotekyo/kenkyuhokoku/kankobutsu/kiyo/2kan.html) and [library record](https://ndlsearch.ndl.go.jp/books/R000000004-I5287142) identify the Sakasayachi study without supplying its log.

## Publication checks

The six existing Joint maps retain the same components. Single and Joint totals close at every displayed level. Only B-Tm has flagged turns. Checked relief, lines and site symbols at full, regional and near-vent scales. No vent moved. For all seven cases the Atlas section IDs matched their maps and all 1,654 phase readings matched the input downloads with references. The 10,272-row master download matched the catalogue, including the 37 additions and the three revised constraints. The nine targeted evidence checks passed. The local Mazama verification lacked 177 externally linked originals. It verified the available sources and registered tables.
