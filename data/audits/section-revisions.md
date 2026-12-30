# Wall and field evidence under section fitting

## Decisions before fitting

Compare the published section model at `e87287a3` with the same model on the revised evidence. Use the revised geographic blocks and distal splits for both editions. Apply each held-out section ID to both training sets and score predictions on shared unchanged sections. The prior Che84 entry shares a proxy with Che-5. Withhold both when testing Che-5. Exclude changes of constraint and identity from paired scores. Report absolute log error on measured thicknesses and absolute log distance beyond admissible intervals separately. Lower errors favour prediction. Report failures and the operational scores with all eligible observations. Use the field evidence for inclusion, irrespective of error direction. No tuning.

Inspect Single and supported Joint at all three scales. Check volumes, extrapolated tail and maximum outward reaches at 1, 2, 8 and 16 cm where resolved. Keep the model and vents fixed. Repeat full-data fits under the following assumptions.

* [Kōkotsuka](kokotsuka.md). Omit the cluster, retain only C7 for Vb and VIb or C16 for IX, then shift the entire grid by the alternative Tokyo datum offset. Test VIb as intact and IX as partial. For Vb the opening contribution is missing. Test a single conservative 6 cm lower bound at F10 in place of the cluster.
* [Kurile Lake](kurile-lake-ko/README.md). Omit PRY, restore just the former location, test the 9.7–13.2 cm interval assuming no wash-in, or restore only the excluded Che84 entry as recorded. Check against the previous combined interpretation.
* [Oldoinyo Lengai](oldoinyo-lengai-2007/README.md). Remove D009 and D051 together and compare against the former ceilings.
* [Sunset Crater](sunset-crater-1085/README.md). Keep the 23 additional scoria localities and 15 newly corroborated stations in the occurrence archive. Test the potential overlap with the lettered series by omitting T30, T45, T49, T51 and T60 together. Also test swapping the locations of matched T stations for unregistered zone-12 sample proxies, without changing any thickness. The publication inputs stay fixed.
* [Hudson](hudson-1991/README.md). Omit all new stations together and the Phase I and Phase II groups separately. Test withholding Baguales and replacing it with the alternative figure position (45.406° S, 72.735° W). Omit El Alto and relax the minimum from 32 to 28 cm. Treat the pits as one field. Test omitting Río Cajón for possible overlap with K17, and omit Río Cofré, Torreones and Coihaique together for possible snow or soil effects.

## Results for 30 December 2026 UTC

The [Japanese and Kolyma logs](https://github.com/siyulai21/tephra-fallout-isopachs/commit/3e16d118e8d4e74ccf7e1f09b1060236e6139c74), [field registers](https://github.com/siyulai21/tephra-fallout-isopachs/commit/63c908c18ce3ad0f94736103437217a47a7af494) and [Aysén readings](https://github.com/siyulai21/tephra-fallout-isopachs/commit/bb0bb546243a0fa5fb6301ce219b5e6d72b8a28a) were fixed before comparison with the [previous edition](https://github.com/siyulai21/tephra-fallout-isopachs/commit/e87287a3bf1849606043726292f3d9f1a0daee2c). Count each evidence row once, including rows that changed in several fields. The 40 additions, three revisions and one withdrawal increase the [survey](../all-observations.csv) from 9,989 to 10,019 rows. Kikai’s ten Vb bands constrain whole sections but cannot isolate the opening pumice in that survey. Che84 was in the phase register only.

### Published bulk volumes in km³

Single includes the indicated tail. Joint includes the unresolved contribution. All four existing Joint reconstructions remain available. A dash means the supported layers do not allow a Joint comparison.

| Deposit | Added / revised / removed | Single | Of which tail | Joint |
|---|---:|---:|---:|---:|
| [Kikai](../../eruptions/kikai-akahoya/README.md) | 10 / 0 / 0 | 135.684402 → 135.796875 | 35.320790 → 35.512494 | 167.605625 → 168.157899 |
| [Kurile Lake](../../eruptions/kurile-lake-ko/README.md) | 0 / 1 / 1 | 95.800222 → 107.399596 | 19.546333 → 16.460763 | 83.496417 → 91.936297 |
| [Sueyoshi](../../eruptions/sakurajima-p11/README.md) | 16 / 0 / 0 | 0.460114 → 0.463482 | 0.149245 → 0.152744 | – |
| [Satsuma](../../eruptions/sakurajima-satsuma/README.md) | 2 / 0 / 0 | 7.071188 → 7.039427 | 3.262276 → 3.240265 | 7.656993 → 7.637013 |
| [Lengai](../../eruptions/oldoinyo-lengai-2007/README.md) | 0 / 2 / 0 | 0.023506 → 0.017621 | 0.013782 → 0.009613 | – |
| [Hudson](../../eruptions/hudson-1991/README.md) | 12 / 0 / 0 | 5.451508 → 6.849077 | 2.353883 → 3.203020 | 5.491950 → 5.675344 |

### Geographic prediction

The published mean absolute log errors on measured sections use each edition’s own splits. The distal measured counts change from 72 to 73 at Kikai, 12 to 11 at Sueyoshi and 22 to 25 at Hudson. See [Single](../../comparisons/principal-volumes.csv) and [Joint](../../comparisons/joint-scores.csv) for score coverage.

| Deposit | Single blocks | Single distal | Joint blocks | Joint distal |
|---|---:|---:|---:|---:|
| Kikai | 1.419 → 1.426 | 1.483 → 1.495 | 1.114 → 1.214 | 1.056 → 1.087 |
| Kurile Lake | 0.960 → 0.952 | 0.691 → 0.664 | 0.779 → 0.728 | 0.746 → 0.622 |
| Sueyoshi | 0.462 → 0.460 | 0.545 → 0.545 | – | – |
| Satsuma | 0.886 → 0.876 | 1.254 → 1.254 | 0.568 → 0.571 | 0.933 → 0.920 |
| Lengai | 0.482 → 0.480 | 0.311 → 0.311 | – | – |
| Hudson | 0.379 → 0.416 | 0.573 → 0.512 | 0.437 → 0.434 | 0.497 → 0.443 |

For the matched comparison use `folds` on the revised phase register and `evidence.reconstruct` at the validation resolution of 161 × 240 per training set. Withhold all readings for each test section as specified above. Score the segmented predictions on unchanged targets shared by the runs. Cells give count · earlier → revised mean absolute log error. These development checks share spatially correlated observations.

| Measured sections | Single blocks | Single distal | Joint blocks | Joint distal |
|---|---:|---:|---:|---:|
| Kikai | 120 · 1.430 → 1.426 | 73 · 1.510 → 1.495 | 120 · 1.113 → 1.214 | 73 · 1.090 → 1.087 |
| Kurile Lake | 64 · 0.958 → 0.952 | 21 · 0.691 → 0.664 | 36 · 0.764 → 0.728 | 21 · 0.746 → 0.622 |
| Sueyoshi | 53 · 0.466 → 0.460 | 11 · 0.545 → 0.545 | – | – |
| Satsuma | 67 · 0.870 → 0.876 | 16 · 1.254 → 1.254 | 23 · 0.571 → 0.571 | 16 · 0.933 → 0.920 |
| Lengai | 104 · 0.482 → 0.480 | 15 · 0.311 → 0.311 | – | – |
| Hudson | 97 · 0.401 → 0.416 | 25 · 0.522 → 0.512 | 97 · 0.440 → 0.434 | 25 · 0.459 → 0.443 |

Pool by section within each design. For a limit or range use zero inside the admissible set and absolute log distance to the nearest endpoint outside it.

| Constraint | Single blocks | Single distal | Joint blocks | Joint distal |
|---|---:|---:|---:|---:|
| Measured | 505 · 0.8018 → 0.8028 | 161 · 1.0469 → 1.0350 | 276 · 0.7855 → 0.8227 | 135 · 0.9012 → 0.8755 |
| Minimum | 330 · 0.3247 → 0.3497 | 25 · 1.0414 → 1.0446 | 286 · 0.1154 → 0.1198 | 16 · 0.9280 → 0.8700 |
| Range | 126 · 0.5990 → 0.6180 | 52 · 0.6587 → 0.6553 | 62 · 0.6415 → 0.6755 | 28 · 0.7527 → 0.7274 |
| Upper | 19 · 0.4517 → 0.4572 | 9 · 0.0516 → 0.0576 | 14 · 0.5222 → 0.5772 | 7 · 0.3135 → 0.3154 |

Single covered the eligible sections. Joint support can disappear under withholding. For blocked Kurile Lake, Joint scored 36/64 measured sections, 4/6 ranges and 0/8 minima. At Satsuma these counts were 23/67, 35/40 and 2/10, plus 2/5 ceilings. Package coverage also falls, including 0/16 and 0/79 measured packages respectively. At Hudson 24/51 and at Kikai 281/330 measured packages scored in blocks. Missing predictions contribute no score. The averages for the two models therefore describe different populations. The increase in blocked Joint error on matched measurements is concentrated at Kikai. Single worsens on blocked Hudson minima from 1.423 to 1.653 across 40 unchanged sections.

### Geological review and leverage

**Kurile Lake.** The [original contacts](kurile-lake-ko/README.md#priyatnoye-core-upper-kolyma--30-december-2026-utc) remove a 0.8 cm silt parting from the 14 cm package. The 9.7 cm of logged tephra cannot establish a minimum for direct fallout if ash washed in. Even the 13.2 cm ceiling assumes retention and comparable packing. Without wash-in the 9.7–13.2 cm interval would give 94.17 km³. Reverting the western basin locator alone changes Single by less than 0.001 km³. The 8 cm northwestern reach grows from 439 to 633 km while the tail volume falls. In Joint the mapped Unit II changes only from 5.073 to 5.086 km³. The unassigned contribution grows from 78.423 to 86.850 km³. Single gives 1.31 cm at Priyatnoye and 1.26 cm at nearby Goluboye against the latter’s reported 12 cm. The large regional discrepancy survives. Keep the 2 cm Che-5 bed separate from the irregular Che84 inclusions.

**Hudson.** The [four Phase I and eight Phase II sites](hudson-1991/PHASES.md#aysén-forest-and-farm-surveys) give whole-section minima. The southeast 1 cm reach grows from 586 to 699 km. The tail joins at 4 cm instead of 4.76 cm and adds 0.85 km³ to the change. Joint’s mapped Phase II subtotal falls from 1.491 to 1.447 km³. Phase I still has too little support for its own map. Northern coverage is especially weak. Single predicts about 0.046 cm at Baguales and 0.053 cm at Torreones against minima of 0.6 and 0.4 cm. Torreones also misses by 2.85 log units under block withholding.

Río Cajón (BR19, 62–63.5 cm) and K17 (54 cm summed at K17 alone) are about 0.8 km apart on the available positions. Neither survey establishes a shared cut. Omitting BR19 gives 5.14 km³. **Exploratory checks** after seeing this sensitivity give 5.15 km³ with the two separate records placed at the K17 proxy without summing, 5.21 without K17, and 5.21 without Río Cofré alone. A precise field tie matters. The larger published volume depends on the spatial arrangement and several individual records.

**Lengai.** The observed survey minimum of 4 mm supplies the lower endpoints at D009 and D051. Single still predicts 2.88 cm at D051 against 0.4–1 cm. The tail anchor moves from 2 to 2.38 cm and the rate rises from about 0.104 to 0.138 per km. The westward 1 cm reach contracts from 26.5 to 22.6 km. **Exploratory checks** restoring one old ceiling at a time give 0.023533 km³ for D051 and 0.017608 km³ for D009. The former accounts for nearly all the change despite little change in average holdout error.

**Kōkotsuka.** The 28 intervals sample only 17 verticals on one spur. Kikai’s eastern 1 cm reach barely changes. Sueyoshi’s east-northeast 8 cm reach grows by about 1.3 km. Treating the surviving VIb lenses as complete shortens it. Satsuma’s 8 cm extent remains longest to the south-southeast. Single predicts about 22 cm at both bracketing profiles against 23–33 cm. Making IX partial would lower Joint to 7.225 km³. Additional independent cuts would test how representative this spur is.

**Sunset Crater.** The [sample register](sunset-crater-1085/README.md) adds 23 occurrence localities and corroborates 15 previously uncertain ones outside the numerical count. The inferred registration requires about 7.5% east–west stretch and lacks independent ground control. Published Single and Joint remain about 0.662 and 0.494 km³. Omitting the five possible overlaps gives 0.679 and 0.440 km³. Substituting the sample proxies at 49 T stations gives 0.640 and 0.427 km³. Keep the original measurement positions pending independent control.

### Map checks

Reviewed full, intermediate and proximal Atlas views with observations and contours separately. All 77 Single and combined Joint lines closed around their vents. The outer lines enclose the following numbers of sections with a whole-deposit constraint. Enclosure alone says little about the accuracy of the predicted thickness.

| Deposit | Outermost cm | Single | Joint |
|---|---:|---:|---:|
| Kikai | 1 | 389/400 | 385/400 |
| Kurile Lake | 0.5 | 82/84 | 73/84 |
| Sueyoshi | 8 | 86/88 | – |
| Satsuma | 8 | 119/122 | 119/122 |
| Lengai | 1 | 169/174 | – |
| Hudson | 0.5 | 145/155 | 155/155 |

The 0.5 cm display floor limits coverage for Kurile Lake Joint and Hudson Single. Kikai has 16 further sections without whole-deposit bounds and Hudson has one. The remote curves cross unsampled water or terrain. The elongated Hudson tail in particular needs distal checks independent of the two Aysén surveys.

### Alternative readings and extrapolation

Repeat the listed changes separately from the revised register with the same section reconstruction. The last column gives the maximum Single radius among model rays at each thickness, in equal-area coordinates. It includes extrapolated levels below the display cutoff. For the revised fits, invert the Atlas Single grid ranks below the tail join and take the outer crossings. On the previous edition these grid estimates differed by less than 0.1 km from direct evaluation. Digits are for comparison across runs. They do not describe field precision.

| Deposit | Input | Single km³ | Tail km³ | Joint km³ | Reach at 1 / 2 / 8 / 16 cm (km) |
|---|---|---:|---:|---:|---|
| Kikai | Revised | 135.79687 | 35.51249 | 168.15790 | 1177.6 / 923.5 / 508.8 / 323.8 |
| Kikai | Omit additions | 135.68440 | 35.32079 | 167.60563 | 1177.0 / 922.9 / 509.1 / 324.5 |
| Kikai | One cut | 135.91814 | 35.38200 | 167.72077 | 1176.9 / 922.8 / 509.1 / 325.0 |
| Kikai | Change datum | 135.82349 | 35.51916 | 168.17143 | 1177.6 / 923.4 / 508.8 / 323.9 |
| Kikai | F10 minimum | 135.71170 | 35.32844 | 167.61288 | 1176.9 / 922.8 / 509.1 / 324.6 |
| Kurile Lake | Revised | 107.39960 | 16.46076 | 91.93630 | 1457.1 / 1192.6 / 632.6 / 350.1 |
| Kurile Lake | Omit PRY | 106.02802 | 14.85877 | 91.85070 | 1453.0 / 1187.6 / 625.9 / 344.4 |
| Kurile Lake | Earlier position | 107.39968 | 16.46077 | 91.93636 | 1457.1 / 1192.6 / 632.6 / 350.1 |
| Kurile Lake | 9.7–13.2 cm | 94.16989 | 19.47435 | 83.51620 | 1319.8 / 1023.4 / 434.5 / 226.0 |
| Kurile Lake | Restore Che84 | 108.67353 | 16.52322 | 91.41515 | 1454.7 / 1190.9 / 633.9 / 354.0 |
| Kurile Lake | Earlier inputs | 95.80022 | 19.54633 | 83.49642 | 1324.1 / 1029.1 / 439.0 / 228.8 |
| Sueyoshi | Revised | 0.46348 | 0.15274 | – | 106.8 / 86.4 / 55.2 / 40.3 |
| Sueyoshi | Omit additions | 0.46011 | 0.14924 | – | 104.0 / 84.3 / 53.9 / 39.5 |
| Sueyoshi | One cut | 0.46149 | 0.15006 | – | 104.6 / 84.8 / 54.2 / 39.7 |
| Sueyoshi | Change datum | 0.46126 | 0.15154 | – | 106.0 / 85.8 / 54.8 / 40.0 |
| Sueyoshi | Complete VIb | 0.45024 | 0.13180 | – | 101.3 / 81.6 / 52.8 / 38.2 |
| Satsuma | Revised | 7.03943 | 3.24027 | 7.63701 | 320.7 / 249.9 / 133.4 / 77.2 |
| Satsuma | Omit additions | 7.07119 | 3.26228 | 7.65699 | 322.7 / 251.4 / 133.9 / 77.3 |
| Satsuma | One cut | 7.05504 | 3.25107 | 7.64276 | 321.7 / 250.6 / 133.7 / 77.2 |
| Satsuma | Change datum | 7.04048 | 3.24145 | 7.64254 | 320.8 / 250.0 / 133.4 / 77.1 |
| Satsuma | Partial IX | 7.02032 | 3.22901 | 7.22480 | 320.0 / 249.4 / 133.1 / 77.0 |
| Lengai | Revised | 0.01762 | 0.00961 | – | 22.6 / 16.4 / 4.4 / 2.5 |
| Lengai | Omit D009 and D051 | 0.01787 | 0.00970 | – | 23.0 / 16.7 / 4.5 / 2.6 |
| Lengai | Earlier inputs | 0.02351 | 0.01378 | – | 26.5 / 18.6 / 4.4 / 2.5 |
| Hudson | Revised | 6.84908 | 3.20302 | 5.67534 | 699.1 / 545.7 / 120.6 / 85.1 |
| Hudson | Omit additions | 5.45151 | 2.35388 | 5.49195 | 585.6 / 460.1 / 123.2 / 83.2 |
| Hudson | Omit new I | 6.95742 | 3.45259 | 5.31327 | 725.9 / 564.1 / 120.0 / 84.1 |
| Hudson | Omit Baguales | 6.74065 | 3.09750 | 5.34193 | 694.7 / 542.5 / 120.0 / 85.2 |
| Hudson | Omit El Alto | 6.81747 | 3.19099 | 5.63867 | 699.7 / 545.8 / 120.0 / 84.8 |
| Hudson | 28 cm El Alto | 6.86395 | 3.21781 | 5.67714 | 700.0 / 546.2 / 120.4 / 84.9 |
| Hudson | Omit new II | 5.33615 | 2.07005 | 4.93163 | 563.8 / 445.4 / 124.2 / 85.0 |
| Hudson | Move Baguales | 6.79096 | 3.15581 | 5.59577 | 696.8 / 544.1 / 120.4 / 85.2 |
| Hudson | Omit Río Cajón | 5.14236 | 1.92370 | 5.59645 | 562.3 / 445.1 / 121.7 / 85.3 |
| Hudson | Omit possible mixtures | 5.30007 | 2.15549 | 5.52115 | 582.2 / 458.6 / 121.9 / 84.2 |
