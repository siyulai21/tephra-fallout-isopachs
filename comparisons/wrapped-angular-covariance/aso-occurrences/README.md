# Aso-4 field interpretations and geographic sensitivity

The 117-site principal reconstruction integrates to **605 km³** of bulk fallout. Omitting either of the two newly recovered records at the outer Pacific and southwestern marine sites shifts the median-map integral by 27–31 km³. The wider-bound interpretation changes it by 3 km³. Local predictions can differ appreciably from individual observed beds. [Principal results](../../../eruptions/aso-4/results/wrapped-angular-covariance/README.md) · [Field evidence and bounds](../../../data/audits/Aso-4/occurrence-review/README.md)

| Refit | Sites | Q25 / median / Q75 map integrals (km³) | Median at SO202-39-3 (cm) | Median at CSH1 (cm) |
|---|---:|---:|---:|---:|
| [Principal](principal.json) | 117 | 357 / 605 / 1,093 | 1.27 | 25.23 |
| [Weaker retention and field bounds](weaker-transfer.json) | 117 | 361 / 608 / 1,090 | 1.22 | 25.36 |
| [Alternative core recoveries](alternate-core-readings.json) | 117 | 359 / 606 / 1,092 | 1.23 | 25.35 |
| [Include the historic Tonokori reading](include-tonokori.json) | 118 | 348 / 586 / 1,052 | 1.27 | 24.63 |
| [Omit SO202-39-3](omit-shatsky.json) | 116 | 341 / 577 / 1,041 | 1.07 | 25.26 |
| [Omit CSH1](omit-okinawa.json) | 116 | 340 / 573 / 1,034 | 1.28 | 19.50 |
| [Omit 20 qualified records together](omit-interpretations.json) | 97 | 379 / 639 / 1,151 | 1.24 | 25.61 |

The weaker-transfer fit doubles the caps at five disturbed or incompletely described beds, treats three water-laid 15 cm observations as upper limits, and permits the full Kurosaki bed to be the ash-bearing maximum. It halves the lower and doubles the upper endpoint of the two interpreted Hokkaido field-guide ranges. These transfer assumptions are sensitivity choices. The alternate-core fit substitutes one observation per station using U1424’s 3–8 cm alternative to 794A, the workbook’s 6 cm for 797B, the earlier 3 cm at C9001C, and 5 cm at U1436. The Tonokori test restores the previous 35 cm reading. Every run uses the registered primary source-area geometry and repeats the model fit. The JSON files retain local medians at 12 named sites. [Scenario definitions and replay](../../../benchmarks/wrapped_angular/aso_occurrences.py)

At Yasuda Loc. 1, the fitted median field is 3.64 cm against the 15 cm measured silt-admixed bed. The neighboring 7 cm upper limit is compatible with that median. The two records describe local preservation in a coastal exposure. At CSH1 the fitted median is 25.23 cm for the observed 32 cm bed. The median falls to 19.50 cm when CSH1 is held out. At Shatsky the corresponding values are 1.27 cm fitted and 2.5 cm observed. Those discrepancies remain visible in the site predictions. [Measured and bounded site fits](../../../eruptions/aso-4/results/wrapped-angular-covariance/measured-sites.csv.gz)

All seven calculations passed the recorded numerical and integration checks. The sensitivity series uses the same adaptive Earth integration for each fit. Its principal median is 604.55 km³. The independently rendered median grid integrates to 604.59 km³. Each value in the Q25 and Q75 columns integrates its respective pointwise thickness map. The principal conditional 95% interval over coherent whole-deposit draws is 382–3,173 km³. The contour support screen accepts station brackets only. The finite-Earth power-law estimate retains its divergent infinite-plane-tail flag. [Integration record](../../../eruptions/aso-4/results/wrapped-angular-covariance/earth-integrals.json) · [Contour and tail calculations](../../../eruptions/aso-4/results/wrapped-angular-covariance/volume-methods/volume-methods.json)
