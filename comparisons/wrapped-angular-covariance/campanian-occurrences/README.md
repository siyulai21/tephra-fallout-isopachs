# Campanian Ignimbrite occurrence and preservation tests

All five fits use the same 13 × 13 km source region, wrapped angular covariance and all-bearing continuation. The comparison changes only the training evidence described below. The two bearings pass through the western Marmara core MD01-2430 (85.73°) and the Borshchevo 5 excavation (50° approximately). Each distance is the outer 1 cm crossing measured from the vent. These full-data comparisons quantify dependence on the field interpretation. The principal model also has geographic, quadrant and distal held-out predictions. [Full audit](../../../data/audits/Campanian-Ignimbrite/occurrence-review/README.md) · [Native held-out predictions](../../../eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/heldout.csv.gz)

| Training evidence | Rows | Median map (km³) | Q25–Q75 maps (km³) | 1 cm towards MD01 (km) | 1 cm towards B5 (km) |
|---|---:|---:|---:|---:|---:|
| [Principal](principal.json) | 220 | 400.1 | 290–584 | 2,629 | 2,996 |
| [Weaker retention and log resolution](weaker-transfer.json) | 220 | 399.9 | 289–586 | 2,605 | 2,972 |
| [Omit 13 interpretation-sensitive records](omit-interpretations.json) | 207 | 401.5 | 289–591 | 2,604 | 2,973 |
| [Omit the three Marmara beds](omit-marmara.json) | 217 | 400.0 | 288–588 | 2,606 | 2,997 |
| [Omit Borshchevo 5](omit-borshchevo.json) | 219 | 396.2 | 287–576 | 2,628 | 2,970 |

The weaker fit doubles the capacities at CET1, CT85-5, Stalać and Rasova and the upper endpoint at Cavallo. The five Aksu log envelopes use two pixels of uncertainty per edge. B5 uses the excavation maximum of 25 cm as a conditional ceiling. The broader omission removes these eleven records plus the chronologically assigned Chios KC-13 bed and DED87-08, whose primary interpretation is site-specific. The two Edremit beds with reported widths remain in the fit. [Row-level source evidence](../../../data/audits/Campanian-Ignimbrite/occurrence-review/field-records.csv) · [Original log and edge bounds](../../../data/audits/Campanian-Ignimbrite/occurrence-review/aegean/README.md)

The principal latent median is 6.80 cm at MD01, where 14 cm was measured. It is 2.21 cm at B5, where the named wall preserves 12 cm. The B5 reading moves the eastern 1 cm crossing by 26 km and leaves substantial local underprediction. All five full fits and integrations pass their numerical checks. Each scenario JSON includes local medians and 1 cm distances for the full comparison set. Volume integrals here use the model integration routine. The case catalogue uses its published map integration, which agrees at whole-km³ precision. [Registered case](../../../eruptions/campanian-ignimbrite/README.md)

Run `python -m benchmarks.wrapped_angular.campanian_occurrences SCENARIO` with the name of each linked JSON file, omitting its extension. Run `python -m benchmarks.wrapped_angular.campanian_occurrences verify` to check the training counts, hashes, numerical status and principal integrals.
