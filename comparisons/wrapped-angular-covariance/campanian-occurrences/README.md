# Campanian Ignimbrite occurrence and preservation tests

All five fits use the same all-site wrapped angular covariance and all-bearing continuation. They vary the field evidence described below. The two bearings pass through the western Marmara core MD01-2430 (85.73°) and the Borshchevo 5 excavation (50.17°). Each distance is the outer 1 cm crossing measured from the vent. The principal fit also has geographic, quadrant and distal held-out predictions. [Full audit](../../../data/audits/Campanian-Ignimbrite/occurrence-review/README.md) · [Native held-out predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/heldout.csv.gz)

| Training evidence | Rows | Median map (km³) | Q25–Q75 maps (km³) | 1 cm towards MD01 (km) | 1 cm towards B5 (km) |
|---|---:|---:|---:|---:|---:|
| [Principal](principal.json) | 220 | 385.8 | 276–574 | 2,668 | 3,008 |
| [Weaker retention and log resolution](weaker-transfer.json) | 220 | 385.7 | 275–577 | 2,640 | 2,982 |
| [Omit 13 interpretation-sensitive records](omit-interpretations.json) | 207 | 387.6 | 275–581 | 2,641 | 2,984 |
| [Omit the three Marmara beds](omit-marmara.json) | 217 | 385.5 | 275–577 | 2,648 | 3,009 |
| [Omit Borshchevo 5](omit-borshchevo.json) | 219 | 381.8 | 273–568 | 2,667 | 2,981 |

The weaker fit doubles the capacities at CET1, CT85-5, Stalać and Rasova and the upper endpoint at Cavallo. The five Aksu log envelopes use two pixels of uncertainty per edge. B5 uses the excavation maximum of 25 cm as a conditional ceiling. The broader omission removes these eleven records plus the chronologically assigned Chios KC-13 bed and DED87-08, whose primary interpretation is site-specific. The two Edremit beds with reported widths remain in the fit. [Row-level source evidence](../../../data/audits/Campanian-Ignimbrite/occurrence-review/field-records.csv) · [Original log and edge bounds](../../../data/audits/Campanian-Ignimbrite/occurrence-review/aegean/README.md)

The principal latent median is 7.07 cm at MD01, where 14 cm was measured. It is 2.17 cm at B5, where the named wall preserves 12 cm. The B5 reading extends the 1 cm crossing on its bearing by 27 km. All five fits and integrations pass their recorded numerical checks. Each scenario file includes local medians and 1 cm distances for the full comparison set. These estimates use the model quadrature. The case catalogue uses its independently integrated median grid. [Registered case](../../../eruptions/campanian-ignimbrite/README.md)

Run `python -m benchmarks.wrapped_angular.campanian_occurrences SCENARIO` with the name of each linked JSON file, omitting its extension. Run `python -m benchmarks.wrapped_angular.campanian_occurrences verify` to check the training counts, hashes, numerical status and principal integrals.
