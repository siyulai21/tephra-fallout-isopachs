# Campanian northern bounds and refitted geography

Changing the 195-observation input to the 200-observation principal input changes the northern and northwestern area above 1 cm from 0.869 to 0.664 million km². Removing the two reviewed Adriatic sites moves the northern crossing to 1,626 km. Removing the four lower Danube sites moves it to 1,013 km. All fits use the released all-bearing wrapped covariance, a 13 km source envelope, and the same Earth domain and priors. [Primary field audit](../../../data/audits/Campanian-Ignimbrite/northern-bounds/README.md) · [Principal map and volumes](../../../eruptions/campanian-ignimbrite/README.md)

| Field interpretation | Observations | NW / N / NNE / NE 1 cm crossing (km) | NW + N area ≥1 cm (million km²) | Median-map volume (km³) |
|---|---:|---|---:|---:|
| Principal, profile-calibrated | 200 | 448 / 1,017 / 2,073 / 2,896 | 0.664 | 404 |
| Preceding 195-reading edition | 195 | 508 / 1,237 / 2,219 / 2,903 | 0.869 | 428 |
| Omit both reviewed Adriatic sites | 198 | 694 / 1,626 / 2,453 / 2,936 | 1.361 | 462 |
| Omit the four reviewed loess sites | 196 | 435 / 1,013 / 2,083 / 2,890 | 0.660 | 409 |
| Omit all six reviewed bounds | 194 | 681 / 1,634 / 2,459 / 2,928 | 1.362 | 473 |
| Omit the anonymous S2-Romania2 neighbour | 199 | 445 / 1,021 / 2,078 / 2,892 | 0.667 | 407 |
| PRAD 20 cm host, keep SA03-03 at 7–32 | 200 | 522 / 1,231 / 2,208 / 2,910 | 0.868 | 419 |
| Loss of retention and interval floors | 200 | 584 / 1,391 / 2,309 / 2,922 | 1.048 | 433 |
| Add RF93-77 at ≤31 cm | 201 | 427 / 944 / 2,025 / 2,891 | 0.604 | 400 |
| Add RF93-77 at ≤61 cm | 201 | 441 / 993 / 2,057 / 2,894 | 0.644 | 403 |
| Add Fucino S6 at ≤1 cm | 201 | 190 / 271 / 1,353 / 2,830 | 0.123 | 371 |
| Add Fucino S6 at ≤2 cm | 201 | 235 / 387 / 1,567 / 2,847 | 0.207 | 377 |
| PRAD ≤11 cm and SA03-03 at 7–35 | 200 | 459 / 1,050 / 2,094 / 2,898 | 0.693 | 407 |
| PRAD ≤20 cm and SA03-03 at 7–37 | 200 | 522 / 1,233 / 2,209 / 2,910 | 0.869 | 419 |
| PRAD ≤7 cm and SA03-03 at 7–25 | 200 | 410 / 883 / 1,987 / 2,888 | 0.557 | 396 |

The combined sector spans 292.5° clockwise through 22.5°. Crossings follow the outermost intersection along each ray. The loss-of-retention fit uses maxima of 40 cm at PRAD, 74 cm at SA03-03, 150 cm at Drăgănești-Olt, 120 cm at Căciulătești, 20 cm at Lunca and 8 cm at Balta Albă Kurgan. It releases the indigenous floors at SA03-03 and Căciulătești. The strong profile transfer uses half the weakest full same-core control yield at PRAD and equal recovery at the literal SA03-03 bed contacts. The weaker profile transfer uses one tenth at both sites and includes the SA location discrepancy. [Bin-by-bin upper bounds](profile-bounds.csv) · [Source controls](visible-control-responses.csv) · [All contour levels and quadrature](reaches.csv) · [Quartile-map integrals and numerical status](volumes.csv)

## Geographic holdouts

Each training alternative is scored against the same 200 actual test events, using the principal four buffered geographic folds. Source-site qualifiers in the test set stay fixed. Scores and coverage below give each fold equal weight. The preceding edition's original folds are preserved with that fit. [Matched event predictions, training sizes and membership](geographic.csv) · [Native fit and validation](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-northern-bounds-200/report.json)

| Training observations | Mean negative log score ↓ | Coverage of nominal 95% point predictions |
|---|---:|---:|
| Principal, profile-calibrated | 2.351 | 66.8% |
| Preceding 195-reading edition | 2.309 | 68.0% |
| Loss of retention and interval floors | 2.260 | 68.6% |
| Omit all six reviewed bounds | 2.215 | 74.6% |

The revised input contracts the northern footprint. Geographic predictive coverage is 66.8%, and the omitted case scores better on the matched folds. All three native validation designs pass their numerical checks. The northern location remains conditional on preservation. [Per-site posterior predictions](sites.csv) · [Native test events](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-northern-bounds-200/heldout.csv.gz)

## Archive predictions

| Site and field reading | Median (cm) | Latent 95% interval (cm) |
|---|---:|---:|
| PRAD1-2, ≤10 cm | 9.31 | 1.61–35.2 |
| SA03-03, 7–32 cm | 19.82 | 9.73–40.1 |
| Căciulătești, 20–60 cm | 11.26 | 6.96–18.4 |
| Drăgănești-Olt, ≤75 cm | 10.64 | 6.61–17.3 |
| Lunca, ≤10 cm | 10.52 | 6.65–16.8 |
| Balta Albă Kurgan, ≤4 cm | 8.10 | 5.11–13.1 |
| RF93-77, dispersed | 11.87 | 2.85–36.8 |
| Fucino S6, mixed | 8.51 | 1.19–36.9 |
| Auel AU3, early-phase crystals | 0.19 | 0.00148–5.86 |
| Dehner DE3, early-phase crystals | 0.18 | 0.00145–5.8 |
| Central Baltic reference coordinate | 0.65 | 0.0302–5.95 |

The latent regional surface falls below Căciulătești’s preserved minimum and above the patch-horizon ceiling at Balta Albă Kurgan. Both discrepancies are material. The fitted likelihood allows local observation scatter. It does not force the field through each bound. The Fucino 1 and 2 cm stress fits show the leverage of assuming a thin local recognition limit for a minority population in a mixed magnetic peak. Missing glass-specific exposure and recovery prevent assigning that threshold to primary fallout. RF93-77’s profiles give a weaker geographic test because compression and erosion could invalidate either transferred yield. [Field observations and component-specific limitations](../../../data/audits/Campanian-Ignimbrite/northern-bounds/README.md)

## Replay

Run from the repository root. Each scenario writes separate parts. The collection step joins the tables only after all fits have completed.

~~~sh
for scenario in principal previous omit-adriatic omit-loess omit-all omit-anonymous-neighbour whole-host weaker RF-transfer RF-half-response Fucino-visible-control Fucino-weaker-control weak-profiles uncalibrated-profiles strong-profiles; do
  python -m benchmarks.wrapped_angular.northern_bounds fields --scenario "$scenario"
done
for scenario in principal previous omit-all weaker; do
  python -m benchmarks.wrapped_angular.northern_bounds folds --scenario "$scenario"
done
python -m benchmarks.wrapped_angular.northern_bounds collect
python -m benchmarks.wrapped_angular.northern_bounds verify
~~~

[Numerical shard index](shard-index.json) · [Source-traceable input](../../../data/eruptions/Campanian_Ignimbrite_northern_bounds.csv) · [Preceding release](https://github.com/siyulai21/tephra-fallout-isopachs/tree/20567e5ef342f4cc0ca82e82909f038589aecc70)
