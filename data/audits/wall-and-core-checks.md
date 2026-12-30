# Wall, soil and lake evidence across nine deposits

## Decisions before fitting

Compare the current section method with the same method on `094109b7`. Freeze the revised inputs and the tests below together. Reconstruct the previous training sets using the revised spatial blocks and distal split. Score shared, unchanged sections by mean absolute log error for measurements and distance outside the admissible limits in log space for bounds and intervals. Exclude PRY from paired targets because its meaning changed. Keep its published scores and all additions in the operational comparisons. Check coverage and unavailable predictions separately. Smaller error favours prediction. Source evidence governs inclusion even where a new site exposes an extrapolation failure.

Report mapped and extrapolated volume, supported joint fields and the largest outward reaches at 1, 2, 8 and 16 cm where present. Inspect the three map scales. Compare all alternatives on the same model settings without retuning.

* [Sōo](nishiharadan.md). For each of P3, Kikai, P11 and P14, remove both excavation clusters, retain only C2 and N2-1, then move NHD and NOK as blocks to the abstract fixes. Test loss at the P3, P14 and Kikai cuts using lower limits, and intact coverage for the Sueyoshi lenses. Test loss of the thick A8 record separately. The thin or missing phases cannot be reconstructed by splitting totals.
* [Ōruanui](taupo-oruanui/poukawa.md). Omit either or both, then treat the Te Aute log as a minimum. [Unit Y](taupo-232/deep-pits.md). Omit P0501 or substitute F0801 at the shared proxy, keeping the same 56 cm minimum.
* [Kurile Lake](kurile-lake-ko/README.md). Compare the earlier 14 cm point, withdrawal of PRY and a 14 cm ceiling. The latter allows dilution outside the silty interbed.
* [Mazama](Mazama/BLUES.md) and [Mount St Helens](mount-st-helens-1980/FOREST.md). Omit the soil ceiling, double it for possible loss and use the tighter 25.4 cm contact at Kidnapspring. Doubling tests sensitivity to erosion without estimating how much was lost.

## Results · 30 December 2026 UTC

**Kurile Lake has the largest volume change.** At Priyatnoye, two ash units total 10.5 cm. Including all of the intervening silty ash gives 14 cm. Replacing the former 14 cm point with that interval reduces the Single estimate by 8.37 km³. The fit still predicts only 1.42 cm there. Source attribution, focusing and extrapolation remain important uncertainties.

**Kikai accounts for most of the deterioration in distal prediction.** Nine excavated profiles improve local coverage but concentrate evidence within two small areas. Their leverage on the remote extrapolation is substantial even though the fitted volume changes by only 1.1%.

### Published estimates

The [frozen evidence](https://github.com/siyulai21/tephra-fallout-isopachs/commit/bc07b2c5c7e86474bb295f06e264c4018c59376a) adds 36 readings at 34 eruption sections and revises one reading at one section. Compare with [the prior edition](https://github.com/siyulai21/tephra-fallout-isopachs/commit/094109b776db23369dcef6a4d796c50bb41f095d). The [master survey](../all-observations.csv) grows from 9,964 to 9,989 rows. P0501 contributes three disjoint beds to one total. The nine Akahoya bands enter the whole-section fit as minima. The opening fall targeted by Kikai’s 189 survey records cannot be isolated at those cuts. [B-Tm](B-Tm/two-phase/search.md) retains one station for LV53-27 and its alias.

Volumes in bulk km³ include the distal tail. Joint sums supported layers and unassigned ash. The counts refer to sections. All seven previous Joint maps remain available.

| Deposit | Added / revised / removed | Single | Of which tail | Joint |
|---|---:|---:|---:|---:|
| [Satsuma](../../eruptions/sakurajima-satsuma/README.md) | 8 / 0 / 0 | 7.298664 → 7.071188 | 3.406117 → 3.262276 | 7.857004 → 7.656993 |
| [Bunmei](../../eruptions/sakurajima-bunmei/README.md) | 5 / 0 / 0 | 0.720515 → 0.688825 | 0.172783 → 0.167518 | – |
| [Sueyoshi](../../eruptions/sakurajima-p11/README.md) | 7 / 0 / 0 | 0.447662 → 0.460114 | 0.143975 → 0.149245 | – |
| [Kikai](../../eruptions/kikai-akahoya/README.md) | 9 / 0 / 0 | 134.237870 → 135.684402 | 34.904916 → 35.320790 | 164.739909 → 167.605625 |
| [Mazama](../../eruptions/mazama/README.md) | 1 / 0 / 0 | 148.431129 → 148.199550 | 34.467679 → 34.480714 | 143.549168 → 143.281964 |
| [St Helens](../../eruptions/mount-st-helens-1980/README.md) | 1 / 0 / 0 | 1.788321 → 1.788270 | 0.485863 → 0.485853 | 2.012570 → 2.012506 |
| [Kurile Lake](../../eruptions/kurile-lake-ko/README.md) | 0 / 1 / 0 | 104.167315 → 95.800222 | 17.558693 → 19.546333 | 87.648889 → 83.496417 |
| [Unit Y](../../eruptions/taupo-232/README.md) | 1 / 0 / 0 | 93.340888 → 90.028345 | 55.303242 → 52.868844 | 73.670388 → 73.301859 |
| [Ōruanui](../../eruptions/taupo-oruanui/README.md) | 2 / 0 / 0 | 238.697190 → 241.213084 | 106.607849 → 108.112112 | 205.591498 → 203.611214 |

### Holdouts

Published mean absolute log errors on measured sections use each edition’s own split. Lower is better. Membership can change, for example from 70 to 72 measured distal sites at Kikai. See the [Single](../../comparisons/principal-volumes.csv) and [Joint](../../comparisons/joint-scores.csv) tables for the full operational scores and denominators.

| Deposit | Single blocks | Single distal | Joint blocks | Joint distal |
|---|---:|---:|---:|---:|
| Satsuma | 0.860 → 0.886 | 1.234 → 1.254 | 0.489 → 0.568 | 0.959 → 0.933 |
| Bunmei | 1.557 → 1.520 | 0.574 → 0.525 | – | – |
| Sueyoshi | 0.455 → 0.462 | 0.542 → 0.545 | – | – |
| Kikai | 1.490 → 1.419 | 1.205 → 1.483 | 1.137 → 1.114 | 1.057 → 1.056 |
| Mazama | 0.882 → 0.884 | 0.754 → 0.755 | 1.095 → 1.098 | 0.732 → 0.732 |
| St Helens | 1.288 → 1.288 | 1.801 → 1.801 | 1.421 → 1.421 | 1.736 → 1.736 |
| Kurile Lake | 0.979 → 0.960 | 0.706 → 0.691 | 0.815 → 0.779 | 0.621 → 0.746 |
| Unit Y | 3.776 → 3.671 | 2.886 → 2.834 | 1.959 → 1.922 | 2.933 → 2.918 |
| Ōruanui | 1.695 → 1.671 | 3.734 → 3.764 | 1.353 → 1.350 | 1.688 → 1.733 |

**Matched development check.** Use `folds` on the revised register. Withhold every reading at those section IDs from each edition before reconstructing at the publication validation resolution (161 × 240). Keep only unchanged targets predicted in both runs. PRY and the new sections influence training only where outside that fold. Score the segmented predictions. Each cell gives the number of matching observations and the mean error before and after. These are development comparisons with spatially correlated records.

| Measured | Single blocks | Single distal | Joint blocks | Joint distal |
|---|---:|---:|---:|---:|
| Satsuma | 67 · 0.851 → 0.886 | 16 · 1.241 → 1.254 | 24 · 0.548 → 0.568 | 16 · 0.965 → 0.933 |
| Bunmei | 108 · 1.533 → 1.520 | 27 · 0.560 → 0.525 | – | – |
| Sueyoshi | 53 · 0.474 → 0.462 | 12 · 0.540 → 0.545 | – | – |
| Kikai | 120 · 1.413 → 1.419 | 72 · 1.214 → 1.483 | 120 · 1.103 → 1.114 | 72 · 1.071 → 1.056 |
| Mazama | 93 · 0.882 → 0.884 | 39 · 0.754 → 0.755 | 93 · 1.095 → 1.098 | 39 · 0.732 → 0.732 |
| St Helens | 218 · 1.288 → 1.288 | 65 · 1.801 → 1.801 | 167 · 1.421 → 1.421 | 65 · 1.736 → 1.736 |
| Kurile Lake | 65 · 0.953 → 0.960 | 21 · 0.706 → 0.691 | 37 · 0.760 → 0.779 | 21 · 0.621 → 0.746 |
| Unit Y | 16 · 3.751 → 3.671 | 16 · 2.834 → 2.834 | 16 · 1.951 → 1.922 | 16 · 2.918 → 2.918 |
| Ōruanui | 44 · 1.695 → 1.692 | 18 · 3.726 → 3.764 | 44 · 1.353 → 1.355 | 18 · 1.687 → 1.733 |

Pooled by target, each section carries equal weight within a design. Minima, ranges and ceilings incur only the log distance beyond the admissible set.

| Target | Single blocks | Single distal | Joint blocks | Joint distal |
|---|---:|---:|---:|---:|
| Measured | 784 · 1.2456 → 1.2459 | 286 · 1.4078 → 1.4744 | 501 · 1.2048 → 1.2095 | 247 · 1.3117 → 1.3195 |
| Minimum | 806 · 0.2199 → 0.2279 | 48 · 0.7428 → 0.7526 | 748 · 0.0963 → 0.0965 | 46 · 0.4410 → 0.4357 |
| Range | 133 · 0.7966 → 0.7926 | 44 · 0.7504 → 0.7456 | 100 · 0.8727 → 0.8724 | 38 · 0.8686 → 0.8616 |
| Upper | 257 · 0.1279 → 0.1267 | 123 · 0.1339 → 0.1310 | 249 · 0.1191 → 0.1192 | 118 · 0.1260 → 0.1276 |

Single scores cover all eligible sections. Another 16 Kikai, one Mazama, seven Unit Y and two Ōruanui sections lack usable whole-section bounds. In Joint block validation the model covers only 24/67 measured sections at Satsuma, 167/218 at St Helens and 37/65 at Kurile Lake. The latter also loses all eight block minima. Direct package prediction can fail even where the section is supported. No package scores are available in the Satsuma, Kurile Lake or St Helens block tests, and Ōruanui covers only 48/110 measured packages there. The published tables retain these gaps. Never interpret a missing score as zero loss.

**Exploratory Kikai check.** Of the 72 common distal measurements, 56 have higher Single error. The largest increase is at Philippine Sea core KH76-2-7 (137.35° E, 29.39667° N). Its reported thickness is 12 cm. With all distal sites withheld, the prediction drops from 0.164 to 0.062 cm. That core contributes 0.972 of 19.305 added absolute log-error units. The full-data fit gives 3.76 cm. The number of underpredictions rises from 55 to 61. Repeating this fixed distal test with one cut per excavation gives 1.188 mean error, compared with 1.214 without the new cuts and 1.483 with all nine. Moving the groups to the abstract positions gives 1.483 and using only their lower endpoints gives 1.373. This points to sensitivity to the number and selection of local profiles. Independent offshore sections are still needed. Retain the distinct observations and their local uncertainty. No model settings or inputs were selected on these results.

### Reading the maps

The [Atlas](../../docs/index.html) check covered full, regional and near-vent views with and without sites, the nine Single fields and seven Joint totals. Relief and coastlines use the existing vents. Inspect close walls through site search because their symbols overlap at regional scales. The legend can obscure the western side of the tight Japanese fields. All 121 displayed median contours close around their vents after joining matching Ōruanui date-line endpoints. Enclosure counts below use the publisher’s unsimplified field.

* **Sōo.** The islands provide little control over the southern end of the Satsuma deposit. The Single 8 cm line encloses 117/120 sections but A8 has only 20.74 cm modeled against 46–54 cm in the wall. Its block error is 0.922. The Bunmei 4 cm and Sueyoshi 8 cm outlines enclose 131/138 and 70/72. Their eastward lobes depend on many nearby sections. Collapsing Sōo to two cuts changes all three estimates more than shifting the coordinate proxies. At Kikai the 2 cm Single reaches east over the Pacific and encloses 364/390. The Joint extends farther east, enclosing 361/390.
* **Cascadia.** Mazama’s northeast 1 cm line covers 447/461. The 20.3 cm fit at Kidnapspring is below the conditional 30.48 cm ceiling. St Helens predicts 3.12 cm at Elkprairie against a 58.42 cm ceiling on the May deposit from the whole 1980 cover. This weak constraint leaves the narrow eastward field nearly unchanged. Even the 0.5 cm lines enclose just 256/352 Single and 261/352 Joint. The 8 cm Single ring contracts to about 5 km despite thicker observations farther east.
* **Kurile Lake.** Northwesterly reach at 8 cm falls from 563 to 439 km. Only the outer 0.5 cm line encloses as many as 83/85 Single sites. The interval at PRY concerns preserved ash, conditional on retention and limited redistribution. The block error there is 2.358. Treating the full package as a ceiling or dropping the core materially changes the result. Most of the published volume drop occurs inside the tail anchor. The tail itself grows.
* **Taupō.** At P0501 the 17.72 cm fit misses the 56 cm minimum. Block and distal errors there are 1.520 and 2.181. The alternate pasture pit preserves the same total, keeping Single unchanged while shifting Joint by 3.52 km³. The Single 8 cm and Joint 16 cm outlines each enclose 298/314. The eastward offshore extrapolation warrants caution, with 59% of Single volume in the tail. For Ōruanui the fits at Te Aute and D3 are 33.49 and 34.93 cm. The latter satisfies a minimum and supplies no upper bound. Both maps close far southeast across poorly constrained ocean. The 2 cm outlines enclose 82/83 and 77/83, with Single reaching about 450 km farther than Joint.

### Sensitivity calculations

These 31 alternatives are local checks. Each uses the same reconstruction settings and affected register with only the indicated edit. The two-cut test retains C2 and 2-1. The position test translates each trench group as a unit. The Sōo minima test replaces each new range with its lower endpoint and allows loss. The pasture test substitutes the three F0801 beds at the shared position. None is counted again in the catalogue.

Reaches are the largest outward crossing among model rays in equal-area radial km, including extrapolation below the displayed floor. A dash in the reach column indicates no crossing. Revised values come from the packed Atlas prediction grids, reversing the stored differences and applying the published area transformation. Checking this decoding against the unrounded prior reconstructions gave differences of at most 0.26 km. The alternatives use the unrounded grids. Small differences should be read accordingly.

| Deposit | Input | Single km³ | Tail km³ | Joint km³ | Reach at 1 / 2 / 8 / 16 cm (km) |
|---|---|---:|---:|---:|---:|
| Satsuma | Revised | 7.07119 | 3.26228 | 7.65699 | 322.6 / 251.4 / 133.9 / 77.3 |
| Satsuma | Omit new sections | 7.29866 | 3.40612 | 7.85700 | 333.4 / 259.4 / 137.7 / 78.6 |
| Satsuma | Two cuts | 7.23748 | 3.36754 | 7.80955 | 330.6 / 257.4 / 136.8 / 78.3 |
| Satsuma | Abstract fixes | 7.07039 | 3.26179 | 7.65776 | 322.7 / 251.4 / 133.9 / 77.3 |
| Satsuma | Minima | 6.95566 | 3.19873 | 7.61484 | 318.8 / 248.1 / 131.6 / 75.9 |
| Satsuma | Omit A8 | 7.11834 | 3.29100 | 7.69994 | 324.9 / 253.1 / 134.8 / 77.6 |
| Bunmei | Revised | 0.68882 | 0.16752 | – | 103.6 / 84.9 / 42.7 / 29.3 |
| Bunmei | Omit new sections | 0.72051 | 0.17278 | – | 110.5 / 89.4 / 43.8 / 29.7 |
| Bunmei | Two cuts | 0.71542 | 0.17089 | – | 109.4 / 88.6 / 43.4 / 29.5 |
| Bunmei | Abstract fixes | 0.68772 | 0.16684 | – | 103.4 / 84.7 / 42.7 / 29.3 |
| Bunmei | Minima | 0.72420 | 0.17490 | – | 113.4 / 91.6 / 44.7 / 30.1 |
| Sueyoshi | Revised | 0.46011 | 0.14924 | – | 104.0 / 84.4 / 53.9 / 39.5 |
| Sueyoshi | Omit new sections | 0.44766 | 0.14398 | – | 99.6 / 80.8 / 51.5 / 37.7 |
| Sueyoshi | Two cuts | 0.44817 | 0.14437 | – | 99.8 / 80.9 / 51.6 / 37.7 |
| Sueyoshi | Abstract fixes | 0.45987 | 0.14908 | – | 104.0 / 84.3 / 53.9 / 39.5 |
| Sueyoshi | Complete lenses | 0.44864 | 0.14490 | – | 100.2 / 81.2 / 51.8 / 37.8 |
| Kikai | Revised | 135.68440 | 35.32079 | 167.60563 | 1177.0 / 923.0 / 509.0 / 324.5 |
| Kikai | Omit new sections | 134.23787 | 34.90492 | 164.73991 | 1176.7 / 923.0 / 509.1 / 322.5 |
| Kikai | Two cuts | 134.81893 | 35.06111 | 165.00427 | 1177.0 / 923.1 / 509.2 / 323.4 |
| Kikai | Abstract fixes | 135.67490 | 35.31878 | 167.60136 | 1176.9 / 922.9 / 509.1 / 324.5 |
| Kikai | Minima | 136.75426 | 35.55093 | 165.56871 | 1177.7 / 923.3 / 509.4 / 326.7 |
| Mazama | Revised | 148.19955 | 34.48071 | 143.28196 | 1888.4 / 1412.6 / 688.8 / 355.9 |
| Mazama | Omit new sections | 148.43113 | 34.46768 | 143.54917 | 1889.1 / 1412.7 / 690.3 / 363.1 |
| Mazama | Double ceiling | 148.36932 | 34.47108 | 143.47832 | 1888.9 / 1412.7 / 689.9 / 361.3 |
| Mazama | Shallow contact | 148.13335 | 34.48522 | 143.20390 | 1888.2 / 1412.7 / 688.3 / 353.7 |
| St Helens | Revised | 1.78827 | 0.48585 | 2.01251 | 431.3 / 343.7 / 4.6 / – |
| St Helens | Omit new sections | 1.78832 | 0.48586 | 2.01257 | 431.3 / 343.7 / 4.6 / – |
| St Helens | Double ceiling | 1.78831 | 0.48587 | 2.01257 | 431.3 / 343.7 / 4.6 / – |
| Kurile Lake | Revised | 95.80022 | 19.54633 | 83.49642 | 1324.2 / 1029.1 / 439.0 / 228.8 |
| Kurile Lake | Omit PRY | 107.03102 | 16.46444 | 91.36896 | 1449.6 / 1185.5 / 626.9 / 347.6 |
| Kurile Lake | Ceiling | 108.67066 | 16.52341 | 91.41329 | 1454.7 / 1190.9 / 633.8 / 354.0 |
| Kurile Lake | Point | 104.16732 | 17.55869 | 87.64889 | 1403.9 / 1132.4 / 563.2 / 304.7 |
| Unit Y | Revised | 90.02835 | 52.86884 | 73.30186 | 1661.0 / 1168.2 / 340.0 / 157.3 |
| Unit Y | Omit new sections | 93.34089 | 55.30324 | 73.67039 | 1698.4 / 1188.9 / 340.3 / 146.0 |
| Unit Y | Pasture | 90.02835 | 52.86884 | 69.77729 | 1661.2 / 1168.0 / 339.9 / 157.3 |
| Ōruanui | Revised | 241.21308 | 108.11211 | 203.61121 | 2077.7 / 1671.6 / 662.1 / 423.7 |
| Ōruanui | Omit new sections | 238.69719 | 106.60785 | 205.59150 | 2063.8 / 1659.5 / 660.5 / 422.6 |
| Ōruanui | Omit D3 | 238.94739 | 106.95679 | 203.58108 | 2067.4 / 1662.7 / 659.9 / 422.4 |
| Ōruanui | Omit Te Aute | 237.88663 | 106.07786 | 205.62586 | 2061.2 / 1657.8 / 659.5 / 422.0 |
| Ōruanui | Te Aute minimum | 237.91057 | 104.76753 | 206.05273 | 2057.4 / 1656.0 / 660.5 / 422.3 |

Source replay verified the new evidence and registered input hashes. The three older external supplements (Araya S1 and Nishihara S1–S2) were unavailable locally for a fresh byte comparison. Atlas downloads matched the 9,989 master records and the nine revised phase ledgers, including the 25 added survey citations and PRY interval.
