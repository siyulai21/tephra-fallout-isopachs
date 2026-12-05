# Minoan eruption of Santorini (Thera)

**Eruption age** 17th–16th century BCE · **Mapped fallout** Plinian and co-ignimbrite airfall. [Dating reference](https://doi.org/10.1371/journal.pone.0274835)

The principal dataset includes the measured pumice-fall sections on Santorini and Therasia, marine ash beds, lake cores and archaeological deposits. The model estimates their combined fallout. Some sites preserve only the Plinian component. Recovered phase thickness at those sites sets a reported minimum on the combined deposit. [Field and core audit](../../data/audits/Minoan/occurrence-review/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 168 | 89 | 63 | 4 | 12 |

[Reported thicknesses and bounds](../../data/eruptions/Minoan_occurrence_review.csv) · [Fitting CSV](../../data/eruptions/Minoan_occurrence_review_fit.csv) · [249 locality decisions](../../data/audits/Minoan/occurrence-review/localities.csv) · [Observation maps and site index](observations/README.md)

Of the 48 sites in Bond and Sparks’ Figure 1b, 46 enter the fit. Two deposits thickened by downslope movement remain documented as phase-specific accumulations. At Akrotiri the fall has a 120 cm minimum with local thickening against walls. At Megalochori about 250 cm of basal fall lies beneath about 7 m of later deposits. [Numbered original map and close-ups](../../data/audits/Minoan/occurrence-review/bond-1976/README.md) · [Santorini and Therasia observation map](observations/near-vent.png)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **31.4** | 24.3–42.0 | 23.4–59.1 | 2.190 | 78.2% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional 95% interval uses coherent whole-deposit draws. Geographic coverage is the average across four held-out regions for point observations, including fitted minima. Two folds cover only 54% and 65% of their point values at nominal 95%. The preceding 101-observation fit had 94.0% coverage on its own folds. The wider site inventory exposes substantial regional prediction error. [Case volume table](results/principal-volumes.csv) · [Fit and fold diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Combined Minoan fallout at full-deposit, proximal and intermediate scales](results/wrapped-angular-covariance/deposit.png)

The 1 cm contour contains 160 of 168 accepted observations. The default proximal panel shows 28 sites within 5 km on either axis. The [Santorini and Therasia atlas](observations/near-vent.png) shows all 49 local records together. Circles show points, including the 63 reported minima fitted at their thresholds. Downward triangles mark upper limits and squares mark intervals. The whole-Earth integral includes the thinner deposit beyond this outline. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map recipe and contour support](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 31.4 |
| Multi-segment exponential | 28.5 |
| Power law | 315 |
| Weibull | 26.0 |

The three extrapolations use the same contour band with majority survey coverage. The power-law tail accounts for its much larger estimate. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fitted laws and tail volumes](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Thickness against square root of area with fitted laws and extrapolations](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

Withholding Bond and Sparks’ 46 accepted sites changes the median at the independent Phira quarry location from 574 to 329 cm. The whole-Earth median integral changes by less than 0.1 km³. Omitting 21 qualified records across the footprint lowers it to 27.0 km³. These tests distinguish sensitivity of individual isopachs from sensitivity of the integrated volume. [All six fits and named site predictions](../../comparisons/wrapped-angular-covariance/minoan-occurrences/README.md) · [Accepted site fits](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support](results/wrapped-angular-covariance/support.json.gz)

The separate [precursor register](../../data/audits/Minoan/occurrence-review/precursor/README.md) covers four early pulses, including reported thickness classes, non-detections and overlapping quarry sections. The archive retains marine gravity-current units, archaeological or wave-transported pumice, unbounded shard occurrences and surveyed negative reports. The 81 archive entries have model predictions at their recorded positions. [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Previous 101-site release and maps](https://github.com/siyulai21/tephra-fallout-isopachs/tree/b36654ef2b57606e706f572c291f545ba75ade28/eruptions/minoan)
