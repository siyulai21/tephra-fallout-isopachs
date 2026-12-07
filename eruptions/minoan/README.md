# Minoan eruption of Santorini (Thera)

**Eruption age** 17th–16th century BCE · **Mapped fallout** Plinian and co-ignimbrite airfall. [Dating reference](https://doi.org/10.1371/journal.pone.0274835)

The principal dataset includes the measured pumice-fall sections on Santorini and Therasia, marine ash beds, lake cores and archaeological deposits. The model estimates their combined fallout. Some sites preserve only the Plinian component. Recovered phase thickness at those sites sets a reported minimum on the combined deposit. [Field and core audit](../../data/audits/Minoan/occurrence-review/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 168 | 89 | 63 | 4 | 12 |

[Reported CSV](../../data/inputs/minoan-occurrence-review-reported.csv) · [Fitting CSV](../../data/inputs/minoan-occurrence-review-fitting.csv) · [249 locality decisions](../../data/audits/Minoan/occurrence-review/localities.csv) · [Observation atlas and site index](observations/README.md)

Of the 48 sites in Bond and Sparks’ Figure 1b, 46 enter the fit. Two deposits thickened by downslope movement remain documented as phase-specific accumulations. At Akrotiri the fall has a 120 cm minimum with local thickening against walls. At Megalochori about 250 cm of basal fall lies beneath about 7 m of later deposits. [Numbered original map and close-ups](../../data/audits/Minoan/occurrence-review/bond-1976/README.md) · [Santorini and Therasia observation map](observations/near-vent.png)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **31.3** | 24.3–42 | 25.2–68.3 | 2.195 | 78.2% |

The pointwise thickness quartiles are integrated over the same Earth domain as the median. The conditional 95% interval uses coherent whole-deposit draws. Geographic coverage is the average across four held-out regions for point observations, including fitted minima. Two folds cover only 54% and 65% of their point values at nominal 95%. The preceding 101-observation fit had 94.0% coverage on its own folds. The wider site inventory exposes substantial regional prediction error. [Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz)

## Isopachs at three scales

![Combined Minoan fallout at full-deposit, proximal and intermediate scales](results/wrapped-angular-covariance/deposit.png)

The 2 cm outer isopach encloses 154 of 168 modeled records. The 64 cm innermost level encloses the vent and 34 modeled records in one connected footprint. The proximal panel extends 15 km from the vent in each direction and shows the full Santorini caldera, Therasia and the Kameni islands. Circles show point thicknesses, downward triangles show upper limits and squares show ranges. [Median thickness grid](results/wrapped-angular-covariance/median-grid.npz) · [Map and volume record](results/wrapped-angular-covariance/deposit.json)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 31.3 |
| Multi-segment exponential | 28.3 |
| Power law | 967 |
| Weibull | 28.3 |

The three continuations use 24 shared contour ranks selected using majority coverage of contour perimeter. The finite-Earth power law assigns 945 km³ beyond the outer anchor. Its infinite-plane tail diverges. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Selection and integration rules](../../docs/methods/wrapped-volume.md)

![Thickness against square root of area with fitted laws and extrapolations](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

Withholding Bond and Sparks’ 46 accepted sites changes the median at the independent Phira quarry location from 105 to 109 cm and the whole-Earth median integral from 31.31 to 30.95 km³. Omitting 21 qualified records across the footprint lowers it to 26.96 km³. [All six fits and named site predictions](../../comparisons/wrapped-angular-covariance/minoan-occurrences/README.md) · [Site predictions](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz)

The separate [precursor register](../../data/audits/Minoan/occurrence-review/precursor/README.md) covers four early pulses, including reported thickness classes, non-detections and overlapping quarry sections. The archive retains marine gravity-current units, archaeological or wave-transported pumice, unbounded shard occurrences and surveyed negative reports. The 81 archive entries have model predictions at their recorded positions. [Archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Previous 101-site release and maps](https://github.com/siyulai21/tephra-fallout-isopachs/tree/b36654ef2b57606e706f572c291f545ba75ade28/eruptions/minoan)
