# Aira caldera-forming eruption

**Eruption age** ca. 30 ka · **Mapped fallout** Ōsumi Plinian pumice fall. [Dating reference](https://doi.org/10.1029/2019GC008874)

The opening fall of Aira’s VEI 7 eruption left at least 40 m of pumice at two outcrops in southern Kyushu. At Eguchihama on the opposite coast the bed is 2 cm thick. This reconstruction follows the opening fall from the inferred vent near present Sakurajima. The later Aira-Tn ash and the eruption’s pyroclastic flows are separate deposits. [GSJ magnitude classification, Table 7](https://www.gsj.jp/data/ASIA/PDF/GSJ_MAP_ASIA-E_HZD02_2016_D.pdf#page=7) · [Field and map audit](../../data/audits/aira-osumi/README.md)

## Principal thickness dataset

| Accepted sites | Thicknesses | Reported minima | Upper bounds | Ranges |
|---:|---:|---:|---:|---:|
| 178 | 136 | 17 | 23 | 2 |

The 499 source entries include a phase-resolved 2 cm bed at Uwa, a 5 mm lens in Wakasa Bay, basal opening glass in Lake Suigetsu, and a provisional 3–5 mm bed at Hikone. The lens and lake package supply conditional upper bounds. A separate 10.25 m core through the buried Kasanohara pumice supplies both contacts. Four additional archive records have predictions only. [Field interpretations and source sections](../../data/audits/aira-osumi/distal-review.md) · [Reported CSV](../../data/eruptions/Aira_Osumi.csv) · [Fitting CSV](../../data/eruptions/Aira_Osumi_fit.csv) · [Field audit](../../data/audits/aira-osumi/README.md) · [Observation maps and site index](observations/README.md)

## Volumes and geographic prediction

| Whole-Earth median map | Q25–Q75 map integrals | Conditional 95% volume interval |
|---:|---:|---:|
| **30.6 km³** | 24.7–40.3 km³ | 25.7–74.0 km³ |

The quartile maps and median integrate over Earth. The conditional interval uses coherent draws of bulk pumice-fall volume. Geographic holdouts give a measured-bed negative log score of 1.177 and 91.7% coverage of nominal 95% intervals. The 17 field minima have a one-sided negative log score of 0.674. [Wrapped reconstruction](results/wrapped-angular-covariance/README.md) · [Held-out observations](results/wrapped-angular-covariance/heldout.csv.gz) · [Fit diagnostics](results/wrapped-angular-covariance/report.json)

## Isopachs at three scales

![Ōsumi pumice fall at full-deposit, proximal and intermediate scales](results/wrapped-angular-covariance/deposit.png)

The 4 cm contour encloses 162 of 178 observations (91.0%). The 128 cm contour encloses the vent and 89 observations in one footprint. The thinner distal beds extend through Shikoku to Honshu. Their positions and field readings are visible in the observation atlas even outside the 4 cm contour. Only five sites sample the west and northwest sectors combined. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Coverage](../../data/audits/aira-osumi/coverage.csv)

## Thickness–√area extrapolations

![Thickness versus square root of area for the Ōsumi fall, including extrapolation to the area of Earth](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 30.6 |
| Multi-segment exponential | 25.1 |
| Power law | 51.9 |
| Weibull | 24.5 |

The three extrapolations use 27 contour ranks. The power law assigns 29.6 km³ beyond its outer fitted rank and diverges on an infinite plane. GSJ reports an earlier field estimate of 98 km³ for Ōsumi fallout. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volumes and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [GSJ field estimate](https://gbank.gsj.jp/volcano/lvi/aira/)

## Sensitivity to field decisions

Omitting the tentative Hikone correlation gives 28.8 km³. Omitting the Uwa, Wakasa, SG06 and Hikone observations together gives 29.1 km³. Removing all four Nagaoka regional readings gives 31.7 km³. Omitting the 15 Kasanohara contact ceilings gives 31.0 km³. Omitting both historical Uchinoura roadcut proxies gives 31.3 km³. [Evidence refits and local predictions](../../data/audits/aira-osumi/wrapped-sensitivity.csv) · [Field audit](../../data/audits/aira-osumi/distal-review.md) · [Archive-site predictions](results/wrapped-angular-covariance/archive-probes.json)
