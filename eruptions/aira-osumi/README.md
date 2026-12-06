# Aira caldera-forming eruption

**Eruption age** ca. 30 ka · **Mapped fallout** Ōsumi Plinian pumice fall. [Dating reference](https://doi.org/10.1029/2019GC008874)

The opening fall of Aira’s VEI 7 eruption left at least 40 m of pumice at two outcrops in southern Kyushu. At Eguchihama on the opposite coast the bed is 2 cm thick. This reconstruction follows the opening fall from the inferred vent near present Sakurajima. The later Aira-Tn ash and the eruption’s pyroclastic flows are separate deposits. [GSJ magnitude classification, Table 7](https://www.gsj.jp/data/ASIA/PDF/GSJ_MAP_ASIA-E_HZD02_2016_D.pdf#page=7) · [Field and map audit](../../data/audits/aira-osumi/README.md)

## Principal thickness dataset

| Accepted sites | Thicknesses | Reported minima | Upper bounds | Ranges |
|---:|---:|---:|---:|---:|
| 139 | 125 | 14 | 0 | 0 |

Of 211 reviewed records, 139 supply site-level quantities. The second review adds twelve Kagoshima museum sections, twelve sums of fallout layers between Tarumizu currents, and two historical Shibushi localities. The Enokizaki excavation supplies a minimum of 10 m. Three other located archive records have predictions only. [Reported CSV](../../data/eruptions/Aira_Osumi.csv) · [Fitting CSV](../../data/eruptions/Aira_Osumi_fit.csv) · [Field audit](../../data/audits/aira-osumi/README.md) · [Observation maps and site index](observations/README.md)

## Volumes and geographic prediction

| Whole-Earth median map | Q25–Q75 map integrals | Conditional 95% volume interval |
|---:|---:|---:|
| **32.0 km³** | 24.9–44.7 km³ | 23.8–128 km³ |

The quartile maps and median integrate over Earth. The conditional interval uses coherent draws of bulk pumice-fall volume. Geographic holdouts give a measured-bed negative log score of 1.131 and 92.8% coverage of nominal 95% intervals. The 14 field minima have a one-sided negative log score of 1.075. [Wrapped reconstruction](results/wrapped-angular-covariance/README.md) · [Held-out observations](results/wrapped-angular-covariance/heldout.csv.gz) · [Fit diagnostics](results/wrapped-angular-covariance/report.json)

## Isopachs at three scales

![Ōsumi pumice fall at full-deposit, proximal and intermediate scales](results/wrapped-angular-covariance/deposit.png)

The outer 16 cm contour encloses 128 of 139 observations (92.1%). The 512 cm contour encloses the vent and 34 observations in one footprint. The southeast lobe continues beyond the onshore exposures. Only four sites sample the west and northwest sectors combined. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Coverage](../../data/audits/aira-osumi/coverage.csv)

## Thickness–√area extrapolations

![Thickness versus square root of area for the Ōsumi fall, including extrapolation to the area of Earth](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 32.0 |
| Multi-segment exponential | 26.5 |
| Power law | 314 |
| Weibull | 25.1 |

The three extrapolations use 17 contour ranks. The power law assigns 294 km³ beyond its outer fitted rank and diverges on an infinite plane. GSJ reports an earlier field estimate of 98 km³ for Ōsumi fallout. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volumes and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [GSJ field estimate](https://gbank.gsj.jp/volcano/lvi/aira/)

## Sensitivity to field decisions

Removing all 26 additions reproduces the previous 52.0 km³ median-map integral. Omitting only the twelve Tarumizu sums gives 35.8 km³. The two 40 m minima together move the estimate from 29.8 to 32.0 km³. [Evidence refits](../../data/audits/aira-osumi/wrapped-sensitivity.csv) · [Second field review](../../data/audits/aira-osumi/second-review.md) · [Archive-site predictions](results/wrapped-angular-covariance/archive-probes.json)
