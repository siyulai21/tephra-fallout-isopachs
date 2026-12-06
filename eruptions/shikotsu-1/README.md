# Shikotsu caldera-forming eruption

**Eruption age** ca. 45–46 ka · **Mapped fallout** Spfa-1 pumice and ash fallout. [Dating reference](https://doi.org/10.1186/s40623-025-02255-0)

Shikotsu’s VEI 7 eruption left metres of pumice in eastern Hokkaido and identifiable ash beds more than 1,000 km away in the Pacific. The deposit mapped here includes pumice and ash assigned to Spfa-1, including three thin Sea of Japan beds whose authors propose a co-ignimbrite origin. [GSJ magnitude classification, Table 7](https://www.gsj.jp/data/ASIA/PDF/GSJ_MAP_ASIA-E_HZD02_2016_D.pdf#page=7) · [Source and core audit](../../data/audits/shikotsu-1/README.md)

## Principal thickness dataset

| Accepted sites | Thicknesses | Reported minima | Upper bounds | Ranges |
|---:|---:|---:|---:|---:|
| 286 | 237 | 39 | 3 | 7 |

Of 389 reviewed records, 286 supply site-level quantities. Gai et al.’s NW Pacific NP02 core has a 7 cm Spfa-1 bed at 220–227 cm below seafloor. The review adds 57 mapped field stations and four individual land logs. At ODP 1150A and off Shakotan, conditional upper bounds capture disturbance or possible river input. Fifteen additional located records have archive predictions only. [Reported CSV](../../data/eruptions/Shikotsu_1.csv) · [Fitting CSV](../../data/eruptions/Shikotsu_1_fit.csv) · [Source audit](../../data/audits/shikotsu-1/README.md) · [Observation maps and site index](observations/README.md)

## Volumes and geographic prediction

| Whole-Earth median map | Q25–Q75 map integrals | Conditional 95% volume interval |
|---:|---:|---:|
| **238 km³** | 154–385 km³ | 139–808 km³ |

The pointwise quartile and median thicknesses each integrate over Earth. The conditional interval uses coherent bulk-fallout volume draws. Geographic holdouts give a measured-bed negative log score of 1.249 and 95.7% coverage of nominal 95% intervals. The 39 field minima have a separate one-sided negative log score of 1.727. [Wrapped reconstruction](results/wrapped-angular-covariance/README.md) · [Held-out observations](results/wrapped-angular-covariance/heldout.csv.gz) · [Fit diagnostics](results/wrapped-angular-covariance/report.json)

## Isopachs at three scales

![Spfa-1 fallout at full-deposit, proximal and intermediate scales](results/wrapped-angular-covariance/deposit.png)

The 8 cm contour encloses 273 of 286 observations (95.5%). The 256 cm contour encloses the vent and 28 observations in one connected footprint. The northeast and east sectors contain 241 sites. One site lies west and one northwest. Offshore thickness between the Pacific cores still depends on continuation. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/shikotsu-1/coverage.csv)

## Thickness–√area extrapolations

![Spfa-1 thickness versus square root of area with the three extrapolations to the area of Earth](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 238 |
| Multi-segment exponential | 180 |
| Power law | 1,937 |
| Weibull | 1,937 |

The three extrapolations share 24 contour ranks. The Weibull scale is unidentified and the fit follows the power-law limit. Each assigns 1,842 km³ beyond the outer fitted rank and diverges on the infinite plane. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Yamamoto’s dispersal simulations estimated 200–240 km³ of bulk fall deposit from the field thicknesses and grain sizes, using a bulk density of 500 kg/m³. That published range gives an independent method comparison with the 238 km³ wrapped estimate. [GSJ Open-File 632, Table 3.9 and discussion](https://www.gsj.jp/data/openfile/no0632/gsj_openfile_632.pdf)

## Sensitivity to field decisions

Withholding NP02 alone raises the median-map integral from 238 to 261 km³. Withholding all four far-Pacific cores gives 95.2 km³. Omitting the 57 Yamagata map additions gives 271 km³, and removing all 64 new observations recovers 324 km³. [NP02 core study](https://doi.org/10.1029/2021JB022068) · [Evidence refits](../../data/audits/shikotsu-1/wrapped-sensitivity.csv) · [Archive-site predictions](results/wrapped-angular-covariance/archive-probes.json)
