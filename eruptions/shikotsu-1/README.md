# Shikotsu caldera-forming eruption

**Eruption age** ca. 45–46 ka · **Mapped fallout** Spfa-1 pumice and ash fallout. [Dating reference](https://doi.org/10.1186/s40623-025-02255-0)

Shikotsu’s VEI 7 eruption left metres of pumice in eastern Hokkaido and identifiable ash beds more than 1,000 km away in the Pacific. The deposit mapped here includes pumice and ash assigned to Spfa-1, including three thin Sea of Japan beds whose authors propose a co-ignimbrite origin. [GSJ magnitude classification, Table 7](https://www.gsj.jp/data/ASIA/PDF/GSJ_MAP_ASIA-E_HZD02_2016_D.pdf#page=7) · [Source and core audit](../../data/audits/shikotsu-1/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 292 | 238 | 41 | 5 | 8 |

The 398 source records include Gai et al.'s 7 cm NW Pacific NP02 bed at 220–227 cm below seafloor. The excavation and field-guide review recovers 10–40 cm at Kagawa, ≥2 m at Hamaatsuma, a 35 cm distal terrace bed at Shin-Yoshino and conditional ceilings from two scaled field-guide logs. Component thicknesses strengthen the Misawa and Opoppu minima. The seven Yamagata map corrections add two independently fitted sites and revise one fitted thickness. Thirteen further located records have archive predictions only. [Corrected map readings](../../data/audits/shikotsu-1/yamagata-review.md) · [Excavation and field-guide audit](../../data/audits/shikotsu-1/distal-review.md) · [Reported CSV](../../data/inputs/shikotsu-1-field-review-reported.csv) · [Fitting CSV](../../data/inputs/shikotsu-1-field-review-fitting.csv) · [Field audit](../../data/audits/shikotsu-1/README.md) · [Observation atlas and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | [Mean 95% coverage across blocks (points)](../../comparisons/coverage.md) |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **238** | 154–385 | 140–849 | 1.266 | 95.0% |

The pointwise quartile and median thicknesses each integrate over Earth. The conditional interval uses coherent bulk-fallout volume draws. The table scores held-out point events, including fitted minima. Scored separately, the measured beds give a negative log score of 1.269 and 95.8% coverage of nominal 95% intervals. The 41 field minima have a separate one-sided negative log score of 1.772. [Volume and validation table](results/principal-volumes.csv) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Fit diagnostics](results/wrapped-angular-covariance/report.json)

## Isopachs at three scales

![Spfa-1 fallout at full-deposit, proximal and intermediate scales](results/wrapped-angular-covariance/deposit.png)

The 8 cm contour encloses 279 of 292 observations (95.5%). The 256 cm contour encloses the vent and 29 observations in one connected footprint. The northeast and east sectors contain 246 sites. One site lies west and one northwest. Offshore thickness between the Pacific cores still depends on continuation. [Median thickness grid](results/wrapped-angular-covariance/median-grid.npz) · [Contour support audit](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/shikotsu-1/coverage.csv)

## Thickness–√area extrapolations

![Spfa-1 thickness versus square root of area with the three extrapolations to the area of Earth](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 238 |
| Multi-segment exponential | 181 |
| Power law | 1,961 |
| Weibull | 1,961 |

The three extrapolations share 24 contour ranks. The Weibull scale is unidentified and the fit follows the power-law limit. Each assigns 1,866 km³ beyond the outer fitted rank and diverges on the infinite plane. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Yamamoto’s dispersal simulations estimated 200–240 km³ of bulk fall deposit from the field thicknesses and grain sizes, using a bulk density of 500 kg/m³. That published range gives an independent method comparison with the 238 km³ wrapped estimate. [GSJ Open-File 632, Table 3.9 and discussion](https://www.gsj.jp/data/openfile/no0632/gsj_openfile_632.pdf)

## Sensitivity to field decisions

The principal median map integrates to 237.6 km³. Withholding NP02 alone gives 261.8 km³, while dropping NP02 and the three far-Pacific Mirai stations together gives 96.0 km³. Omitting all 59 Yamagata map additions gives 269.1 km³. Removing both field-guide ceilings gives 237.3 km³. Substituting the newly identified 35 cm map point for the nearby GSJ reading gives 237.7 km³. The sensitivity table includes predictions at all seven reviewed map positions. [NP02 core study](https://doi.org/10.1029/2021JB022068) · [Evidence refits](../../data/audits/shikotsu-1/wrapped-sensitivity.csv) · [Archive predictions](results/wrapped-angular-covariance/archive-probes.json)
