# Shikotsu caldera-forming eruption

**Eruption age** ca. 45–46 ka · **Mapped fallout** Spfa-1 pumice and ash fallout. [Dating reference](https://doi.org/10.1186/s40623-025-02255-0)

Shikotsu’s VEI 7 eruption left metres of pumice in eastern Hokkaido and identifiable ash beds more than 1,000 km away in the Pacific. The deposit mapped here includes pumice and ash assigned to Spfa-1, including three thin Sea of Japan beds whose authors propose a co-ignimbrite origin. [GSJ magnitude classification, Table 7](https://www.gsj.jp/data/ASIA/PDF/GSJ_MAP_ASIA-E_HZD02_2016_D.pdf#page=7) · [Source and core audit](../../data/audits/shikotsu-1/README.md)

## Principal thickness dataset

| Accepted sites | Thicknesses | Reported minima | Upper bounds | Ranges |
|---:|---:|---:|---:|---:|
| 222 | 175 | 39 | 1 | 7 |

Of 246 evidence records, 222 give independent quantitative sites. The archive retains 15 further located records with unresolved thickness. Shipboard logs resolve three separate Chikyu holes. Other cores preserve a 2 mm bed in Lake Inawashiro and beds as thin as 1 mm in the Sea of Japan. [Reported CSV](../../data/eruptions/Shikotsu_1.csv) · [Fitting CSV](../../data/eruptions/Shikotsu_1_fit.csv) · [Locality and source audit](../../data/audits/shikotsu-1/README.md) · [Observation maps and site index](observations/README.md)

## Volumes and geographic prediction

| Whole-Earth median map | Q25–Q75 map integrals | Conditional 95% volume interval |
|---:|---:|---:|
| **324 km³** | 210–527 km³ | 179–1,178 km³ |

The pointwise thickness quartiles and median each integrate over Earth. The conditional interval uses coherent bulk-fallout volume draws. Geographic holdouts give a measured-bed negative log score of 1.209 and 91.6% coverage of nominal 95% intervals. The 39 reported minima have a separate one-sided negative log score of 1.433. Fit, integration, volume-draw and fold diagnostics passed their numerical checks. [Wrapped reconstruction](results/wrapped-angular-covariance/README.md) · [Field-evidence validation](../../comparisons/field-validation.csv) · [Held-out forecasts](results/wrapped-angular-covariance/heldout.csv.gz) · [Fit diagnostics](results/wrapped-angular-covariance/report.json)

## Isopachs at three scales

![Spfa-1 fallout at full-deposit, proximal and intermediate scales](results/wrapped-angular-covariance/deposit.png)

The 8 cm contour encloses 212 of 222 observations (95.5%). The 256 cm contour encloses the vent and 62 observations in one connected footprint. The northeast and east sectors contain 191 sites, the west one, and the northwest none. The long southeast contour crosses a broad stretch of ocean between cores. Its shape and enclosed volume depend on extrapolation. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/shikotsu-1/coverage.csv)

## Thickness–√area extrapolations

![Spfa-1 thickness versus square root of area with the three extrapolations to the area of Earth](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 324 |
| Multi-segment exponential | 255 |
| Power law | 2,605 |
| Weibull | 2,605 |

The three extrapolations share 24 contour ranks. The Weibull fit leaves its scale unidentified and follows the power-law limit. Both assign about 2,498 km³ beyond the outer fitted rank and have divergent infinite-plane tails. Their agreement reflects the same unconstrained continuation. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volume estimates and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

Yamamoto’s dispersal simulations estimated 200–240 km³ of bulk fall deposit from the field thicknesses and grain sizes, using a bulk density of 500 kg/m³. That published range gives an independent method comparison with the 324 km³ wrapped estimate. [GSJ Open-File 632, Table 3.9 and discussion](https://www.gsj.jp/data/openfile/no0632/gsj_openfile_632.pdf)

## Sensitivity to field decisions

Omitting three far-Pacific cores lowers the wrapped median-map integral from 324 to 116 km³. Those sites preserve 28 cm, at least 11.5 cm and 15 cm of correlated ash. Omitting the three thin Joetsu core beds gives 329 km³. Withholding 81 numerical estimates flagged by GSJ leaves 141 fitted sites and gives 373 km³. The primary estimate uses all accepted evidence. [Original Pacific station tables and logs](https://dl.ndl.go.jp/pid/8792211) · [Five evidence refits](../../data/audits/shikotsu-1/wrapped-sensitivity.csv) · [Archive-site predictions](results/wrapped-angular-covariance/archive-probes.json)
