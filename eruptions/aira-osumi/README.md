# Aira caldera-forming eruption

**Eruption age** ca. 30 ka · **Mapped fallout** Ōsumi Plinian pumice fall. [Dating reference](https://doi.org/10.1029/2019GC008874)

The opening fall of Aira’s VEI 7 eruption left at least 40 m of pumice at two outcrops in southern Kyushu. At Eguchihama on the opposite coast the bed is 2 cm thick. This reconstruction follows the opening fall from the inferred vent near present Sakurajima. The later Aira-Tn ash and the eruption’s pyroclastic flows are separate deposits. [GSJ magnitude classification, Table 7](https://www.gsj.jp/data/ASIA/PDF/GSJ_MAP_ASIA-E_HZD02_2016_D.pdf#page=7) · [Field and map audit](../../data/audits/aira-osumi/README.md)

## Principal thickness dataset

| Accepted sites | Thicknesses | Reported minima | Upper bounds | Ranges |
|---:|---:|---:|---:|---:|
| 113 | 106 | 7 | 0 | 0 |

Of 159 reviewed records, 113 give independent quantitative sites. The 1983 field map contributes 35 readings absent from the two GSJ point layers. Three located sites with unquantified thickness have predictions archived separately. [Reported CSV](../../data/eruptions/Aira_Osumi.csv) · [Fitting CSV](../../data/eruptions/Aira_Osumi_fit.csv) · [Locality audit](../../data/audits/aira-osumi/README.md) · [Observation maps and site index](observations/README.md)

## Volumes and geographic prediction

| Whole-Earth median map | Q25–Q75 map integrals | Conditional 95% volume interval |
|---:|---:|---:|
| **52.0 km³** | 38.7–75.3 km³ | 33.7–206 km³ |

These are bulk pumice-fall volumes. The middle column integrates the two pointwise thickness-quartile maps. The conditional interval uses coherent whole-deposit draws. Geographic holdouts give a measured-bed negative log score of 0.926 and 92.3% coverage of nominal 95% intervals. The seven reported minima have a separate one-sided negative log score of 2.522. Fit, integration, volume-draw and fold diagnostics passed their numerical checks. [Wrapped reconstruction](results/wrapped-angular-covariance/README.md) · [Field-evidence validation](../../comparisons/field-validation.csv) · [Held-out forecasts](results/wrapped-angular-covariance/heldout.csv.gz) · [Fit diagnostics](results/wrapped-angular-covariance/report.json)

## Isopachs at three scales

![Ōsumi pumice fall at full-deposit, proximal and intermediate scales](results/wrapped-angular-covariance/deposit.png)

The 8 cm contour encloses 108 of 113 observations (95.6%). The 2,048 cm contour encloses the vent and two observations in one footprint. The inferred offshore southeast lobe extends beyond the onshore outcrops, which reach 127 km from the vent. The northwest and west have just four fitted sites between them. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Survey coverage](../../data/audits/aira-osumi/coverage.csv)

## Thickness–√area extrapolations

![Thickness versus square root of area for the Ōsumi fall, including extrapolation to the area of Earth](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 52.0 |
| Multi-segment exponential | 43.3 |
| Power law | 628 |
| Weibull | 54.5 |

The three extrapolations share 17 contour ranks. The power law assigns 596 km³ beyond the outer fitted rank and has a divergent infinite-plane tail. For comparison, GSJ reports an earlier field estimate of 98 km³ for the Ōsumi fall. The later Ito ignimbrite is outside both fall estimates. [Contour ranks](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Volumes and tail diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [GSJ Ito deposit map and explanation](https://gbank.gsj.jp/volcano/lvi/aira/)

## Sensitivity to field decisions

Omitting the two 40 m minima gives 44.5 km³. Dropping all 35 additional 1983 map sites gives 49.2 km³. Substituting four alternative written outcrop thicknesses gives 44.8 km³. The field audit documents the omitted coordinate conflict, exposure limits and registration errors at independent map controls. [Five evidence refits](../../data/audits/aira-osumi/wrapped-sensitivity.csv) · [Numbered original field map](../../data/audits/aira-osumi/figures/README.md) · [Archive-site predictions](results/wrapped-angular-covariance/archive-probes.json)
