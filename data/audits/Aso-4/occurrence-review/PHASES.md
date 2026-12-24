# Aso-4 ash in the Jōetsu cores

[116-site edition](README.md) · [Phase register](../../../inputs/aso-4-phases.csv) · [118-site survey](../../../inputs/aso-4-expanded-reported.csv) · [Fitting data](../../../inputs/aso-4-expanded-fitting.csv) · [Transport-trend map](../../../../eruptions/aso-4/results/expanded-transport-trend.png)

The expanded survey adds two **conditional upper limits** off central Honshu. Each is the greatest reported thickness of a bioturbated layer. If local mixing kept all the ash in that layer, the ash alone cannot exceed it. Winnowing or mixing outside it could invalidate the ceiling. Use the original survey as the joint omission check.

## Cruise MD179

A search across the Japanese records for Spfa-1, Toya and 阿蘇4 found an overlap in [Nakamura et al. (2013), Table 1, Figs. 2, 3 and §5.8](https://doi.org/10.3720/japt.78.79). Read 層厚 in centimetres, separate from depth in cmbsf. Check the asterisk for possible redeposition and the landslide notes before interpreting the chemical match. All five correlated cores are accounted for below.

| Core | Sample, depth in cm below seafloor | Decision |
|---|---|---|
| 3296 | #25-144, 3513 | 6 cm very fine sand with brown glass. Use ≤6 cm at the [navigated core](../../../sources/shikotsu-1/field-records.csv), 138.0133333° E, 37.4135° N. |
| 3304 | #19-107, 2767 | Bioturbated with no width. Retain occurrence only. |
| 3308 | #17-031, #17-092 and #18-067 | Landslide interval. Even the 1.5 cm entry is flagged. No primary thickness. |
| 3312 | #16-067.5, 2216.5 | 1–1.5 cm fine sand, bioturbated. Use ≤1.5 cm. Exclude the overlying possible repeat #16-057.5 (1.5–2 cm). |
| 3313 | #18-109, #18-112 and #18-119.5 | Two possible repeats. Even the lowest occurrence lacks a bed thickness. |

Use the same station as Tōya T058 for 3312 (138.1391° E, 37.5333° N). The [cruise panel, graticule and three navigated checks](../../../sources/toya/README.md) put it on Unnamed Ridge. This is a map position. The Tōya spot at 2657.5 cm and Spfa-1 in 3296 at 1808 cm belong to other eruptions. No distance-based merging. The Nakamura article checked on 24 December 2026 has SHA-256 `0f494191b3740b10a871599ae0f1429a4739cc88392670b7008e151018242eab`.

## Earlier stations

The register carries each [accepted locality](localities.csv) once, without the six historical display points. These widespread ash and core correlations do not allocate thickness among the source's eruptive pulses. The [source synthesis](https://doi.org/10.3389/feart.2020.00170) separates the ash from the ignimbrite. Do not count proximal flow units, drift pumice or a modelled fall contribution. No bed is promoted to a verified all-phase total solely by its event name.

* Rechecked [Aoike et al. (2010), pp. 65–81](https://www.palaeo-soc-japan.jp/publications/87%20Aoike%20et%20al.pdf). T21 at C9002B spans 53.24–53.29 m, giving 5 cm. At C9001C retain [the later direct G3 reading](https://www.jstage.jst.go.jp/article/jamstecr/26/0/26_1/_html/-char/en) of 5.5 cm over the earlier 3 cm. T17 in C9001A is unconfirmed. T11 is Shikotsu.
* Preserve [Leg 127 hole assignments](odp-leg127-stations.csv), [Expedition 346 log cells](iodp-346-log-cells.csv) and the [U1429B-6H-3 review](../u1429/provenance.json). One 27 cm NK224 observation. At 1150A the overlapping recoveries bound one bed. A sample depth gives no second layer.
* Mark the eroded Loc. 1 of Shibata et al. and missing base of Takashima-oki BT22 partial. The printed threshold at TKN2003 alone cannot establish truncation. Preserve the three minima, 15 ranges and nine earlier ceilings. See [other evidence](other-evidence.csv) for occurrences without a supported constraint.

## Survey comparison

Compare 116 positions with 118 after adding two host-layer ceilings. The expanded geographic test has the same measured count, but the split can change when positions are added.

Use Angular Reach with transport trend for the before and after comparison. The last row uses regional flanks on the revised input. All volumes are in km³. The quartiles integrate pointwise surfaces and do not give a joint volume interval.

| Survey | Median | Q25 | Q75 | Segmented exponential | Power law | Weibull |
|---|---:|---:|---:|---:|---:|---:|
| Earlier | 660.042 | 375.209 | 1228.982 | 566.934 | 1210.040 | 962.292 |
| Revised | 659.559 | 374.741 | 1229.167 | 562.948 | 1218.076 | 1010.388 |

The revised transport fit closes 7/7 displayed levels. Its largest bearing gap spans 104.4° and contains 7.2% of the median volume. The power law places 812.453 km³ beyond its outer fitted contour and diverges on an infinite plane.
| Regional flanks | 570.124 | 342.185 | 984.083 | 501.195 | 1019.813 | 919.170 |

Holdout columns give negative log loss with counts in parentheses. Coverage uses measured observations and the 95% predictive band. The splits and evidence types can change, so differences are descriptive.

| Survey | Holdout | Measured | Coverage | Minimum | Upper | Range |
|---|---|---:|---:|---:|---:|---:|
| Earlier | geographic | 1.3828 (89) | 93.8% | 1.2670 (3) | 0.4426 (9) | 1.7313 (15) |
| Earlier | quadrants | 1.6897 (89) | 93.6% | 1.8431 (3) | 0.4277 (9) | 2.2459 (15) |
| Earlier | distal | 2.4658 (25) | 72.0% | 4.2535 (1) | — | 2.1239 (3) |
| Revised | geographic | 1.3424 (89) | 100.0% | 1.0819 (3) | 0.5669 (11) | 1.7495 (15) |
| Revised | quadrants | 1.6912 (89) | 93.6% | 1.8431 (3) | 0.4355 (11) | 2.2459 (15) |
| Revised | distal | 2.3706 (26) | 73.1% | 4.0847 (1) | — | 2.0579 (3) |
| Regional flanks | geographic | 1.3653 (89) | 100.0% | 1.0819 (3) | 0.5657 (11) | 1.7495 (15) |
| Regional flanks | quadrants | 1.8531 (89) | 93.6% | 1.8431 (3) | 0.4355 (11) | 2.2459 (15) |
| Regional flanks | distal | 2.3706 (26) | 73.1% | 4.0847 (1) | — | 2.0579 (3) |

The fitted median is 5.42 cm at 3296 and 5.30 cm at 3312. It exceeds the 1.5 cm host ceiling at 3312 by a factor of 3.5. Distal measured coverage remains well below 95%. The thinning fits rely on site brackets alone, so treat their outer tails as sensitivity tests.
