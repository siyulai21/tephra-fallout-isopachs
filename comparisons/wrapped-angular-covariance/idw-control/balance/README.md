# Giving a region or a measured bed an equal vote

**Arithmetic inverse-distance weighting (IDW) and the wrapped model change places on missing quadrants.** Giving each occupied quadrant with measurements the same weight favours the wrapped bed by 0.146 natural-log units. Giving each measured bed the same weight within its survey puts IDW ahead by only 0.0019. Removing a single volcanic system changes that second ranking in six of 23 trials.

[Fixed design](DESIGN.md) · [Original test](../README.md) · [Fold inventory](slots.csv) · [Case results](cases.csv) · [Mixture bounds](mixtures.csv) · [Influence](sensitivity.csv) · [Every omission](omissions.csv)

![Dots mark paired error differences under five weighting rules. Lines span the leave-one-system results. Only the quadrant comparison crosses zero.](influence.svg)

## What was scored

For each withheld measurement take the absolute natural log of forecast divided by measurement. Subtract the control error from the wrapped error at that bed. A negative difference favours the wrapped forecast. This calculation reuses the same predictions, training policies, measurements and [signed sources](DESIGN.md#fixed-evidence) throughout. It changes which part of the observed network contributes most.

The original 29 surveys yield 2,622 measured geographic forecasts, 2,500 quadrant forecasts and 696 distal forecasts. These 5,818 outcomes reuse sites across designs. Of 261 slots, 16 have no spatial split, four have no measured target and 241 are scored. All 245 fitted splits pass the recorded numerical checks. Hudson has no quadrant score. The [inventory](slots.csv) keeps all 288 slots including the three separate later editions.

| Historical comparison | Regions equal | Beds equal within survey | Any mixture within each survey | Surveys changing sign |
|---|---:|---:|---:|---:|
| Geographic, arithmetic | −0.3315 | −0.3226 | −0.3564 to −0.2978 | 0 of 29 |
| Geographic, geometric | −0.2046 | −0.1913 | −0.2220 to −0.1739 | 2 of 29 |
| Quadrants, arithmetic | −0.1460 | +0.0019 | −0.2676 to +0.1234 | 5 of 28 |
| Quadrants, geometric | +0.0918 | +0.1874 | −0.0089 to +0.2882 | 5 of 28 |
| Distal, arithmetic | −0.3550 | −0.3550 | −0.3550 | 0 of 29 |
| Distal, geometric | −0.1902 | −0.1902 | −0.1902 | 0 of 29 |

Each survey has equal weight here. The table uses the original fitting-policy control. Its points include reported minima. Each distal survey has one scored fold. The geographic and distal averages favour wrapped across both IDWs and the constant control, both training policies, all five weighting rules in the figure and every single-system omission. This result concerns the average loss. Severe individual misses and [poor distal coverage](../../calibration/extrapolation/README.md) remain possible.

## Why the quadrant result moves

At Kikai-Akahoya a bed in the smallest quadrant receives 128 times the weight of a bed in the largest under equal-region scoring. The wrapped advantage shrinks from 0.539 to 0.215 when every measured bed counts equally. At Askja, Campanian Ignimbrite, Neltume, An'ei and Youngest Toba Tuff the advantage reverses. Across all eligible surveys a **common** mixture crosses zero only at 98.73% weight on the bed rule. When IDW trains on measurements alone the crossing is at 54.32%.

Allowing a different mixture in each survey widens the range. A weighted average of two losses lies between them. Choosing the smaller difference in every survey therefore attains the lower limit, and choosing the larger attains the upper. Even the geometric quadrant comparison can cross zero under this freedom. These are sensitivity bounds. Selecting the weighting afterwards to optimize a ranking gives no evidence of predictive skill.

Averaging cases first within each of 23 source systems gives −0.0882 and +0.0277 against arithmetic IDW. Pooling all 2,500 measured quadrant outcomes gives +0.0502. Omitting Cordón Caulle changes the latter to −0.1055 and the equal-region survey comparison against geometric IDW from +0.0918 to −0.1679. Omissions show influence. They supply no probability that a future eruption favours a method.

## Three later checks kept separate

| Survey | Measured beds across scored quadrants | Smallest to largest | Regions equal | Beds equal |
|---|---:|---:|---:|---:|
| Calbuco | 145 | 2 to 141 | −0.9880 | +3.1771 |
| Revised Mount St. Helens | 180 | 2 to 169 | +1.3030 | +1.6346 |
| Tajogaite | 262 | 43 to 86 | −0.4035 | −0.4583 |

In the [first Calbuco edition](https://github.com/siyulai21/tephra-fallout-isopachs/blob/386a8fb7f7222a65d96ef79d29ab0f33e3f326d0/eruptions/calbuco-2015/README.md) two regions with two measured targets each receive two thirds of the weight. The 141-target region has just three training observations. Equal regions give a ratio of 70.5 between individual weights and a reciprocal sum of squared weights of 8.94. This measures concentration, without accounting for spatial dependence. Both scores describe real failures under different amounts of training information. Neither surveys geographic area uniformly.

For future tests report the two targets side by side, preserve training counts and separate forecast coverage from typical error. A volume decision also requires independent information about unsurveyed ground.

## Replay

```bash
python -m benchmarks.wrapped_angular.idw_balance --verify
python -m benchmarks.wrapped_angular.idw_balance_plot --verify
python -m pytest -q tests/test_idw_balance.py
```

The [calculation](../../../../benchmarks/wrapped_angular/idw_balance.py) checks the signed pair and fold tables, counts and original losses. The [tests](../../../../tests/test_idw_balance.py) group predictions independently and check the bounds against enumeration. Omit `--verify` to regenerate the five tables and the [graphic](../../../../benchmarks/wrapped_angular/idw_balance_plot.py).
