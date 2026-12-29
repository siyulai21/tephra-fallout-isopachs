# A narrow survey ring leaves the distal volume uncertain

The 15 January 2022 Hunga fit gives **2.06 km³ of bulk airfall**. The strongest challenge comes from a distant report of a dusting. Using the numerical depth at face value changes the total by 46%, nearly all through extrapolation beyond 110 km. The small islands leave a second problem. Without the dense Tongatapu cluster, the estimate falls by 23%.

[Case and isopachs](../../../eruptions/hunga-2022/README.md) · [Field audit](README.md) · [Design](DESIGN.md) · [Exploratory extension](FOLLOWUP.md) · [21 fits](sensitivity.csv) · [Predictions at ten locations per fit](site-checks.csv)

![Bulk volume by distance under alternative readings of the Neiafu trace, offshore caps and island measurements](distance.png)

## What the stations can tell us

The 1 cm area is about **49,310 km²**, with every accepted point inside. The nearest and farthest sites have WGS84 ranges of 56.93 and 100.07 km. There are no sites in a 147° gap through north from Tahi Moana to Tungua. In the equal-area grid [14.4% of the median volume lies inside the nearest radius, 67.6% beyond the last radius and 83.9% outside the convex hull](https://github.com/siyulai21/tephra-fallout-isopachs/blob/55adcc1ec0fcb57a1445500af38f1a65ea4ac657/comparisons/README.md#catalogue-results). The hull and radial fractions overlap. With measurements alone, 93.7% lies outside their hull.

[Kelly et al. (2024)](https://doi.org/10.1007/s00445-024-01744-6), Figs. 4–6 and Discussion, derive 1.8 km³ (1.4–2.1) from 17 January ocean colour. Their comparison is instructive because the implied spatial distribution differs. They suggest much fallout within about 100 km and possible missing coarse material from rapid settling. Our median field places only about one third within that radius. The apparent agreement in the totals cannot validate either distribution. Their linear calibration uses the island data, including Neiafu, and extrapolates above the observed depths. We do not use reflectance pixels, published contours or their volume to train or select a model.

The [contour tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hunga-2022/results/wrapped-angular-covariance/volume-methods/contour-selection.csv) explain why all three thickness–area estimates are blank. Only three consecutive ranks (1.68, 2 and 2.38 cm) have at least three stations on each side agreeing with the mapped side. Even there, only 5%, 18% and 45% of the respective perimeter fall inside the hull. Five consecutive ranks are required. Retain the negative result.

## What changes the answer?

The four original combinations retain TM-6. A second comparison adds a hypothetical regional ceiling at the same distant position. The 50–110 km band brackets the principal survey in all rows. Some alternatives add sites outside this band. All entries are integrations of median fields in km³.

| Neiafu treatment | Additional TAN2206 stations | Inside 50 km | 50–110 | 110–300 | Beyond 300 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Occurrence only, adopted | 0 | 0.239 | 0.509 | 0.896 | 0.412 | 2.056 |
| 0.01 cm point | 0 | 0.256 | 0.493 | 0.366 | 0.003 | 1.117 |
| Occurrence only | 9 | 0.183 | 0.625 | 0.788 | 0.204 | 1.800 |
| 0.01 cm point | 9 | 0.183 | 0.611 | 0.569 | 0.046 | 1.409 |
| 0.1 cm ceiling, exploratory | 0 | 0.265 | 0.489 | 0.506 | 0.077 | 1.337 |
| 0.1 cm ceiling, exploratory | 9 | 0.184 | 0.614 | 0.705 | 0.139 | 1.642 |

**Neiafu, 257 km away.** With no depth assigned, the latent median there is 0.126 cm. The [conditional 95% range](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hunga-2022/results/wrapped-angular-covariance/archive-probes.json) of 0.006–0.845 cm accommodates the nominal 0.01, near its lower end. Adding that point reduces the 1 cm footprint by 26% and the volume beyond 300 km from 0.412 to 0.003 km³. Even with no western core the total falls from 2.14 to 1.15 km³. The exploratory ceiling alone reduces area by 23% and volume by 35%. Prioritize the original observation method, coverage and loss before the first rain. A measured mass on a known area with a relevant density would help distinguish a patchy layer from a thin uniform deposit.

**The effect of the marine interpretation changes sign.** Adding all nine disputed cap depths reduces integrated volume by 0.26 km³ without the Neiafu point and increases it by 0.29 km³ with the point. Under the regional ceiling the increase is 0.31 km³. The broad cap scenarios more than double the TM-6 median, to 2.60–2.65 cm, even though that station's interval ends at 2 cm. Treating the seven caps with visible 1c as conditional ceilings gives 1.56 km³ (−24%). None of these comparisons resolves the origin of the caps.

Adding only 022 and 031 changes total volume by just −5% but reduces the inner 50 km contribution from 0.239 to 0.101 km³. The principal predictions at those two sites are 3.64 and 3.32 cm versus the earlier 0.5 and 1 cm picks. At 090 the prediction is 1.46 cm against 7.5. Retain those disagreements. The two narrower TM-6 readings give 2.27 (1–2 cm) and 1.93 km³ (0.5–1.5 cm). The western record is worth keeping provisionally while seeking composition and recovery controls.

**Island dependence.** Removing Tongatapu leaves 18 sites, 1.58 km³, 35,786 km² inside 1 cm and a Neiafu prediction of 0.061 cm. Using the weaker 1.5 cm stage floor at HT117 increases volume to 2.50 km³ (+21%), primarily beyond the survey. Removing that site gives 2.23. Removing all minima gives 2.31. The response to a lower fitted value need not be monotone after refitting thinning and spatial dependence. Omitting the Tonumea pair, HT76, HT104 or the rain group separately gives 2.08, 2.00, 2.12 or 1.88 km³. Adding HT1 gives 2.09. None of these last five contrasts reaches a design threshold.

## Prediction and numerical checks

[Geographic validation](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/field-validation.csv) covers all 51 measured beds at 95%. Their equal-block negative log score of 0.131 hides one poor block. Fold 3 scores 1.318 on 12 measurements versus −0.353, −0.407 and −0.034 in folds 0–2. With fold 3 withheld, preserved-bed exceedance probabilities for HT104 and HT117 are only 2.94% and 3.30%. In contrast the fitted minima count as covered at their endpoints. The three minimum events score 2.086 when evaluated one-sided. These are development diagnostics using the standard splits. The 133 archived predictions reuse 59 locations across designs. None tests a measured deposit out at Neiafu.

All 21 fits use the same accelerated engine and crosswind-polar continuation. Regional numerical checks passed. Positive Earth quadratures of 12 × 72 and 20 × 144 nodes per annulus, with different angular phases and quantile seeds, differ by at most 0.00011% on total volume and 0.135% on 1 cm area. Areas sum all crossings interpolated in log thickness versus equal-area radius. The native rule and the extra 50 and 110 km splits agree to seven decimal places at 2.0559394 km³. The catalogue grid gives 2.0561605 km³. A separate integration of the archived grid reproduced 2.05594. Numerical agreement leaves the field ambiguity intact.

The pointwise quartile integrals (1.15 and 4.04 km³) describe maps. Coherent draws of the deposit give a median total of 2.92 km³ and a conditional 95% interval of 1.01–15.8 km³. Neither calculation incorporates uncertainty across field interpretations. The alternative fits challenge mechanism and spatial coverage. They supply no probabilities for the interpretations.

## Replay

Use the [tested stack](../../../requirements-tested.txt) with one BLAS thread. The first command checks the reduced land table, the manually reviewed core crosswalk and all derived field records. Add `--document /path/to/445_2024_1744_MOESM2_ESM.xlsx` to repeat the original workbook extraction. The sensitivity runner defaults to the published posterior for the principal case and refits every alternative. Use a new scratch directory. The CSVs retain exact input hashes.

```sh
work=$(mktemp -d)
python -m benchmarks.hunga
python -m scripts.build_catalogue --verify
tephra-isopachs fit --model wrapped-angular-covariance hunga-2022 --numerics accelerated --output "$work/hunga-fit/wrapped-angular-covariance"
python -m benchmarks.hunga_sensitivity "$work/hunga-tests"
python -m benchmarks.hunga_sensitivity "$work/hunga-tests" --export
python -m benchmarks.hunga_comparison "$work/hunga-comparison.png"
python -m pytest -q tests/test_hunga.py
```

[Published inputs and posterior](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/hunga-2022/results/wrapped-angular-covariance/README.md) · [Comparison code](../../../benchmarks/hunga_sensitivity.py) · [Shared quadrature and area calculations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/median_field.py)
