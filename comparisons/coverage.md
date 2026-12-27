# How much does equal weight per geographic block change 95% coverage?

**At Toba, 70 of 74 held-out point readings fall inside their nominal 95% intervals.** That is 94.59% of the records. Mean coverage across the four geographic blocks is **90.53%**. Three misses occurred in a block with only nine point records. It contributes one quarter of the block mean but only 9/74 of the pooled calculation.

[Counts for every block](coverage-counts.csv) · [Field scores](field-validation.csv) · [Predictions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/ytt/results/wrapped-angular-covariance/heldout.csv.gz) · [Recalculation](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/coverage_weights.py)

## Which average?

For each geographic block, take the number inside the interval divided by the number eligible in that block. A record is inside if its preserved-bed predictive cumulative probability lies in $[0.025,0.975]$, including both endpoints.

* **Equal blocks** gives every block with at least one eligible record the same weight. Average the block fractions. A block without an eligible record contributes no rate.
* **Equal rows** gives every eligible record the same weight. Divide the total number inside by the total eligible across blocks. A dense cluster may carry much of this weight. Rows at the same site can be dependent.

These quantities describe the survey and the particular partitions. Neither estimates the fraction of the Earth's surface covered correctly. The interval predicts a reading at an unobserved location under the fitted preserved-bed model. It is distinct from the interval on coherent integrated volumes.

## Which observations?

All 3,275 measurements have an explicit role in the [reported inventory](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/phase-fields/sources/README.md). The new [Tambora survey](../eruptions/tambora/README.md) contributes 12 measured depths, 55 minima and one range. The earlier 26-point edition is excluded from these counts.

The fit report's `coverage95_exact` uses **point records**, including a reported minimum fitted at its lower bound. A point comparison at that bound does not check whether an unknown greater thickness was covered. The [catalogue](../eruptions/README.md) uses **records scored as measurements** for coverage and scores minima separately as exceedances. Upper limits and intervals are excluded from both coverage rates. They remain in the appropriate event scores. Counts refer to geographic validation only.

| Survey and population | Block 0 | Block 1 | Block 2 | Block 3 | Equal blocks | Equal rows |
|---|---:|---:|---:|---:|---:|---:|
| [Toba](../eruptions/ytt/README.md), points | 6/9 | 20/20 | 21/22 | 23/23 | 90.53% | 94.59% |
| Toba, measured | 6/9 | 20/20 | 18/19 | 23/23 | 90.35% | 94.37% |
| [Veiðivötn](../eruptions/veidivotn-1477/README.md), measured | 1/2 | 5/5 | 6/6 | 7/8 | 84.38% | 90.48% |
| [Ilopango](../eruptions/ilopango-tbj/README.md), measured | 27/27 | 10/10 | 24/24 | 3/4 | 93.75% | 98.46% |
| [Minoan](../eruptions/minoan/README.md), points | 22/41 | 39/40 | 26/40 | 31/31 | 79.04% | 77.63% |
| Minoan, measured | 10/13 | 37/38 | 8/8 | 30/30 | 93.57% | 95.51% |

Ilopango block 3 contains 42 records, including four measured beds and 34 minima. One uncovered measurement lowers the mean across four blocks by 6.25 percentage points. Pooling the 65 measurements instead lowers coverage by 1.54 points. At Minoan, the direction of the weighting effect changes with the eligible population.

## Results for the 38 principal surveys

For measurements the two rates differ mathematically in 31 surveys and give different one-decimal percentages in 27. Including minima increases these counts to 35 and 29. The largest absolute point discrepancy is 4.06 percentage points at Toba. For measured beds the largest is 6.10 points at Veiðivötn. The measured rate crosses 95% when changing weights at [Changbaishan](../eruptions/b-tm/README.md), Ilopango and Minoan. Being on one side of 95% in a finite, clustered survey is insufficient by itself to establish calibration or miscalibration.

| Weighting across the 38 surveys | Measured beds | Points including minima |
|---|---:|---:|
| Equal populated blocks within each survey, then equal surveys | 91.65% | 90.31% |
| Equal rows within each survey, then equal surveys | 92.01% | 90.40% |
| All eligible rows pooled across surveys | 2,987/3,275 (91.21%) | 3,682/4,096 (89.89%) |

The catalogue’s 91.7% uses equal block and survey weights. Pooling rows gives 91.2% to one decimal place. The difference between populations also changes the conditioning sets. The 821 minima are mixed with measurements during fitting.

## Reproduce or recover a previous release

Run from the repository root with standard Python.

```sh
python -S -m benchmarks.wrapped_angular.coverage_weights --verify
```

The checker matches archived geographic forecasts and partitions, verifies fold-specific and published 50% and 95% point rates, and independently compares measurement counts and rates to [the field table](field-validation.csv). The CSV has one row per held-out block and one `all` row per packet. Its `edition` column separates the 38 principal surveys, four Campanian alternatives and two historical reference packets. Only principal packets use the matching current registry to classify measurements and minima. Empty fields represent unavailable classifications or rates. Never aggregate alternate versions as additional eruptions.

The [previous release](https://github.com/siyulai21/tephra-fallout-isopachs/tree/fd8fa3ac62dad78de1dd1559d26f337f230c4199) described the block mean as a fraction of the records. This correction revises the [page generator](../src/empirical_isopach/visualization/deposit.py), 35 results pages and the two dependent receipt hashes per packet. The original model, observations, forecast files, fit identifiers, numerical summaries, maps and volume calculations are unchanged. The [fixed Campanian](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-flank/reference/README.md) and [Chaitén](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/chaiten-west/before/README.md) comparison copies retain the original text. Read their percentages as block means. For signed historical studies use the specified source revision and manifest, including the [original transport references](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/transport-normalization/RECOVERY.md).
