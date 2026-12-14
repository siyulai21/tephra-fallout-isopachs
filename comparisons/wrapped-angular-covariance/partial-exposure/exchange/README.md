# Two trace stations change the forecast comparison at Mount St Helens

[Design](PLAN.md) · [Field evidence](../../../../data/audits/mount-st-helens-1980/reinspection/davis/README.md) · [Original four reporting assumptions](../README.md) · [Predictions](sites.csv) · [Fits](overview.csv) · [Effects](effects.csv)

The same 51 measured beds give **opposite rankings by log score depending on whether JD21 was in training**. JD21 lies near the northern end of the Davis transect. The archived report is 0.01 mm there and 0.03 mm at JD1. These small values are point measurements in every fit that includes them. Separately, the reporting law governs **20 other stations** where the depth is known to be incomplete.

## Comparing like with like

Start with the 153 training reports common to geographic block 3 and the outer holdout from the earlier study. Include neither, either or both disputed stations. Refit each of four reporting models on each training population. Only the two single-station conditions were known when the [new design was recorded](https://github.com/siyulai21/tephra-fallout-isopachs/tree/2958f2f86290749a0d2b6422b7e0399f29d3ffd0). No test site was added or removed. This is a sensitivity experiment on development data.

| Trace stations in training | Point log score | Threshold log score | Gain | Point error | Threshold error | Reduction |
|---|---:|---:|---:|---:|---:|---:|
| Neither | −3.010 | −5.744 | −2.734 | 2.934 | 2.574 | +0.360 |
| JD1 | −4.241 | −6.063 | −1.822 | 3.548 | 2.840 | +0.708 |
| JD21 | −4.069 | −3.864 | +0.204 | 3.598 | 2.953 | +0.645 |
| Both | −5.324 | −4.581 | +0.743 | 3.898 | 3.638 | +0.260 |

Scores are mean log densities of measured log thicknesses. Errors are mean absolute differences between log bed medians and log observations. A positive gain or reduction favours the threshold model over fitting the 20 minima as points. Each observation has weight 1/51.

**An apparent advantage can come from deterioration in the comparator.** Adding JD1 with JD21 already present increases the relative score gain by 0.538. Both absolute log scores get worse. With JD1 present, adding JD21 increases the gain by 2.565. The threshold log score improves and the point log score worsens. Without JD1 the corresponding increase is 2.938. Their difference, −0.373, is the interaction. The central errors worsen on adding either trace observation, under both point and threshold. Although the threshold fit has lower median errors in all four comparisons, it still places 31–33 of 51 measurements above its nominal upper 97.5th percentile.

The [fraction models](../PLAN.md) give a useful counterexample. Both reduce average median errors relative to point in all four conditions. Neither improves the mean log score in any condition. With both stations, the uniform and high-fraction models score 0.156 and 0.040 below point. The number of retained labels for the threshold model alone ranges from 95 to 726. The fixed numerical checks pass. Changes in geometry, posterior probabilities and screening are intertwined, and these checks cannot apportion the change among them.

## What to do with the traces

The [independent source audit](../../../../data/audits/mount-st-helens-1980/reinspection/davis/README.md) links these IDs to samples in a grain-size paper. A plus mark also denotes a light dusting near JD21 in the historical thickness map. The coarsest fitted modes of 0.064 and 0.040 mm at the two stations exceed their respective listed depths. Sparse deposition could produce a low areal average. The grain sizes cannot determine exact bed thickness. Two later zeros do not establish absence or the detection limit of a measurement.

Retain the original positive readings and flag their interpretation. The improvement in one score on omitting a station supplies no geological reason to reject it. Seek surviving field notes or an independently documented collection area and load. A numerical follow-up could hold the retained labels fixed across the four conditions while recomputing their evidence. That requires an independent estimate of how much posterior weight the fixed selection omits.

## Independent checks and recovery

All 16 [receipts](records/) contain the ordered trial identities, predictions and diagnostics. The [eight controls](controls.csv) match original trial memberships and counts. The greatest difference on the shared predictions, log scores or probabilities was below $1.1\times10^{-13}$. The [independent decimal sums](../../../../tests/test_partial_exchange.py) reconstruct scores, errors and station effects directly from the receipts. The [report reader](../../../../benchmarks/wrapped_angular/partial_exchange_report.py) uses the standard library and checks the archived inputs, identities, controls and every table.

~~~sh
python -S -m benchmarks.wrapped_angular.partial_exchange_report
python -m pytest -q tests/test_partial_exchange.py tests/test_helens_davis.py
~~~

For a separate fit, first follow the [historical reconstruction](../RECOVERY.md#restore-and-verify-with-the-original-scientific-stack) through the original receipt checks. Then, from the checkout containing this report, reuse its shell variable `scratch`. Add only the [new worker](../../../../benchmarks/wrapped_angular/partial_exchange.py) to the isolated tree.

~~~sh
cp benchmarks/wrapped_angular/partial_exchange.py "$scratch/benchmarks/wrapped_angular/"
(
  cd "$scratch"
  export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
  python -m benchmarks.wrapped_angular.partial_exchange --output exchange --preflight
  python -m benchmarks.wrapped_angular.partial_exchange --output exchange
  python -m benchmarks.wrapped_angular.partial_exchange --output exchange --verify
)
python -S -m benchmarks.wrapped_angular.partial_exchange_report \
  --records "$scratch/exchange" --export "$scratch/exchange-tables"
~~~

For one unit add `--include jd1 --law point` on the fit command. An interrupted run resumes from verified matching receipts. Only one writer may use a path. The report needs the full set. Compare the independent export with the archived tables and investigate any difference. Keep distinct numerical runs separate.
