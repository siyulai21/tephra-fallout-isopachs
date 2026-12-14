# Verify the repeated-survey result

[Scientific result](README.md) · [Registered design](https://github.com/siyulai21/tephra-fallout-isopachs/tree/b7f1e34a98e1b7cadbc2c8b1df701743acbde51b/comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting) · [Simulator before the first noisy batch](https://github.com/siyulai21/tephra-fallout-isopachs/commit/eb5c05b86f1b8362ea3167b2e1e702c3ab29738c) · [Resumption instructions](RUN.md)

The archive contains the [input and product identities](receipt.json), [192 blocks](blocks.jsonl), [report totals](readings.csv), [conditional errors](risks.csv), [paired changes](contrasts.csv), [equal-weight averages](averages.csv), [interaction of reach with detection](reach.csv) and [integration checks](checks.csv). Values in the probability tables are fractions. Multiply risks by 100 for percent and changes by 100 for percentage points. Use the direct limits in the files before rounding.

## A short verification

Use a checkout containing the results. From the project root with [the tested dependencies](../../../../../requirements-tested.txt) run

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
s=comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting
python -m benchmarks.wrapped_angular.volume_reporting_archive
python -m benchmarks.wrapped_angular.volume_reporting_audit --replay sample
python -m benchmarks.wrapped_angular.volume_reporting_plot
python -m pytest -q tests/test_volume_reporting.py tests/test_volume_reporting_replay.py
```

The first verifier checks the identities, reconstructs the random blocks, validates the decision format and rebuilds the tables. The [second implementation](../../../../../benchmarks/wrapped_angular/volume_reporting_audit.py) decodes the bits as integers, counts each directed disagreement, checks the confidence limits by summing binomial terms without inverting a beta CDF, and redoes every subtraction and average. It should find 504 rates and four unresolved decisions. The sample option checks all 36 choices on the first three noise vectors of each layout, giving 324 decisions, zero flags and zero changes. The [plot script](../../../../../benchmarks/wrapped_angular/volume_reporting_plot.py) compares all 36 plotted rows with the archive and checks exact SVG bytes.

## Portable check of the originals

The [first full continuous integration run](https://github.com/siyulai21/tephra-fallout-isopachs/actions/runs/49333549014) rejected the combined design identity even though the two local Python environments passed. That check included the hashes of newly evaluated transcendental functions. It gave no per-input diagnostics. To distinguish machine variation from a change in the design, we recovered the [exact log thickness fields](fields.csv) in hexadecimal at all 576 entries. Each recovers its pre-existing binary64 digest in the original receipt. Site indices start at zero within each truth and layout.

The [archive checker](../../../../../benchmarks/wrapped_angular/volume_reporting_archive.py) requires exact hashes of those field bytes and the entire original receipt, including software, noise design, conditions, scripts and all product hashes. It also regenerates the fields locally. It reports a byte mismatch and stops if the maximum absolute difference exceeds $10^{-12}$ in log cm. This post hoc tolerance compares independent **local regeneration** only. A one-bit change in the archived field file fails verification. The alternative quadrature uses the local regeneration and still checks the original choices and flags. The original study verifier (`python -m benchmarks.wrapped_angular.volume_reporting_study --verify "$s"`) remains strict about the local regeneration too. Never resume a series after its inputs change.

The [next continuous integration run](https://github.com/siyulai21/tephra-fallout-isopachs/actions/runs/49335609322/job/151816477504) preserved the archived digests and passed. It reported 8, 12 and 7 differences among the locally recomputed entries in layouts 72437, 191411 and 333667, respectively. The largest absolute changes were $8.88178\times 10^{-16}$, $1.77636\times 10^{-15}$ and $1.66533\times 10^{-15}$ in log cm. This explains why a digest of local recalculation can vary. It does not isolate the responsible library or instruction.

## Full reconstruction

The original calculation used Python 3.12.14, NumPy 2.4.6 and SciPy 1.18.1. The commands below use a fresh destination. Preserve an interrupted series as described in [RUN.md](RUN.md). Pass `--limit 0` without `--output` to check a partial series. The full alternative replay can also run directly against the committed study.

```sh
w=$(mktemp -d)
python -m benchmarks.wrapped_angular.volume_reporting_study --work "$w/units" --limit 1
python -m benchmarks.wrapped_angular.volume_reporting_study --work "$w/units" --limit 192 --output "$w/study"
python -m benchmarks.wrapped_angular.volume_reporting_study --verify "$w/study"
python -m benchmarks.wrapped_angular.volume_reporting_audit "$s" --replay all --order 48
```

In this environment the simulator used about three minutes of CPU and the alternative replay about six. Elapsed time under shared load was much longer. Compare a new series against the archived files. The environment enters the identity. Differences in receipts require explanation even when the decisions match. Keep existing seeds and retain failures.

## What was checked

* **Primary integration.** The production of these study tables used uniform amplitude lattices at spacings 0.02 and 0.04 with full endpoint weights. The largest log-odds change was below $1.412\times 10^{-9}$. On the finer grid the largest real-arithmetic infinite-lattice relative bound in [the receipt](receipt.json) is below $3.86\times 10^{-36}$. The largest recorded log relative truncation bound is below −569. The real-arithmetic estimates do not bound floating-point roundoff.
* **Exact and direct comparisons.** The largest uncensored analytic log-odds discrepancy was below $5.69\times10^{-14}$. The separate direct comparison on the first survey in each layout was within $1.43\times 10^{-14}$. The 108 fixed mean profiles reproduced to within $6.7\times10^{-15}$ in probability. No simulated exact-report interval missed its analytic value.
* **Different quadrature.** Conditional on just the measured sites and shape, the flat-amplitude likelihood kernel is normal about the mean residual with standard deviation $0.40/\sqrt{n_{measured}}$. Integrate the prior density and all remaining tail factors under this normal using 48-point Gauss–Hermite. The kernel normalization is common to the two labels because the reported set is fixed in each pair. All rows have at least one exact value. A fully bounded row would need a different rule.
* **Full check after construction.** The alternative quadrature regenerated each noise matrix, checked its byte identity and report counts, and reproduced 7,077,888 nominal decisions, including the same four flags and zero changes of sign. The flags mean absolute log odds at most $10^{-7}$. None was an exact tie. Agreement gives a sensitivity check with shared geometry, input fields, prior centres, software libraries and noise. It cannot rule out an error in those common inputs or turn flagged signs into certified decisions.
