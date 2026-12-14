# Reproduce the independent-volume pilot

From the repository root, use the [tested Python environment](../../../requirements-tested.txt), preferably CPython 3.12 on x86-64 Linux. [The case list](DESIGN.md#fixed-checks-and-data) names the three required fitting files. The [model snapshot](https://github.com/siyulai21/tephra-fallout-isopachs/tree/6760597b19909550764943401e9cfb32dd9c3ef4) is fixed. Use the study's own released revision for the benchmark drivers and tables. They were written after the model snapshot. If code or data have changed, recover the study's revision and compare `src` and the named inputs with that snapshot before drawing again. Never substitute a changed case.

## Choose a unit of work

Start with the archived scalar draws. The first command group tests the file identities, summaries, thresholds, comparisons and earlier inequalities. The two verification commands then re-evaluate all nine tables, including the continuous bounds. Neither verifier overwrites a result. Rebuilding the second set of bounds processes six lists of 225,792 labels and takes longer than the archive checks.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m pytest -q tests/test_volume_release.py tests/test_volume_proposal.py tests/test_volume_disk.py tests/test_volume_bounds.py tests/test_volume_precision.py tests/test_volume_labels.py
python -m benchmarks.wrapped_angular.volume_summary --verify
python -m benchmarks.wrapped_angular.volume_bound_study --verify
```

To rerun the integrations, choose a fresh scratch destination. Regenerate any one file pair by adding e.g. `--only enco-local-direction` to `volume_trial`. The archived pairs in [draws](draws/) give all six valid stems. Reuse a completed pair only after checking the input, settings, hash and arrays. After all six pairs are present, use the last three commands to write reconstructed tables and redraw the **published** figures. Compare rebuilt tables against their respective published versions before considering any replacement.

```sh
work=$(mktemp -d)
python -m benchmarks.wrapped_angular.volume_controls --output "$work/controls.json"
python -m benchmarks.wrapped_angular.volume_trial --output "$work/draws"
python -m benchmarks.wrapped_angular.volume_summary --draws "$work/draws" --output "$work/tables"
python -m benchmarks.wrapped_angular.volume_bound_study --draws "$work/draws" --output "$work/tables/bounds.csv"
python -m benchmarks.wrapped_angular.volume_plot --output "$work/figures"
```

On the original single-threaded run the six trial pairs took about 10–23 CPU seconds each, including likelihood replay. Elapsed time depends on contention. The signed scalar archives are sufficient for the summaries and subgroup selection. Recreating actual coefficient fields requires rerunning the generator. Byte differences in compression, long-double representation, numerical libraries, or decimal formatting require investigation. Compare the case and label identities, component arrays, thresholds and unrounded numbers. The verification commands are deliberately strict about printed CSV bytes. A hash identifies archived bytes and cannot guarantee scientific correctness.

## Audit trail

1. The [development plan](https://github.com/siyulai21/tephra-fallout-isopachs/commit/98600af54cd0f5f47b0b51a3636e18647e01c76d) preceded the [simulation driver](https://github.com/siyulai21/tephra-fallout-isopachs/commit/2f77bac8b55be7b04f1518bc7ce122fd74ee036d). The first full Enco screen stopped at a maximum absolute log discrepancy of 2.60843 × 10⁻⁸, above 10⁻⁸. Before sampling, the [precision amendment](https://github.com/siyulai21/tephra-fallout-isopachs/commit/567abb5c2a85b13b78b450cf08760f596f86f809) retained that failure and added a [50-digit check](https://github.com/siyulai21/tephra-fallout-isopachs/commit/565fbe24afc70ae20f79ba1fa210bfc2235e0f4d).
2. Across [all twelve checks](precision.csv), absolute differences reached 3.964 × 10⁻⁸. Flagged sets had log probability below −14,509 in both calculations. Within 40 log units of a maximum the worst discrepancy was below 2.412 × 10⁻¹¹. Differences were at most 2.456 × 10⁻¹² in total variation and 3.141 × 10⁻¹² in log evidence. [Decimal replay](../../../benchmarks/wrapped_angular/volume_precision.py) uses the same input features and independently factors the worst label in each comparison. All original flags remain visible. Further tests should challenge the shared feature calculations too.
3. The [bound supplement](https://github.com/siyulai21/tephra-fallout-isopachs/commit/0e81246f7c838a8fad4fca4428d30058f0c5d1d9) was designed after looking at early proposal draws. Bounds use the full label laws. Only the subgroup selected as unvisited depends on the Monte Carlo sample. The [first frozen tables and draws](https://github.com/siyulai21/tephra-fallout-isopachs/commit/0f20414ae0278eb5edabbf73bef25822268ccfd5) precede subsequent simulation extensions.
4. [Controls](controls.json) compare 24 isotropic integrals and five other fields to separate calculations. For a sharply concentrated drift law the coarse log integral missed by 0.00495. The finer and check grids missed by 8.55 × 10⁻⁹ and 2.85 × 10⁻¹⁴ or less. On the 49,152 pilot draws, coarse and fine results differed by at most 1.22 × 10⁻⁶ and never triggered a third grid. Two similar quadratures could share an error. Keep this check separate from the continuous inequalities.

## Read the files

| Files | Meaning |
|---|---|
| [Receipts](receipts.csv) and [draws](draws/) | SHA-256 for each NPZ and input, settings and inversion diagnostics. Rows are four consecutive blocks of 2,048 in stream order. `id` indexes the full grid from zero. `a` and `d2` are the flat conditional amplitude centre and variance. `offset` is the available planar shift. `coarse`, `fine` and `final` store log shape integrals in km³. `selected` and `failed` mark the extra grid and persistence of its discrepancy. |
| [Label distributions](labels.csv) and [marginals](groups.csv) | `flat` is the contrast proposal. `original`, `planar` and `tapered` restore the corresponding historical amplitude laws. `extreme` selects core 192 km, reach 30 km and eccentricity 0.98. `unvisited` is mass on labels absent from the draws. These distributions can be calculated without estimating rare conditional volumes. |
| [Priors](priors.csv), [estimates](estimates.csv) and [evidence contrasts](comparisons.csv) | Natural logs throughout. Volumes in km³. `all` pools equally likely proposal draws before posterior normalization. Estimates include per-stream, pooled and coarse results, analytical control errors where applicable, threshold probabilities and log survival even when linear values underflow. |
| [Stability checks](sensitivity.csv) | Ranges of the four estimates, final minus coarse changes and every registered flag. The ranges are descriptive. They do not give coverage guarantees. |
| [Analytical enclosures](bounds.csv) | Log denominator, log mean and group bounds, probability and tail expectation upper bounds for each independent prior. `log_mean_gt…_upper` bounds the log of the **unconditional contribution** above the threshold, without dividing by the probability of being above it. |

Although each of 225,792 labels has positive mathematical mass, a finite-precision cumulative sum can stop increasing. The original inversion had 63 explicit mantissa bits. Between 86,507 and 174,742 entries per shape were flat. Their combined log proposal probability was below −37 and [their posterior probability upper bounds](bounds.csv) were below 6.1 × 10⁻¹⁰ for the independent priors. This covers those plateaus only. It does not bound all rounding of the cumulative sum or all misses by finite uniform draws. Only 395–3,285 distinct labels were drawn per shape. The unvisited set also contains accessible labels. Do not use sampled zeros to certify a tail.

Return to [the decision and results](README.md).
