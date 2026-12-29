# Does the exponential continuation fix the missed outer ash?

Exploratory follow-up, 19 December 2026 UTC. This question was selected **after** inspecting the full maps, volumes, the published 3–40 mm areas and the original held-out predictions. All 14 measured beds in the outer group are thinner than their direct predicted bed medians. Their direct density scores are worse than with geographic folds. The effect of exponential continuation at these sites remains unknown at design. This survey is outside the [original 35](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/distal-tails/PLAN.md).

Use the same rule and thresholds as that study on exactly one additional survey. Rebuild only the archived distal fold (51 train, 17 test, original accelerated model and input at `f2f82544b649f30c2e1df4bb54320ab5055afb9e`). Reconstruct the training map's outer exponential at the same spatial ranks. Challenge the explanation that the tail alone accounts for the overprediction. The opposite possibility is that sites still lie in the retained core, or even that pointwise extrapolation overshoots in the other direction. Keep the 14 measured beds in the comparison, including unchanged sites. Tabulate the two upper-limit events and airport interval separately. Absolute log errors use primary medians as in the original comparison. Keep probability scores based on the archived predictive distributions separate.

A reduction of at least 0.05 in mean absolute log error with consistent numerical checks favours the continuation on this survey. Inspect sign changes and failures at individual sites before interpreting the average. Check training rows and held-out predictions against the archive. No tuning, independent validation or change to the earlier comparison. One single-thread job, reconsider above 10 CPU minutes.

## Outcome

[Law and numerical checks](outer-law.csv) · [Test observations](outer-sites.csv) · [Interpretation](RESULTS.md)

The survey-majority rule retained five ranks. The one-segment continuation begins at 11.892 mm with rate 0.03677 per km of square-root area. Training alone gives 0.3604 km³ directly and 0.3126 km³ with continuation. The 51-site fit repeats archived log medians to within 10⁻¹². Mean absolute log error changes by −0.14060 using grid interpolation, −0.14060 after quadrature refinement and −0.14077 using native site evaluations. This passes the predeclared improvement threshold on this selected example. Neither estimate is a new principal volume. Join to [probability scores](forecasts.csv) by `row_id` for station names.

## Reproduction

From the repository root with the [test environment](../../../README.md), run `python -m benchmarks.reventador_comparison` for the quick checks of the compaction, regression and archived forecast tables. Render the original chart with `python -m benchmarks.reventador_figure /tmp/comparison.png`.

For numerical replay, recover the exact `src` tree used before the relief and framing updates. Use the current benchmark drivers, case and tables. This preserves the registered engine signature. Run in a fresh temporary directory.

```sh
root=$PWD
scratch=$(mktemp -d)
git archive f2f82544b649f30c2e1df4bb54320ab5055afb9e src | tar -x -C "$scratch"
ln -s "$root/data" "$scratch/data"
cd "$scratch"
export PYTHONPATH="$root" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -m benchmarks.reventador_sensitivity runs
python -m benchmarks.reventador_sensitivity runs --export
python -m benchmarks.reventador_comparison --training outer
```

Compare `runs/sensitivity.csv` and `runs/site-checks.csv` with the [16-case summary](sensitivity.csv) and [site predictions](site-checks.csv). The last command checks both additional tables. For a partial run, append `--only principal no-S2` to the first Python command and inspect the two JSON files without exporting. The [case design](DESIGN.md) gives the interpretation thresholds.
