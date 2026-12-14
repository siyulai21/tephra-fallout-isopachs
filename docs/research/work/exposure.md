# How much can an incomplete section tell us about the whole fall?

Reviewed 2026-12-14 UTC at `f0615b967d55e9bcadd2a5ea5658d4855e4ca310`.

## Evidence

[Observation convention](../../methods/reported-minimum-fitting.md) · [Four-law experiment](../../../comparisons/wrapped-angular-covariance/partial-exposure/PLAN.md) · [Pinned study driver](../../../benchmarks/wrapped_angular/partial_trial.py) · [Pollena test](../../../comparisons/wrapped-angular-covariance/enco-pollena-fractions/README.md) · [Predictions](../../../comparisons/wrapped-angular-covariance/enco-pollena-fractions/forecasts.csv.gz) · [Scores](../../../comparisons/wrapped-angular-covariance/enco-pollena-fractions/scores.csv)

At 37 complete Pollena sections, revealing the main sequence favoured a complementary fraction model over treating the visible depth as a threshold in all 12 comparisons. With the late ash revealed and 86 minima in training, all six comparisons favoured the threshold by section but the fraction model by spatial group. Eight Saviano profiles contribute one group. Hiding a known component at a complete section cannot explain why another section is incomplete.

## Next test

Verify all 116 fits in the registered comparison of four ways to interpret a minimum against their historical point baselines.

Use 206 Mount St Helens sites, 282 La Palma sites and 328 Chaitén sites. Check exact memberships, qualifiers, forecasts, scores and map integrals against [Mount St Helens](../../../eruptions/mount-st-helens-1980/results/wrapped-angular-covariance/README.md), [Tajogaite](../../../eruptions/tajogaite-2021/results/wrapped-angular-covariance/README.md) and [Chaitén before adding coastal evidence](../../../comparisons/wrapped-angular-covariance/chaiten-west/before/README.md). The 29 distinct fits per law include three whole surveys and 26 validation splits. Mount St Helens has no quadrant 2 test sites. Preserve that empty fold. An earlier local run passed the driver checks. Treat it as unavailable until independently recovered.

## Decision

Withhold interpretation for any arm that fails the registered checks. Compare measured bed log scores and absolute log median errors separately from exceedance probabilities at lower limits. Weight folds equally for the primary geographic analysis. Keep the quadrant and distal challenges visible. Distinguish a missing component, incomplete excavation and externally fixed detection threshold. No mechanism becomes the default on success in three development cases alone.

## Recovery

Assemble [engine 5570b366](https://github.com/siyulai21/tephra-fallout-isopachs/tree/5570b366e13399526e18171dbd93b0278c415418), [study code 726d1d30](https://github.com/siyulai21/tephra-fallout-isopachs/tree/726d1d304e5b4cc0537496a584ddad15d3763136/benchmarks/wrapped_angular) and the [three fitting CSVs](../../../data/inputs/README.md) at the reviewed revision. Neither older commit contains these three new inputs. The protocol gives their SHA-256 values. From that isolated tree with the tested dependencies, run `python -m benchmarks.wrapped_angular.partial_trial --output results/partial --verify` on a complete copy. If scratch was lost, inspect the design, available studies and rights before regenerating. A first unit uses `--case mount-st-helens-1980 --law point --stage all` without `--verify` in a fresh location. Recheck the baseline before continuing.
