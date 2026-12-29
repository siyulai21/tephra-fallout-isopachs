# Cross-eruption results

[Primary volumes](principal-volumes.csv) use the [whole-section SPS fit](../docs/methods/section-evidence.md). Read `principal_volume_km3` with the `section_*` fields. The `joint_km3` alternative can be a named subtotal. Check its [components](joint-volumes.csv) and [held-out errors](joint-scores.csv).

The section register supplies both models. See the [interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/) for contours and predictions and the [previous survey edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c998c758d1f1bb2876f2b1452c56118117e54d53/eruptions) for historical survey diagnostics.

[Joint SPS](../docs/methods/joint-sps.md) gives [component, subtotal and summed volumes](joint-volumes.csv) with [paired prediction errors and coverage](joint-scores.csv). Only rows marked `additive=True` enter a sum. For an inferred excess, compare `complete_sections_for_reach` with `positive_locations`. The former counts logs used to constrain the footprint and the latter counts distinct locations that seeded it. See [how the fit uses complete sections](../docs/methods/joint-sps.md#how-complete-sections-constrain-the-footprint) for `reach_decision`. A fitted excess has no unique stratigraphic interpretation.

[Paired model holdouts](model-holdouts.csv) record prediction errors on shared test folds.
