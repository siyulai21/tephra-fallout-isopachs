# Predicting a whole Pollena section at a new location

**18 December 2026 UTC · development design before forecasting.** Start at `7137ed4412ee824a03bd188efd8200b57ae1e598`. The director has seen the survey, distribution of components, grouping, [past completion tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-pollena-fractions/README.md) and [field proposal](../FIELD.md). Two specialists have separate paper and workbook assignments. No forecasts for this experiment have been calculated. Preserve all cells of the experiment, including numerical failures.

Do nearby named units improve prediction of **total** primary fallout when other sites supply only totals? A main bed may trace a different direction or thinning rate from the late ash. Alternatively, their relative thickness may vary substantially while the sum varies smoothly. Only the latter assumption separates prediction of the total from the partition a priori. This tests prediction of a recorded section, conditional on membership in the paired sample. It cannot establish physical completeness, the preservation mechanism, bulk volume or independent field validation.

## Source and split

Use [Di Vito and colleagues (2024)](../../../data/sources/vesuvius-pollena-472/README.md), [Zenodo 10814860](https://doi.org/10.5281/zenodo.10814860), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain the [audit](../../../data/audits/vesuvius-pollena-472/README.md) and [source join](../../../benchmarks/wrapped_angular/enco_pollena_components.py). Convert E and F from inferred metres to cm. Treat them as disjoint positive main and late packages where both were recorded without a positive erosion flag, including ID 101 with flag unavailable. Neither has to be a single eruptive pulse. Exclude lahars. The sum is derived once. Never supply a hidden part or its sum alongside a visible part. The 86 naturally incomplete reports enter only the separate point-policy checks below. No new data or release changes.

| Input | SHA-256 |
|---|---|
| Dataset_2024.xlsx | `6795c6636ac6f5f610ec3231826e71166918f06b7835cd32af66e5f4867846fb` |
| zenodo-10814860.json | `4601f29ea419d88730c195ff06bbd2b2a418c9b35f6557febfea5eded241799b` |
| workbook-rows.csv | `b3ac3172aada2019d3871263da854a04691fef018781afaf87778d5361f1d4be` |
| localities.csv | `a7d394b82ff301501e431b150ae7cb1d32eb2901d5351c95dddeb523d98ec7dc` |
| reported CSV | `0ac8319c9adb39379ac6d9669fc2912f81f50b666bb0a6dc8283a67c0ce93234` |
| fitting CSV | `8f4a996ee32fca3b9fbf7804c5f63ddecc0799256e8052d067d6e14590e72535` |

Form connected components of all 123 accepted UTM 33N positions using links ≤1,000 m, labelled by minimum source ID. Withhold each entire group with at least one paired target. The 15 groups are 5, 14, 31, 32, 37, 94, 98, 101, 108, 115, 121, 162, 307, 312 and 315. Group 94 holds 23 of 37 targets. All others hold one each. Score only the paired targets. Predict without a component at the target. Verify the split and invariance to changes of held thicknesses. Use projected km relative to the registered summit for the development models. Archive radius, bearing and support.

Keep only sums beyond or at 13 km in masked training. Inside 13 km (37, 108, 115, 116, 117, 121, 312, 315 before withholding), reveal main alone, ash alone or main for grid bearings clockwise from north below 60° and ash elsewhere. The last mask confounds sector with component by design. Compare each to withholding the proximal readings altogether, taking visible readings as totals, and learning only that totals meet these limits (an imposed threshold experiment). Also forecast with all training pairs revealed, with all their sums alone, and with all 123 reports outside the group at face value. For the last two include a separately refitted released wrapped field with default training direction and observation predictions. These comparisons change available information or field family.

## Matched spatial laws

All logs natural. At position **x**, let r be radius, h = log((5+r)/20), d = **x**/(5+r), and R be the Gaussian correlation at length 6 km, exp(−distance²/72). Use independent Gaussian processes U and Z with means log(30) − 1.25h and m = log(4) ± 0.8h. Use

- Kᵤ = 0.7² + 0.45² hhᵀ + 0.8² ddᵀ + 0.55² R + 0.28² I.
- K𝓏 = 0.6² + 0.9² R + 0.6² I.

Scalars here denote shared intercept variance. The diagonal term represents within-site variation between recorded profiles at the same coordinates. These are working priors for recorded values, with no invented instrument errors. The minus sign favours broader late ash, plus favours broader main. Compare each assignment with a single survey-wide equal prior mixture updated by training likelihood. Also halve all Z standard deviations and repeat the mixture comparison. Do not tune to scores.

1. **Cumulative.** Use U as log total.
2. **Fractions.** Let p be logistic(Z). Set main and ash to exp(U) times p and 1−p.
3. **Joint.** Let w be logistic(m). Set log main to U + log(w) + (1−w)(Z−m) and log ash to U + log(1−w) − w(Z−m). Both are spatial Gaussian fields, correlated through common thinning and distinct departures. Sum in cm in every draw. Both constructions have log ratio Z and agree to first order at m. Differences at large departures from m are intentional.

For scalar observations use the density in log cm. Invert the observation to U at each proposed Z. A pair also fixes Z and uses unit Jacobian in log coordinates. Integrate missing Z with Gaussian importance sampling around a nonlinear least-squares mode, retaining the full density ratio and normalizing constants. Draw each marginal target conditional on training fields. Use sequential truncated Gaussian integration for thresholds. Keep joint draws of the two fields at a target. No joint prediction of a survey count. Verify identities, a one-dimensional integral and a Gaussian limit before field scoring.

## Numerical and scientific criteria

Use scrambled Sobol nets (seeds 472 and 2024, 8,192 and 16,384 draws per assignment respectively). Check each comparison on both, including predictions from the fitted wrapped mixtures. Report the larger run. Require effective weight count ≥1% of draws, absolute change ≤0.01 for each group-weighted mean CRPS and ≤0.05 per target (log total and log ratio). If needed repeat an affected panel with independent nets of 32,768 and 65,536 (seeds 1472 and 3024). Mark failures unresolved, retain original diagnostics and withhold any affected conclusion. Do not exclude hard targets.

Primary score is CRPS on recorded log total, averaged first by geographic group, then equally across groups. Also report section weights, signed log median error, absolute error, central 90% coverage and log main/ash ratio scores. Inspect group contrasts and stability to dropping any one group from scoring, particularly Nola and the sole distant site. Folds share training data.

Advance the joint mixture for totals here only if it beats **each** of the fraction mixture, threshold, point and omission controls by ≥0.02 mean log-total CRPS in both single-unit masks, retains the direction of advantage under section weights, each group deletion, each fixed assignment and tighter shrinkage, and loses at most 0.10 in group-weighted coverage versus fractions. The 0.02 margin is a working resolution for this survey. Treat smaller gains, reversals and the sector mask as diagnostic. Consider split performance separately. A new independent field test would still be needed.
