# Steered Phase Shapes for one fallout field

[Catalog](../../eruptions/README.md) · [Four volume estimates and held-out scores](../../comparisons/principal-volumes.csv)

Use `tephra-isopachs fit ERUPTION --output results/new-fit` to fit one thickness field for the registered fallout target. The fitting CSV defines its deposit scope. Treat a phase-only survey as a field for that phase. Joint reconstruction of phase registers continues to use the [joint methods](joint-phases.md).

## Fitting and support

[Phase Shapes](phase-shapes.md) estimates each contour from the input locations and thicknesses. [Steering](phase-transport.md) can rotate its axis with distance, and [flank thinning](phase-flanks.md) limits unsupported lateral spread. The [narrow-crest correction](phase-continuation.md#narrow-plumes) applies when repeated observations support it. Review the three map scales alongside the station conflicts and contour metrics.

Thicknesses and bounds determine the shape, amplitude and thinning calibration, including the soft penalties on amplitude and slope. The median field is integrated over Earth for bulk volume. The three thickness–area estimates use supported ranks from the same grid. The standalone publication fit takes no external volume target. [Regional Reach](regional-flanks.md) is available as a second candidate.

Reported minima enter at their recorded thresholds and may establish spatial support. Upper bounds retain their inequalities, and ranges retain both endpoints. The field requires at least eight distinct positive or interval sites, with the common geometry check. Holdouts with insufficient training support retain their split IDs and observation counts. Score summaries use the folds with supported predictions.

## Uncertainty and comparison

For each training set, fit up to four leave-one-geographic-block-out Steered fields. The training field and these four deletion fits form a log-thickness mixture. The training field receives 60% of the weight when deletion fits are available, and the remaining weight is shared equally. Each component has fitted-offset variance `ln(2)^2 / n`, with `n` the number of positive or interval locations. The mixture is recentered on the training field's log thickness. Pointwise quartile surfaces reflect the sensitivity to this spatial deletion design. Their integrals give no joint volume interval.

For bed predictions, add scatter estimated from exact-thickness residuals on the internal deletion blocks and the supplied observation variance. The default scale is the fitting likelihood's `ln(2)`. With at least six distinct exact sites in the deletion tests, use the median absolute site residual divided by the standard-normal 75th percentile, at a minimum of `ln(2)`. Check external held-out coverage by design and evidence type.

Measured point loss is the mean absolute natural-log thickness difference. Withheld minima count as exceedance events, with separate log scores for upper limits and ranges. Reports identify coverage, field conflicts and integration warnings. Use `--model angular-reach+regional-flanks` for a separate Regional Reach fit.

## Catalogue checks

Across 3,490 exact observations in the 63-eruption edition, the in-sample mean absolute log error is 0.482 for Steered Phase Shapes and 0.533 for Regional Reach. On paired, supported geographic holdouts the measurement-weighted negative log score is 2.116 for Steered and 1.364 for Regional Reach. Nominal 95% coverage is 90.1% and 93.2%, respectively. On the outer band, those scores are 1.693 and 1.524, with 92.0% and 94.0% coverage. Scores are development checks. The holdout packets identify the 21 training splits with insufficient support for a Steered fit.

Removing the volume target makes estimates sensitive to the inferred thinning outside the survey. Aira and Sakurajima Satsuma have broad extrapolated tails and provisional volume estimates. Check the mapped support, valid contour ranks and the alternative estimates alongside each whole-Earth integral.
