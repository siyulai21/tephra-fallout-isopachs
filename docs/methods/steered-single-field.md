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

The two fits use the same accepted inputs and geographic, distal and directional partitions, matched by input and split hashes against the [previous Regional Reach edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/912b649b760d9f29d3045a90ea0bee73125154c6/eruptions). The paired negative log scores and 95% coverage below weight exact held-out thicknesses equally. Lower log score is better.

| Holdout design | Scored folds | Exact readings | Regional log score | Steered log score | Regional 95% coverage | Steered 95% coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Geographic blocks | 220 | 3,473 | 1.364 | 2.116 | 93.2% | 90.1% |
| Outer distance band | 59 | 996 | 1.524 | 1.693 | 94.0% | 92.0% |
| Directional quadrants | 166 | 2,992 | 1.779 | 2.686 | 92.3% | 79.1% |

Of 524 folds, Steered could fit 503. The 21 unsupported training folds span 12 cases and would score another 17, 5 and 456 exact readings in the three designs, respectively. Regional Reach scored those readings with mean log scores of 1.298, 1.475 and 3.193, respectively. The unsupported folds remain in each case's signed split and fold records. Another 58 supported folds contain bounds only. The table describes thickness measurements. Bounds have their own scores in the case reports.

Across 3,490 exact observations, pooled in-sample absolute log error was 0.482 for Steered and 0.533 for Regional Reach. Steered improved in 32 of 61 cases with exact thicknesses. In the outer distance band, Aso-4 and Mount St. Helens improved from 1.335 to 1.051 and 1.675 to 0.904 in absolute log error. Coverage and log scores favor Regional Reach across all three holdout designs. These comparisons use development data and support no claim of predictive superiority for Steered.

## Matched geological review

The founder confirmed visual review for the promotion. We compared the two signed fields at the proximal, intermediate and full-deposit scales for all 63 eruptions, with common stations, thickness levels and frames. Full-contour diagnostics also check 0.1, 0.25 and 0.5 cm outside the display frames. Most signed grids have 193 radial nodes and 240 bearings. Regional used 720 bearings in two cases. Steered used 720 bearings in two cases and 1,440 in one, with 385 radial nodes in two cases.

| Complete contour checks | Regional Reach | Steered Phase Shapes |
| --- | ---: | ---: |
| Resolved levels at or above 1 cm, of 372 matched levels | 358 | 356 |
| Resolved levels below 1 cm, of 189 matched levels | 189 | 186 |
| Inward bends of at least 20° at the 2% scale, standard / thin | 20 / 13 | 0 / 0 |
| Inward bends of at least 45° at the 2% scale, standard / thin | 3 / 1 | 0 / 0 |
| Outward bends of at least 90° at the 5% scale, standard / thin | 25 / 25 | 12 / 15 |
| Resolved levels with multiple loops | 5 | 0 |

The [geological screen](contour-naturalness.md#when-to-withhold-a-recommendation) flagged neither method at the checked levels at or above 1 cm. Some missing levels exceed the fitted peak. Three of Steered's thin levels run to the antipodal chart rim. A lower bend count can reflect over-smoothing, and an open thin contour signals unsupported extrapolation.

- Vesuvius 1631 retains an eastward elongated 4 cm outline. Its area in sectors with no sites falls from 13.7% to 4.0%, chiefly as the southern footprint contracts. At Spurr, the 1 cm area in empty sectors drops from 28.4% to 14.8% while the northern reach remains close to 38 km. The longer 0.1 cm line and the lack of exact bed thicknesses still qualify Spurr's volume. [Vesuvius](../../eruptions/vesuvius-1631/README.md#primary-reconstruction) · [Spurr](../../eruptions/spurr-1992/README.md#primary-reconstruction)
- At Aso-4 the proximal contours remain centred near the vent, and the 2 cm outline bends northeast and reaches farther offshore. At Mount St. Helens the 1 cm line extends from 448 to 467 km in the chart while following the eastern sampling corridor. Steered connects the inner and distal fields more smoothly and removes separate high-level patches present in Regional. Some distal measured beds remain outside the reconstructed 1 cm footprint. [Aso-4](../../eruptions/aso-4/README.md#primary-reconstruction) · [Mount St. Helens](../../eruptions/mount-st-helens-1980/README.md#primary-reconstruction)
- Steered draws broader thin tails for Aira, Sakurajima Satsuma, Taupō, B-Tm and Novarupta. Aira's 0.1 and 0.25 cm and B-Tm's 0.1 cm contours reach the chart rim. Satsuma's 0.5 cm maximum chart radius grows from 346 to 1,936 km. Aira, Satsuma and Taupō place 87%, 93% and 93% of integrated volume beyond their farthest accepted station, respectively. These extensions lack field support. The associated case estimates remain provisional. [Aira](../../eruptions/aira-osumi/README.md#primary-reconstruction) · [Satsuma](../../eruptions/sakurajima-satsuma/README.md#primary-reconstruction) · [Taupō](../../eruptions/taupo-232/README.md#primary-reconstruction) · [B-Tm](../../eruptions/b-tm/README.md#primary-reconstruction) · [Novarupta](../../eruptions/novarupta-1912/README.md#primary-reconstruction)
