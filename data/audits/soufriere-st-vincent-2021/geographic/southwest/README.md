# Which southwest measurements change the St Vincent forecasts?

**The same three training locations move the forecasts in opposite directions.** On twelve fixed targets, adding S1 48, 74 and 75 to 41 shared training sites raises the mean absolute log error of U1 from 0.792 to 1.663. For U2 the error falls from 1.316 to 0.579. At site 67, for example, the U1 median drops from 0.588 to 0.133 cm for a 2 cm bed. The U2 median rises from 1.187 to 2.685 cm for a 5 cm bed.

This is an exploratory diagnosis of the [principal holdouts](../README.md). We knew those results when setting the [design](DESIGN.md), registered with both trained and protected station numbers and their geometry at `5fbc488264876d03c3670bce2b3eefb5ace0f960`. The new runs change training membership. They reuse observations across tests, across nearby sites and between units of the same deposit. The exercise does not establish the cause of the thickness differences, select a new model or estimate a volume. The [source editions](../../PROTOCOL.md) and their principal runs remain separate. These results are outside the 29-case comparison.

![Matched intervals and state means for the two units](diagnosis.png)

## What changed between the original holdouts?

First compare only sites withheld in **both** release folds of the same unit. Set aside the additional targets for this contrast. All errors below use the predictive median of a preserved bed at the held-out site. A positive bias means overprediction. Width is the mean natural log of the ratio of upper to lower predictive endpoints. The proper interval score penalizes both width and misses.

| Unit and training set | Train | Matched targets | Mean absolute log error | Bias | Inside 95% | Width | Interval score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| U1 common sites only | 42 | 12 | 0.712 | −0.016 | 12 | 7.633 | 7.633 |
| U1 quadrant 2 | 44 | 12 | 0.768 | −0.138 | 12 | 7.608 | 7.608 |
| U1 geographic 0 | 45 | 12 | 1.649 | −1.541 | 3 | 2.593 | 28.307 |
| U1 union | 47 | 12 | 1.659 | −1.553 | 3 | 2.583 | 28.639 |
| U2 quadrant 2 | 45 | 17 | 2.233 | −2.233 | 7 | 4.666 | 10.300 |
| U2 geographic 0 | 53 | 17 | 0.185 | −0.064 | 17 | 2.118 | 2.118 |

**U1.** To the 42 common training sites, quadrant 2 adds 10 and 62 in the east. Geographic 0 adds just 48, 74 and 75 in the southwest. The union includes both additions. Averaging over inclusion and omission of the eastern pair, the three southwest sites raise mean absolute log error by 0.914. The average effect of the eastern pair is +0.033. All nine misses in the geographic fold are high observed values. The quadrant intervals cover every target, but their individual upper endpoints are **591 to 4,204 times** the lower ones. Their geometric mean span is about 2,014×, against 13× for the geographic fold. Complete coverage here offers little precision.

All twelve U1 targets are at radii 3.30–6.24 km, inside the training range in both cases. With the three southwest stations the mean distance to the nearest training location falls from 5.64 to 1.81 km. The mean smallest azimuthal separation falls from 85.5° to 8.8°. Yet eleven of the twelve remain outside the projected training hull. The three closer sites give a narrower prediction that misses much of this sector. Purely radial extrapolation cannot explain these misses.

**U2.** To the 45 quadrant training sites, geographic 0 adds **eight** southwest sites (4, 48, 67, 72, 74, 75, 76, 77). The geographic buffer excludes 71. This is a different and more distal set of seventeen targets. Three extend beyond the largest training radius in both fits. Mean nearest distance falls from 8.99 to 4.64 km and mean smallest azimuthal separation falls from 72.1° to 6.5°. Sixteen of the seventeen are still outside the geographic training hull. Here narrower intervals accompany better median predictions.

The full release folds use 14 and 15 U1 targets, 17 and 26 U2 targets respectively in geographic and quadrant order. [All state summaries](states.csv) include these as `full`. The matched results retain only the intersections. These site means are different from the equal-fold means in a principal report.

## What happens on identical masks in the two units?

Remove the unit-specific non-southwest locations (69 for U1 and 23, 70 for U2), set aside 10 and 62, and hold out the twelve U1 intersection sites in **both** units. This leaves 41 common training locations. Add every combination of the following groups.

| Group | S1 samples | Radius, km | Azimuth clockwise from north | U1, cm | U2, cm |
| --- | --- | --- | --- | --- | --- |
| O | 10, 62 | 3.93, 2.52 | 116.5°, 119.1° | 3, 7 | 5, 7.5 |
| D | 48 | 4.33 | 263.6° | 0.2 | 4 |
| P | 74, 75 | 1.78, 1.47 | 237.0°, 235.2° | 2, 5 | 12, 12 |

For each group, compare inclusion against omission holding the other two at each of their four settings. The contrasts below average over those settings and weight the twelve locations equally. Each cell is a **change**, with positive errors and scores indicating worse predictions. Negative width indicates narrower intervals.

| Unit | Added group | Mean absolute log error | Signed bias | Negative log density | Coverage fraction | Width | Interval score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| U1 | O | +0.062 | −0.097 | +0.097 | 0.000 | −0.046 | +1.009 |
| U1 | D | −0.091 | −0.059 | +2.337 | −0.458 | −3.790 | +14.294 |
| U1 | P | +0.918 | −1.216 | +1.149 | −0.292 | −1.231 | +7.018 |
| U2 | O | +0.051 | −0.051 | +0.113 | −0.021 | +0.070 | +0.221 |
| U2 | D | −0.562 | +0.562 | −0.658 | −0.062 | −1.538 | −1.320 |
| U2 | P | −0.223 | +0.223 | −0.359 | +0.021 | −0.750 | −1.078 |

The effect of D in U1 **changes sign**. Adding it without P increases the median error by 0.670 or 0.750. Adding it with P reduces the error by 0.847 or 0.938. In all four comparisons D narrows the intervals and increases the proper interval score by 11.47–17.19. Reporting just the average −0.091 would obscure both the interaction and the deteriorating uncertainty forecasts. With D and P held apart it is also clear that three locations cannot be treated as one equivalent local average.

P worsens U1 median errors in 42 of 48 paired site and setting comparisons. Averaged over settings, only 36 and 37 improve, two thin beds with nearby grain-sampling locations. In U2 every one of the 48 comparisons improves for P and every one improves for D. None of these counts represents 48 independent field tests. Across all eight masks, U2 minus U1 averages −0.775 in absolute log error. The two units have the same sampled positions in each comparison. Their encoded responses and their fitted distributions still differ. Angular support alone is insufficient to explain the contrast.

## Scope and cautions

The [map audit](../../MAPS.md) records a possible 3.5 cm U2 label at 48 and an overlapping U1 colour mark near 50 cm at 75. The latter is well above the U1 maximum in S1. At both sites we keep S1. The [source audit](../../../../sources/soufriere-st-vincent-2021/README.md) finds inversion CSV loadings one tenth as large as S1 for U2 entries 71–77, affecting both training sites and protected targets. Printed and PEST values agree. None of these transformations has been applied here. See also the [western shore](../../COAST.md) caveats at 4 and 76, [surface and rain evidence](../../CHRONOLOGY.md) at 3, the excluded grain duplicates and [survey overlap](../../survey-overlap.csv). No target in these 22 masks has training within 250 m. More distant sites can still share accessibility, preservation, measurement practice and source assumptions.

Sensitivity to local observations need not imply a bad observation, real directional thinning, a misplaced vent or a particular model defect. A refit changes the posterior over regional fields as well as the predicted residual at each site. These results compare held-out preserved thickness. Keep the [regional and tail warnings](../README.md) for volumes, including infinite-plane divergence of **both** principal power laws. Neither a wide conditional interval nor a local gain justifies carrying the predicted surface of preserved beds across the ocean.

## Data and reproduction

* [Rosters](rosters.csv) identify Table S1 numbers and exclude all common test sites from each corresponding training set. O, D and P in a job name take value 1 for inclusion. [Support](support.csv) uses WGS84 forward azimuth and geodesic distance from the registered PEST origin, with nearest distance to the training set computed separately. Hull membership uses the release equal-area plane. `decision_test` links to a prior admission concern where one applies.
* [Raw posterior results](fits.json) retain engine identity, numerical screening, the order of training lines and all 288 held-out predictions. The four original fold replays reproduce the scores, predictive CDFs and both medians in the [archived principal forecasts](../source.json) within absolute and relative tolerances of 10⁻⁸. All 22 masks used the local-direction v6 continuation and passed the numerical checks. The first setup attempt stopped before fitting because it assumed CSV line order. The release loader orders observations by projected coordinates. We check all row identities and require exact release order in each replay, with no change to the registered membership.
* [Predictions](predictions.csv) distinguish the regional `primary_cm` median from the preserved-bed `bed_cm` median. The latter uses the posterior predictive distribution for a new observation with the specified log observation error. Errors use log(prediction / observation). Negative log density is evaluated for the observed natural log thickness. For a central predictive interval [L, H] and observed thickness Y, all in cm, score = ln(H/L) + 40 max(0, ln(L/Y), ln(Y/H)). The CDF is the probability at or below Y. Rows outside the paired comparison are marked `in_contrast=0`.
* [Paired changes](paired.csv) give all 449 site comparisons. [Effects](effects.csv) gives all 37 after-minus-before contrasts and ten summaries across settings, including U2 minus U1 on each common mask. An empty `before` identifies an average over settings. [Receipts](checks.json) pin the fit and result bytes. The graphical comparison is derived from these data.

From the repository root with the project dependencies installed, verify the plan, numerical archive, calculations, plot and tests without any new optimization or integration.

```sh
python -m benchmarks.st_vincent_southwest_design
python -m benchmarks.st_vincent_southwest_fit
python -m benchmarks.st_vincent_southwest
python -m benchmarks.st_vincent_southwest_plot
python -m pytest -q tests/test_st_vincent_southwest.py
```

To repeat the numerical work, use the same release code and asset manifests. The current audit code and registered records remain in the checkout. A separate, empty directory receives the older engine and per-job checkpoints. This comparison does not require any unpublished principal fit directories.

```sh
repo="$PWD"
engine=$(python -c 'import sys; print(sys.executable)')
work=$(mktemp -d)
mkdir -p "$work/release"
git archive 6760597b19909550764943401e9cfb32dd9c3ef4 \
    'src/*.py' 'src/empirical_isopach/assets/*.json' data/datasets.json |
    tar -x -C "$work/release"
(
    cd "$work/release" || exit 1
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    PYTHONPATH="$repo" "$engine" -m benchmarks.st_vincent_southwest_fit --work "$work/numeric"
)
```

Repeat with the same `--work` path to verify and reuse each completed job. The run compares the assembled numerical archive byte for byte, a stricter test than the forecast replay tolerance. A change in processor, numerical library or runtime may require investigating floating-point differences before any reuse. Plot byte checks also depend on the font and rasterizer. The analysis and plot commands accept `--write` to regenerate the derived files only.
