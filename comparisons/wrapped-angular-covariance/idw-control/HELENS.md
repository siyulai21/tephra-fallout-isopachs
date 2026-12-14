# Mount St. Helens, two survey editions at shared sites

**Post-comparison diagnosis, 14 December 2026 UTC.** Directional underprediction and a reversal against the local controls were visible before this follow-up. Preserve the [original registered comparison](PROTOCOL.md) as written. This secondary audit asks whether the same measurements were harder to predict in the revision, and whether the pattern is confined to very small training sets, extrapolation or sharp measured differences.

## Planned contrasts for the follow-up

1. Require the same 180 evidence IDs, coordinates and measurements in the two input tables. Compare the published positive measurement targets by design and station. Classify membership changes at each station, specifying the measured trainees removed, retained and added, and count separately any new USGS minimum or interval trainees. A common numbered fold can contain different sites. Report test-only additions separately.
2. Compare absolute natural log errors of the archived bed median, arithmetic and geometric controls on the common measured sites. Each matched station gets one vote within its design. The original analysis gives folds equal weight. Keep both summaries accessible. Also compare the control restricted to training on measured-class records. The wrapped predictions are unchanged across control training policies.
3. Use the revised training sets to separate the support diagnostics from the prediction errors. Record nearest distances to any trainee and to any trainee in the measured class by WGS84 geodesic. Use the existing predeclared training count (<15), fitted point hull, radial envelope and strict twofold difference. The nearest measured trainee serves as a local comparator. A target differing from that neighbour by over a factor of two has a contrasting reading, without implying a transcription or model error. Preserve the actual distances and depth ratios. A nearest neighbour can be remote. Use distance quartiles within each design as a descriptive check. The quartiles use only distances and apply across folds. Describe support at both close and remote examples. No tuning of a selection threshold or of a forecast.
4. Keep each fold pairing visible. These tables do not refit the model. A comparison across releases cannot isolate the effect of the 26 additions because geographic blocks, training buffers, distal cutoffs and implementation hashes can change.

## What changed in the released forecasts?

[Matched targets](helens-matched/targets.csv) · [Training changes](helens-matched/folds.csv) · [Station-weighted results](helens-matched/summary.csv) · [Revised edition](additional/mount-st-helens-1980-220e8829c503/) · [Field audit](../../../data/audits/mount-st-helens-1980/reinspection/README.md)

The revised [survey](../../../data/inputs/mount-st-helens-1980-reinspection-fitting.csv) preserves every record in the [original table](../../../data/inputs/mount-st-helens-1980-durant-2009-fitting.csv), with every original cell identical. The 26 new sites comprise 20 minima and six intervals. **No new target encoded as a measurement enters these comparisons.** The measured class includes estimated thicknesses, including several [converted from loading](../../../data/audits/mount-st-helens-1980/reinspection/loading/README.md) with a shared calibration. A site counts once under each design in the following table. Each number is mean absolute natural log error. Lower is better. Revised-only distal sites are existing observations that newly enter the test set.

| Design and common target set | Sites | Earlier bed | Revised bed | Earlier geometric IDW | Revised geometric IDW | Revised bed below half |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Geographic, all | 180 | 1.208 | 2.050 | 1.052 | 1.047 | 99 |
| Geographic, same numbered fold | 144 | 1.317 | 2.352 | 1.116 | 1.124 | 89 |
| Geographic, changed fold | 36 | 0.771 | 0.845 | 0.797 | 0.736 | 10 |
| Quadrants, all | 180 | 3.312 | 3.194 | 1.515 | 1.479 | 168 |
| Distal, both editions | 45 | 1.497 | 3.757 | 0.953 | 1.281 | 42 |
| Distal, revised only | 7 | — | 2.156 | — | 1.370 | 6 |

**Consequence for the case interpretation.** The revised map's bed predictions fall below half the measured reading at 42 of 45 distal locations tested by both editions, up from 27. The additional seven distal targets are easier on average. At 38 of 40 shared distal stations with an adjacent field reading within a factor of two, the revised prediction is still below half. That check uses the nearest other station in the complete original field table, which can itself be a test location. The forecast had no access to that observation when it was withheld. The pattern is consistent with inadequate extrapolation of the sampled distal lobe. A single local transcription discrepancy is an insufficient explanation. Some Montana values depend on a shared conversion from loading, so systematic measurement error remains possible.

The [main comparison](README.md#separate-editions) assigns equal weight to scored folds. That gives 2.144 geographically and 2.976 for quadrants in the revised case. The station-weighted means above answer a different question. The original 45 distal targets form a subset of the revised 52. The seven newly tested observations previously in training are JD21, JD_UNKNOWN3, JD_UNKNOWN4, SW282, SW328, SW344 and SW356. Even on the common 45, the median distance to the nearest measured training observation rises from 223.2 to 293.7 km as these seven disappear. *All* revised distal targets are outside the training convex hull and beyond its maximum vent distance. The revised distal fold has 128 trainees in the measured class, 20 minima and six intervals. It is large in count and weak in far-field coverage.

### Geometry and nearby readings

Geographic folds contain 128–151 measured trainees. No geographic training set has fewer than 15 eligible positions. Support in the two tables below refers to the revised release. Radial and hull categories use fitted points, including minima. Nearest-neighbour comparisons use the measured class only. The quantities here overlap. For instance a target can be outside the hull, below the radial range and have a nearby contrasting reading.

| Geographic support | Sites | Median nearest measured trainee (km) | Bed error | Geometric IDW error | Bed below half |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inside hull | 92 | 49.1 | 0.846 | 0.785 | 25 |
| Outside hull | 88 | 95.7 | 3.310 | 1.320 | 74 |
| Below radial range | 27 | 20.1 | 2.334 | 0.843 | 23 |
| Within radial range | 102 | 50.8 | 1.201 | 0.975 | 27 |
| Beyond radial range | 51 | 294.3 | 3.598 | 1.298 | 49 |
| Nearest trainee within a factor of two | 81 | 39.9 | 1.219 | 0.646 | 34 |
| Nearest trainee differs by more than twofold | 99 | 63.9 | 2.731 | 1.374 | 65 |

| Geographic quartile of distance to nearest measured trainee | Sites | Median distance (km) | Bed error | Geometric IDW error | Bed below half |
| --- | ---: | ---: | ---: | ---: | ---: |
| Closest | 45 | 15.6 | 0.656 | 0.581 | 15 |
| Second | 45 | 35.7 | 2.271 | 0.864 | 20 |
| Third | 45 | 69.0 | 1.547 | 1.386 | 23 |
| Farthest | 45 | 295.9 | 3.727 | 1.355 | 41 |

Distance alone does not predict the difficulty. Errors need not rise monotonically. For example, in the geographic test WH6 is 7.34 km from measured trainee CAREY60 and the revised model predicts 1.17 cm at the 1.70 cm site. Mossyrock is 50.2 km from the nearest measured trainee, RBW-033. The forecast is 9.55 × 10⁻⁹ cm against a 0.30 cm reading, while geometric IDW predicts 3.53 cm. The two errors have opposite signs. Mossyrock and Morton are the only original northwest-side town observations in their quadrant fold. [Field evidence and positioning checks](../../../data/audits/mount-st-helens-1980/reinspection/README.md) qualify both. These extremes warrant inspection of bearing extrapolation and local event attribution.

The Montana station TB28 illustrates a different mechanism. It reports 0.12 cm. TB29 is 9.68 km away with 0.08 cm. Both enter the revised distal test. The nearest measured trainee for TB28 is then JD1 at 291.2 km with 0.003 cm. The revised bed prediction at TB28 is 0.000224 cm. Geometric IDW gives 0.451 cm. Interpolating among available stations misses the lobe in the other direction. TB28 and TB29 have related loading-derived estimates. Agreement between them is evidence of a local trend conditional on the field conversion.

For **quadrant 0**, only eight measured observations and four reported minima train the revision. That fold alone contains 169 measured holdouts with median nearest measured training distance 233.0 km. It misses low by more than twofold at 160 sites. The remaining two scored folds contain 11 measurements and train on 167 or 178 measured-class records. Even there the revised bed is below half at eight of 11. One quadrant includes only Morton and Mossyrock as measured-class targets. Their mean absolute log error falls from 6.419 to 2.649. One cannot diagnose direction from the headline change alone.

### Why the archived difference cannot isolate the cause

The geographic split uses recursive spatial medians and buffer exclusions. The test label changes for 36 sites. Even the 144 stable labels have different measured training masks. For the 45 measurements staying in geographic fold 3, 128 original trainees remain, seven drop out and 26 additions enter. For 29 measurements staying in fold 0 the original 133 measured trainees remain, another 18 original measurements enter and four additions enter. The [fold ledger](helens-matched/folds.csv) gives the exact IDs for all transitions. Quadrant 0 and 3 retain the same measured trainees in both releases. Quadrant 1 gains one. The archived engine hashes also differ, even though both reports identify the all-site `wrapped-angular-dilution-v3` model.

A [separate exploratory intervention](HELENS-PROTOCOL.md) fixes the revised masks and software while deleting and restoring the eligible additions. The [paired refits](FIXED-MASK.md) give geographic error 1.766 → 2.144, quadrant error 3.825 → 2.976 and distal error 1.876 → 3.541. The large deterioration in geographic fold 3 and the distal test concerns 51 shared targets out of 52 in each test. This estimates the combined effect of adding the eligible records under the signed observation policy. It cannot establish a physical causal mechanism for the eruption.

### Reproduce the station comparison

From the repository root use

```sh
d=comparisons/wrapped-angular-covariance/idw-control
python "$d/helens_match.py" --verify
python -m pytest -q tests/test_idw_control.py
```

[helens_match.py](helens_match.py) reads the original and revised receipts and pair archives, checks every measurement and fold's identity, and measures distances independently using WGS84. It accepts `--archive PATH` for a signed copy of the revised **206** release if that changes later. The [historical bundle](baseline/README.md) recovers the **180** holdouts without requiring them to be the active case. Omit `--verify` to regenerate. The CSV columns ending `below_half` and `above_twice` are counts here. The main control's corresponding columns are weighted fractions. Distance quartiles use inclusive linear interpolation of positions 0.25, 0.50 and 0.75 across all revised measured targets in a design. A tie at a boundary enters the lower quartile. The seven revised-only distal targets enter the quartile calculation and have separate scores.
