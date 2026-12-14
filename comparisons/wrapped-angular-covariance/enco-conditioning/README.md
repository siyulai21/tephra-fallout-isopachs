# Grouped conditioning of bounded observations

[Original plan](design.md) · [Integration criteria](integration.md) · [Separate Chaitén control](chaiten-328/README.md) · [Reproduce](reproduce.md) · [Implementation](../../../src/empirical_isopach/models/wrapped_angular/batched.py)

**Sharing covariance calculations reduced the cost of fitting many transport shapes with the same interval and upper-limit observations.** Gains varied substantially by survey. A group of 32 Bunmei proposals ran about 23 times as fast, compared with 1.26 times for Mazama. In full posterior comparisons on the same machine the integrated solver preserved every checked draw assignment. Agreement on this computation does not establish the adequacy of the posterior approximation. The [Pirehueico analysis](../enco-tilt/pirehueico.md) documents severe loss of expected volume during screening and sampling.

## What changes

Each covariance group shares the point-observation covariance and the conditional event factor for all transport shapes. The integrated solver reuses those factors and evaluates up to 32 shapes together. It preserves individual damped expectation-propagation updates and removes each shape from the active block at its own stopping iteration. A shape does not acquire extra iterations because its neighbours converge slowly. The solver restores the screened likelihood order before computing posterior probabilities, applying the retention floor and drawing corrected interval readings. The block size shrinks for large event matrices. The reference path remains available for direct comparison.

The operational solver uses the scalar routine for survey fits with zero or one bounded observation and for singleton groups. This retains the point-only and single-event shortcuts. The group timings below include gathering and restoring indices, which has a measurable cost in small workloads.

## Seven survey checks

The table gives the number of sites, interval and upper-only rows, shapes passed to the expensive conditioning stage, size of the most populated covariance group, and ratios of scalar to integrated CPU seconds for subsets of that group. Each ratio divides the two medians over three repeats in one interpreter. A ratio below one means that the integrated call took longer. The timed block does not include the prior screen, sampling, mapping or total-volume integration.

| Survey | Sites | Intervals | Upper only | Selected | Largest group | 1 shape | 8 shapes | 32 shapes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Enco | 42 | 0 | 0 | 41,292 | 610 | 1.20 | 0.65 | 0.75 |
| Pirehueico | 30 | 3 | 0 | 49,850 | 589 | 1.37 | 8.24 | 15.71 |
| Hudson | 123 | 1 | 0 | 10,958 | 456 | 0.79 | 1.25 | 0.58 |
| Bunmei | 113 | 5 | 3 | 9,140 | 512 | 1.01 | 3.91 | 22.83 |
| Calbuco | 205 | 60 | 0 | 962 | 281 | 0.99 | 2.60 | 2.81 |
| Tajogaite | 282 | 0 | 0 | 3,752 | 246 | 0.80 | 0.83 | 0.79 |
| Mazama | 304 | 29 | 96 | 1,637 | 175 | 1.10 | 1.24 | 1.26 |

The [reference and prototype comparison](groups.csv) includes the one-time construction and screen cost in a separate column. The [integrated comparison](backend-groups.csv) times three methods in rotating order, including fresh conditional geometry. The most populated group is a fixed workload probe. Its ratio cannot be applied to the entire survey. The two timing runs occurred under varying contention. For example, the same integrated scalar fallback at Hudson can be slower in one block and faster in another. Differences in those very short calls provide little evidence of a speed gain.

### Complete fits and mapping cost

The earlier [paired prototype study](pairs.csv) measured all-site posterior calculation, including the independent-marginal screen, proposals, second weight floor, importance correction and covariance preparation. It alternated call order over three repeats, verified per-method array fingerprints across repeats and used the same continuation in both calculations. The prototype reconstructed it from coordinates during its timed call. The scalar call received the continuation already constructed.

| Survey | Scalar CPU seconds | Prototype CPU seconds | Ratio of medians |
|---|---:|---:|---:|
| Hudson | 5.64 | 6.04 | 0.93 |
| Bunmei | 86.10 | 5.64 | 15.28 |
| Calbuco | 22.12 | 11.97 | 1.85 |
| Tajogaite | 4.57 | 4.65 | 0.98 |

These are complete posterior timings for the development implementation. The integrated implementation has different point solves and uses the scalar shortcuts. The [posterior replay table](posterior.csv) separately times a single prototype replay after the shared initial screen, including regional field assembly.

The [prediction measurements](blocks.csv) use the three original marginal quartiles, with no accelerated quantile solver. Each timing covers the local Gaussian mixture and 25th, 50th and 75th percentiles at 96 locations. At Calbuco a block took 0.21 CPU seconds near the vent and 0.53 near the antipode. At Enco the corresponding times were 2.34 and 6.98 seconds. Repeating such blocks over an Earth integration grid can cost more than fitting, even with many bounded observations. Whole-field simulation, contouring, repeated holdouts and plotting fall outside these timings. See the [separate quantile comparison](../enco-quantiles/README.md).

## Agreement and discrepancies

The review threshold for an array entry with reference value $x$ was $10^{-8}(1+|x|)$. The tables record maximum absolute errors and the largest discrepancy divided by this threshold. A review ratio above one would require investigation. Each changed discrete choice required a separate explanation.

1. **Conditioning states.** All 21 workload blocks had identical stopping iterations. Comparisons included both log evidences, residuals, site natural parameters, conditional offsets, event means and covariances, and the other arrays consumed by the importance correction. The largest absolute difference between the integrated and scalar proposals was $6.13\times10^{-12}$.
2. **Posterior replay.** The prototype matched all screened and retained counts and all sampler seeds and powers. The largest absolute discrepancy in component log thickness means at the 96 prediction probes was $3.45\times10^{-11}$. The largest change in full-mixture CDF at the baseline quartiles was $7.69\times10^{-14}$. Maximum total variation of normalized weights was $4.07\times10^{-12}$.
3. **One discrete discrepancy.** At Hudson, ten archived draw labels changed. An [independent trace](labels.csv) shows the current scalar replay makes exactly the same exchanges as the prototype. Each pair shares its covariance group and reach, has zero eccentricity, and exchanges only two equal-prior dilution labels. In this limit both attenuation laws are identical. The current scalar and prototype coefficients agree exactly for these ten draws. The archived and regenerated packets remain distinct.
4. **Production controls.** The [integrated posterior replay](backend-posteriors.csv) compares seven complete posteriors against the prototype. Calbuco also received a complete same-process scalar comparison. These check simulated logs, assignment IDs, correction diagnostics, coefficients, weights and predictions with and without observation noise. The CDF probes use the local mixture-weighted mean log thickness. All assignments matched. The largest component log-mean discrepancy was $7.41\times10^{-13}$ and the largest CDF difference was $3.39\times10^{-15}$.
5. **Numerical environment.** An initial exact comparison of the upwind variance vector stopped on last-digit differences in the published geometry, including $4.43\times10^{-14}$ at Bunmei, $4.06\times10^{-13}$ at Hudson and $1.08\times10^{-13}$ at Mazama. The replay preserves those discrepancies in its table and applies the specified continuous-value tolerance. Shape labels, modes, sampler settings and row order remain separate discrete checks.

These checks apply to the listed input versions, numerical environment, selected groups and prediction probes. The grouped solver does not change which observations or components enter the original screens. Its agreement with the scalar algorithm gives no independent evidence about calibration or physically credible extrapolation.
