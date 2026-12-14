# Production replay of the historical known deposits

**Ten of fourteen reference volumes fall inside the baseline production intervals.** The original short simulation included nine. The two alternatives include ten and eleven. A [fresh Monte Carlo check](../monte-carlo/conditional/) shows the apparent additional inclusion is sensitive to simulation error. All models miss a broad diffuse tail when supplied only local observations. On both survey layouts every interval excludes the larger reference total created by adding a compact lobe entirely between the observations.

The historical suite was used in model development. The [reconstruction](REFERENCE.md) traces its generators and independently checks all station arrays, field values and totals. It has **twelve station networks**. Each of two networks supports two different reference volumes at exactly the same measured sites. Two spatial grids and four contour levels turn the fourteen targets into 112 rows in the [old score file](../../known-volume.csv). Counting those rows separately as volume tests would inflate the evidence. The new [analytic designs](../DESIGN.md) address different questions.

## Which estimates changed?

The [short replay](small-draw.csv) matches the old score file byte for byte. It draws two populations of 128 coherent fields using seed 86243. The two fixed Sobol integrations evaluate the same fields. The production [volume replay](production.csv) instead uses the standard map integrals and whole-deposit draw refinements with seed 72821. Output intervals refer to quantiles of integrated coherent fields. The map estimate integrates the pointwise median. All 36 fits passed the production checks. The requested local-direction fit used local support only for the two turning-fan networks. The other ten fell back to crosswind-polar.

Baseline volumes in km³ are rounded for display. The narrow pass on the first multi-lobe network illustrates why the unrounded [receipt](production.csv) matters.

| Survey | Reference | Median map | Coherent median | Conditional 95% interval |
|---|---:|---:|---:|---:|
| Diffuse tail, local | 120.00 | 39.17 | 42.96 | **29.40–99.97** |
| Diffuse tail, distant | 120.00 | 122.23 | 123.73 | 111.33–138.09 |
| Two fans, local | 120.00 | 119.84 | 123.07 | 94.17–165.23 |
| Two fans, distant | 120.00 | 116.66 | 118.42 | 90.54–156.95 |
| Invisible sector 90 | 33.57 or **72.84** | 35.34 | 38.07 | 24.16–65.81 |
| Invisible sector 91 | 33.57 or **72.84** | 32.84 | 35.03 | 23.37–55.62 |
| Multi-lobe 90 | 52.42 | 78.25 | 85.40 | 51.60–448.93 |
| Multi-lobe 91 | 52.42 | 86.28 | 96.20 | **53.94–558.62** |
| Narrow eastern fan 90 | 52.38 | 54.93 | 55.62 | 46.77–77.10 |
| Narrow eastern fan 91 | 52.38 | 59.67 | 60.93 | 50.86–80.37 |
| Turning fans 90 | 99.40 | 83.87 | 87.53 | 60.21–173.82 |
| Turning fans 91 | 99.40 | 81.96 | 85.05 | 60.43–128.37 |

Bold entries flag the four exclusions. The only change in baseline inclusion relative to the original short run occurs at `multi_lobe-90`. There the two old lower endpoints were 53.606 and 53.616 km³, above 52.420 km³. The lower endpoint using 32,768 production draws was 51.601 km³. The posterior CDF at the truth was 0.03079, with [simultaneous sampling bounds](../monte-carlo/truth.csv) of 0.02691–0.03502.

As a sensitivity check, thin the two final populations separately. Partition each into 128 adjacent blocks in original probability-bin order and choose one draw uniformly per block. Conditional on the saved populations, the count strictly below the reference total is a sum of independent Bernoulli variables with the within-block empirical probabilities. Convolution gives its exact distribution. With no ties, counts from 8 through 248 guarantee inclusion under the linearly interpolated empirical quantiles, while 7 and 249 can go either way. The resulting inclusion probability lies between **0.543 and 0.699** at `multi_lobe-90`. This is a conditional thinning calculation. Both the seed and the grid also differ in the historical short run.

## Sensitivity to survey coverage and model

The extended diffuse-tail survey adds 32 distant measurements to the same 72 local sites. All three median-map estimates increase from about 39 to 122 km³. In the matched two-fan design with no diffuse component the same expansion changes the baseline estimate from 119.84 to 116.66 km³. The benefit of distant coverage depends on what is outside the local survey.

In the invisible-sector examples an extra lobe contributes 39.27 km³ in a disk that contains no station. Either deposit generates the same likelihood and therefore the same reconstruction. High agreement at the observed sites cannot distinguish those worlds. The hidden alternative and the specified deposit are scored separately below. Each mean over specified deposits gives one vote to each of the twelve networks. The last column averages over only the two hidden alternatives.

| Continuation | Specified intervals including truth | Mean absolute log error of median map | Mean absolute log error of coherent median | Mean interval score | Hidden mean absolute log error of median map |
|---|---:|---:|---:|---:|---:|
| Local-direction | 10/12 | 0.2234 | 0.2379 | 1.6785 | 0.7601 |
| Normalized transport | 10/12 | 0.2238 | 0.2388 | 1.7403 | 0.7603 |
| Tapered advection | 11/12 | 0.2145 | 0.2287 | 1.5796 | 0.7763 |

The [interval score](../DESIGN.md#estimation-and-scoring) rewards narrow intervals and penalizes misses on a log scale. For the hidden alternatives the mean scores are 8.36, 8.73 and 9.84 respectively. A method ranking based on the twelve specified totals alone hides this tradeoff. These related examples support a stress comparison, with no estimate of eruption frequencies or a general winner.

The extra inclusion for tapered advection occurs on `multi_lobe-91`. Successive lower endpoints at 256, 1,024, 4,096 and 16,384 draws per population were 52.310, 52.429, 52.654 and 52.401 km³ for truth 52.420 km³. All endpoint checks eventually passed despite two changes of classification. In a [separate numerical study](../monte-carlo/conditional/) using 524,288 fresh draws, the tapered CDF at the truth was 0.024272 with a simultaneous range of 0.023852–0.024693. This places the known volume below the fitted 2.5th percentile. It removes support for a coverage advantage while leaving the production scores unchanged.

Across the twelve networks, baseline and normalized transport each produced 61,440 coherent volumes. Tapered advection produced 86,016. The baseline had no draw above 10,000 km³. Normalized transport had three at `multi_lobe-90`. Tapered advection had three there and three at `multi_lobe-91`, including a maximum of 41,737 km³. No draw exceeded 1,000 times its own fit's draw median. These thresholds flag extremes. The fits keep all draws, and a finite simulated maximum supplies no upper bound on a distribution.

## How much of the deposit did each map capture?

Re-fit each of the same 36 combinations and compute the marginal 2.5%, 50% and 97.5% thickness quantiles on the [two archived grids](REFERENCE.md). At each contour level compare the area in both the median-map footprint and the analytical footprint to their union. If both are absent, the ratio is undefined. For coverage, count the fraction of the **true area at or above 0.5 cm** for which the pointwise interval includes the true thickness. This fraction describes one reconstructed map and its spatial errors. It does not measure the probability of covering the entire map or the volume.

Each entry first averages the two 8,192-point weighted Sobol estimates for one network, then averages over the twelve specified deposits. Both grids lacked a 32 cm union on both diffuse-tail networks in every model, leaving ten eligible for the last column. The [grid scores](footprints.csv), [contrasts](pairs.csv) and [summary](footprint-summary.csv) keep the unavailable values and denominators explicit.

| Continuation | Pointwise coverage | Overlap at 0.5 cm | 2 cm | 8 cm | 32 cm |
|---|---:|---:|---:|---:|---:|
| Local-direction | 0.8755 | 0.7275 | 0.7596 | 0.8247 | 0.7144 |
| Normalized transport | 0.8748 | 0.7273 | 0.7592 | 0.8244 | 0.7143 |
| Tapered advection | 0.8764 | 0.7387 | 0.7655 | 0.8286 | 0.7195 |

For the specified fields the mean change from local-direction to tapered advection at 0.5 cm was +0.0112, with individual changes from −0.0006 to +0.0588. Across all models and specified deposits, switching spatial grids changed individual overlaps by up to 0.0243 at 32 cm and 0.0184 at 0.5 cm. The paired models share the same grids. These differences measure sensitivity to two numerical evaluations and provide no confidence interval for a paired contrast.

The map and volume comparisons reveal different failures. On the local diffuse-tail survey, local-direction covered every evaluated point of the true 0.5 cm region and attained 0.941 overlap there, even though the production interval excluded the true 120 km³. Conversely, on the narrow eastern fan with seed 90 the volume interval covered the truth while area coverage was just 0.486. On the two multi-lobe networks even the 0.5 cm overlap fell to 0.431 and 0.354.

## A limit that no estimator can overcome from the same sites

For the [two indistinguishable deposits](../../../../benchmarks/wrapped_angular/calibration_reference.py), the background thickness is $\exp(5-r/60)$ cm at radius $r$ in kilometres on the authalic disk. The extra lobe has support within 50 km of $(100,100)$ km. Even at the farthest edge of the disk the background is at least

$$
\exp\{5-(100\sqrt 2+50)/60\}=6.108\ldots\ \mathrm{cm}.
$$

The 0.5 and 2 cm footprints are therefore **identical** for both deposits. Their intersection-over-union scores against any one predicted footprint must also agree. Adding the lobe nevertheless increases the true volume by a factor of 2.170.

![Two deposits with identical low contours and identical thicknesses at 54 stations. A lobe in an unsampled disk raises the second volume from 33.57 to 72.84 cubic kilometres.](hidden.png)

The [two maps](../../../../benchmarks/wrapped_angular/calibration_hidden.py) show analytic reference thickness on the layout with seed 90, with black lines at 0.5 and 2 cm. White space outside the larger contour indicates less than 0.5 cm. The dashed circle encloses the extra lobe on the right. All stations lie outside that circle.

Write $V_0=33.57$ and $V_1=72.84$ km³ for the two totals. With identical records, a common point estimate $v$ must satisfy

$$
\max\{|\log(v/V_0)|,|\log(v/V_1)|\}\ \ge\ \tfrac12\log(V_1/V_0)=0.3873\ldots .
$$

This follows by the triangle inequality. Even the best compromise for this pair, the geometric mean 49.45 km³, misses at least one truth by a multiplicative factor of 1.473. If the sampling layout is fixed and observational noise has the same law in both worlds, their data distributions coincide. Any interval with at least 95% repeated-sampling coverage under each world must include **both** totals with probability at least 90% under that common law, by the union bound. Conditional model intervals carry no automatic guarantee of this kind. Resolving the ambiguity needs observations in the gap or independent evidence about plausible extra thickness there.

The hidden disk occupies only 2.14% of the true 0.5 cm footprint but holds 40.43 km³, including the added 39.27 km³. A separate uniform-area Sobol check concentrates two 2,048-point grids inside this disk. Their scramble seeds are 179623 and 837619. The reported means below use the two grids and two layouts. Under the specified background alone all three models covered the whole sampled disk, whose true volume was 1.16 km³.

| Hidden alternative | Coverage across the true 0.5 cm region | Coverage inside the disk | Median-map volume in the disk (km³) |
|---|---:|---:|---:|
| Local-direction | 98.19% | 16.56% | 1.111 |
| Normalized transport | 98.19% | 16.55% | 1.111 |
| Tapered advection | 98.19% | 16.59% | 1.108 |

The unobserved material changes only a small part of the area. A high area score therefore gives little protection against volume error when concentrated fallout is physically plausible in an observation gap.

## Reproduce and inspect

Follow the [snapshot, refitting and verification commands](../RUNS.md#historical-replay) using the [historical runner](../../../../benchmarks/wrapped_angular/calibration_replay.py). Each network in a compressed archive has its draw populations, source signature, inference checks, map summaries and whole-volume refinement history.

[Local-direction](local-direction.zip) · [Normalized transport](normalized-transport.zip) · [Tapered advection](tapered-advection.zip)

Each [map archive](../../../../benchmarks/wrapped_angular/calibration_footprints.py) contains the two grids of log-thickness quantiles per network, additional disk predictions on affected networks, fitting diagnostics, coordinate digests and the matching model identity.

[Local-direction maps](local-direction-maps.zip) · [Normalized transport maps](normalized-transport-maps.zip) · [Tapered advection maps](tapered-advection-maps.zip)

After replaying the map archives, check the [summary](../../../../benchmarks/wrapped_angular/calibration_footprint_summary.py) from the repository root. This also checks that both truths have identical low-contour overlaps and that both numerical grids entered every paired score.

~~~sh
python -S -m benchmarks.wrapped_angular.calibration_footprint_summary \
  --output comparisons/wrapped-angular-covariance/calibration/historical --verify
~~~

To regenerate the two reference maps directly from the archived survey and analytic fields, run the following from the repository root.

~~~sh
python -m benchmarks.wrapped_angular.calibration_hidden "$work/hidden.png"
~~~
