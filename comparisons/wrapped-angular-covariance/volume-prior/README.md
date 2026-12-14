# What changes when volume has its own prior?

**At Enco, separating the total quantity of fallout from its shape reduces a known physical failure in every comparison here.** With the original amplitude law, at least 0.241% of the model probability lies above the volume of Earth. With any of three independent volume priors and either of two spatial shapes, at most 0.132% lies there. These bounds apply to continuous integrals under all 225,792 labels. They leave considerable uncertainty even about which side of 100 km³ contains the 97.5th percentile in one important comparison.

The test concerns model behaviour under the [registered point likelihood](DESIGN.md). The surveys were chosen after seeing failures. None of these numbers establishes the volume of a real eruption. The released fits, observation policy and default engine are unchanged.

[Risk of missing a distal lobe](diffuse/README.md) · [Prior-shift result](ORDER.md) · [Replication results](replication/README.md) · [Replication design](replication/DESIGN.md) · [Single-stream recovery](replication/RECOVERY.md) · [Design](DESIGN.md) · [Precision incident](PRECISION.md) · [Analytical bounds](BOUND.md) · [Reproduction and files](REPLAY.md)

The [paired synthetic test](diffuse/README.md) exposes a cost. With no readings on the two outer rings the reference independent-volume prior increases the error of choosing the wrong shape by 15.91–18.03 percentage points for a broad 121.31 km³ field, compared with a matched amplitude prior. The error falls for a 50 km³ field. Changing the prior centres reverses that trade-off. Both true fields matter when assessing a correction.

[Repeated surveys with a 2 mm reporting limit](diffuse/reporting/README.md) still benefit from the outer rings. With the broad shape true and the independent reference prior, adding 24 sites lowered the wrong-shape probability from 66.68–68.60% to 27.26–31.79%. Every non-detection was retained at its known location.

## Which quantity is free to vary?

The original model adds a random constant to the log thickness field. Two kernels with the same value near a field station can distribute radically different quantities of material elsewhere. Changing even a spatially constant offset to a kernel changes its implied prior on volume.

Here each draw first specifies a shape and, independently, a **bulk volume**. Divide the shape by its full area integral and multiply by that total, with the conversion from centimetres to kilometres. The likelihood can then update both. A spatially constant offset cancels exactly, even if it depends on the kernel. The original and planar-normalized shapes therefore supply one experiment under the new laws. Tapering drift changes the shape and supplies a second. This construction still allows implausible footprints and extreme local thicknesses.

The [reference prior](priors.csv) is an equally weighted mixture of 24 log-normal laws derived from still-air kernels, each with log variance 16. It has median 2.82 km³, mean about 120,000 km³, a 4.87% chance above 10,000 km³ and a probability of about 1.88 × 10⁻⁹ above Earth volume. Two stress cases divide or multiply every centre on the volume scale by 100. The [old prior](../enco-radial-prior/README.md) already has a serious extrapolation problem before observing any beds. A physical size distribution would need independent geological justification.

## What the inequalities establish

Averaging over all labels and integrating over the continuous spatial field gives the following numerical evaluations. Each comparison is against the same [original full model](../continuous-volume/full.csv), labelled `crosswind-polar` in that study. In these three surveys the requested local term has zero support. Read rows of upper bounds against the relevant lower bound. Two upper bounds alone cannot order two models.

| Survey | Original lower bound on P(volume > Earth) | Shape with independent volume | Small upper | Reference upper | Large upper |
|---|---:|---|---:|---:|---:|
| Enco | 0.00241377 | Original | 1.13 × 10⁻⁹ | 1.20 × 10⁻⁶ | 0.000922 |
| Enco | 0.00241377 | Tapered | 1.48 × 10⁻⁹ | 1.61 × 10⁻⁶ | 0.001314 |
| Pollena | 1.394 × 10⁻⁶ | Original | 1.10 × 10⁻⁸ | 1.51 × 10⁻⁵ | 0.0323 |
| Pollena | 1.394 × 10⁻⁶ | Tapered | 9.22 × 10⁻⁹ | 1.28 × 10⁻⁵ | 0.0288 |
| Cordón Caulle I | Unavailable here | Original | 1.04 × 10⁻⁵ | 0.0188 | 1 |
| Cordón Caulle I | Unavailable here | Tapered | 1.12 × 10⁻⁵ | 0.0209 | 1 |

![At Enco all six upper bounds fall below the original lower bound. At Pollena only two small-volume bounds do.](tail-bounds.png)

Only original-shape comparisons isolate the change in amplitude law. Comparing a tapered shape with the original changes two features. At Pollena only the small prior separates on this test. The two Cordón Caulle results of 1 are uninformative. The [bound calculation](bounds.csv) includes the 100, 10,000 and 1,000,000 km³ thresholds, the contribution above each threshold to the mean, and bounds on unseen and extreme label groups.

The expectation gives a separate test.

- At Enco the [old lower bound](../enco-censored/bounded-surveys.csv) exceeds 8.45 × 10⁴³ km³. Every new mean is bounded above by 1.73 × 10⁹ km³. This large separation still permits physically absurd means.
- At Pollena the [original tilted lower bound](../enco-pollena/expectations.csv) exceeds 58.01 million km³. The small prior gives an upper below 610,000 km³ with either shape. Reference volume with tapered drift also separates at less than 56.06 million km³. The reference original-shape upper of about 66.1 million and both large-prior bounds leave the comparison open.

The [derivation](BOUND.md) bounds the normalizing integral below using Gaussian conditioning, a bound on the sensitivity of log volume to the coefficients, and Jensen’s inequality. It bounds probabilities and first moments above using the smaller of two envelopes on the integrand. The inequalities are analytic. The reported values use floating-point arithmetic without a directed-rounding guarantee. They do not rely on Monte Carlo draws for the whole-population bounds.

## What ordinary draws miss

The surveys contain 42, 123 and 76 sites respectively. As in the historical fits, reported minima enter at their stated endpoints, including 86 at Pollena. There are no upper-only or interval rows. In each of six case and shape combinations, four independent streams supply 2,048 proposal draws each. The nine comparisons per eruption share draws within each shape. They estimate the posterior of the **coherent integral**, which can differ from the integral of pointwise median thickness.

![Four simulation estimates and their pooled value for each upper endpoint. Enco varies most.](stream-ranges.png)

The [pilot estimates](estimates.csv) have concentrated central results and unstable tails. For the original Enco model the estimated median was 1.81 km³, while the four 97.5th percentiles ranged from about 704 to 4,260 km³. Under the independent reference prior with original shape, the pooled upper endpoint was 100.48 km³ and the estimated probability above 100 was 0.025055. That tiny margin over 0.025 is unresolved. With the same shape the small and large stress cases gave pooled endpoints near 24 and 871 km³. These values illustrate sensitivity. Do not use the extremes as uncertainty limits on the true deposit.

- In 27 comparisons the largest log ranges across streams were 0.086 for the lower endpoint and 0.053 for the median, rounded up. **25 upper endpoints exceeded the 0.1 log range criterion.** Five probability ranges at 100 km³ exceeded 0.005, as did one each at 10,000 and 1,000,000. All flags remain in [sensitivity.csv](sensitivity.csv).
- The effective weight count reached at least 7,651 of 8,192 overall and 1,908 of 2,048 per stream. No pooled draw weight exceeded 0.000224. The largest absolute pooled log evidence error against an analytic amplitude control was 0.00424 or less. [Marginal log evidence](comparisons.csv) fell by about 0.227, 0.128 and 0.078 for the three reference original-shape comparisons. This depends on prior width and provides no external validation.
- For original Pollena, the simulated Earth exceedance rounded to zero in linear arithmetic. Even the exact lower bound is positive. The [label tables](labels.csv) distinguish complete probability calculations from what the simulation visited. Ordinary simulation cannot establish these rare-event comparisons or large means.

## Decision

Retain independent volume as a candidate. The [independent replication](replication/README.md) reduced the number of flagged endpoints to seven and left the original-shape reference probability at 100 km³ unresolved. Its 95% simultaneous limits are 2.16% and 2.61%. The [subsequent curvature calculation](ORDER.md) settles the direction of common shifts with fixed likelihood. Their magnitude still requires separate study. Any predictive test needs a [new protected design](../calibration/BLIND.md) covering independent shapes, geography, known integrals, severe censoring and a possible loss of real large eruptions. Neither successful numerical checks nor fixing one impossible tail licenses a change in the primary reconstruction.
