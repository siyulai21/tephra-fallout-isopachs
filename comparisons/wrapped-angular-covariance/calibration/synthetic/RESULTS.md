# What did the 252 volume reconstructions recover?

[Design](../DESIGN.md) · [Four fields](README.md) · [Replay](REPLAY.md) · [Per-fit results](trials.csv) · [Group means](summary.csv) · [Matched pairs](pairs.csv) · [Contrasts](contrasts.csv) · [Simulation error](../monte-carlo/prospective/README.md)

A fitted footprint can closely match the true one while missing half the volume. On the straight fan, the local-direction fit with capped reports gave an average **12.12 km³ against a known 24 km³**. The 1 cm footprints still had intersection over union between 0.920 and 0.946. Capping made the primary volume error larger on **every one of the twelve matched surveys under each of three transport models**.

A different problem appeared on the diffuse field. Even the fully inspected design left about 23.50 km³ beyond its outer radius, on average. Local direction estimated only 2.66 km³ there. The fitted volume interval included the true 50 km³ on all three layouts. A wide interval can cover truth while the map assigns too little thickness to a large unsurveyed region.

These are results for four deliberately difficult synthetic fields. Three layouts per field reuse locations and scatter across reporting rules and models. Each whole-arm mean gives the twelve field and layout combinations equal weight. Field-specific means use the three layouts. They do not represent frequencies in nature, and the repeated comparisons do not create new independent surveys.

## How to read the comparison

* The point estimate integrates the **pointwise median map**. Absolute log error is $|\log(\widehat V/V)|$. Zero is exact. An error of $\log 2$ means a factor of two, in either direction. Signed errors use $\log(\widehat V/V)$.
* The empirical 95% interval uses the integrated volumes of coherent whole-field draws. It can be asymmetric about the map integral. The registered interval score is log width plus 40 times the log distance of a miss from the nearer endpoint. Lower is better.
* Overlap is area in both true and predicted footprints divided by area in either. The pointwise coverage in the spatial tables, `coverage95`, is the fraction of the true footprint at least 0.5 cm thick inside its pointwise 95% interval. It concerns local thickness. `covered` instead records inclusion of the true bulk volume.
* Inspected means all 96 locations with an upper limit for each reading below 0.2 cm. Capped replaces each reading at or above 100 cm with a reported minimum and fits the **minimum as a point**. Detected omits all upper limits. Count control matches the number of detected sites by random selection from the original 96. Random, sector and truncated all keep 72 sites. They remove three random sites per ring, a 90° sector on the reference bearing, or both outer rings, respectively.

![Volume ratios and intervals for every shape, layout, reporting rule and fitted transport](volume-ratios.png)

## What changed with survey design?

Local direction is the registered baseline. Each row is a [mean over twelve fits](summary.csv). The inclusion column counts empirical intervals containing truth. `Tail` is estimated minus true volume beyond the farthest retained radius, divided by the true **whole** volume. Its definition follows each survey’s own radius. Losing upper limits or whole rings can change that radius substantially.

| Survey | Absolute log error | Signed log error | Tail | Inclusion | Log width | Interval score | 1 cm overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Inspected | 0.264 | −0.247 | −0.096 | 12 | 1.058 | 1.058 | 0.806 |
| Detected | 0.239 | −0.124 | −0.004 | 12 | 1.292 | 1.292 | 0.635 |
| Count control | 0.278 | −0.235 | −0.099 | 10 | 1.116 | 1.946 | 0.786 |
| Capped | 0.769 | −0.769 | −0.096 | 2 | 0.818 | 10.604 | 0.815 |
| Random | 0.266 | −0.256 | −0.100 | 11 | 1.061 | 1.586 | 0.779 |
| Sector | 0.450 | −0.005 | −0.089 | 10 | 2.173 | 2.871 | 0.689 |
| Truncated | 0.365 | −0.216 | −0.104 | 12 | 1.438 | 1.438 | 0.477 |

Each cell below is the [mean paired change](contrasts.csv) in absolute log volume error, first survey minus comparator. Positive means worse. The last column counts the local-direction pairs that got worse. The counts are also the same for each transport variant.

| Contrast | Local direction | Normalized transport | Tapered advection | Worse out of 12 |
|---|---:|---:|---:|---:|
| Detected − inspected | −0.025 | −0.025 | −0.025 | 5 |
| Detected − count control | −0.038 | −0.038 | −0.039 | 3 |
| Capped − inspected | +0.505 | +0.505 | +0.504 | 12 |
| Random − inspected | +0.002 | +0.002 | +0.002 | 7 |
| Sector − random | +0.184 | +0.185 | +0.174 | 9 |
| Truncated − random | +0.100 | +0.100 | +0.100 | 6 |

![Matched effects for survey and transport comparisons, showing the means for all pairs and for pairs passing numerical checks](pairs.png)

## Where average scores conceal failure

The following breakdowns use the registered scores. We selected the examples and decompositions after inspecting the results. They explain which observations drive the averages. They supply no independent test of a new method.

**Capping.** The twelve capped surveys replaced 22–31 of 96 readings with 100 cm minima. All 36 map integrals fell below the true volume, ranging from 25.7% to 68.0% of truth. Capping changed information about the thickest beds and the point-likelihood inputs. A threshold footprint can barely change while much of the thickness inside it disappears. The experiment does not isolate how much information a correct instrument-censoring likelihood could recover. A preservation minimum in a field survey may have a different origin altogether.

| Synthetic field | True km³ | Inspected km³ | Capped km³ | Inspected 1 cm overlap | Capped 1 cm overlap |
|---|---:|---:|---:|---:|---:|
| Single | 24 | 23.67 | 12.12 | 0.935 | 0.936 |
| Fork | 45 | 42.04 | 28.16 | 0.878 | 0.876 |
| Secondary | 21 | 15.66 | 11.08 | 0.774 | 0.805 |
| Diffuse | 50 | 27.34 | 14.11 | 0.638 | 0.642 |

Means here are across the three layouts for local direction. At the four cutoffs 0.5, 1, 8 and 32 cm, mean capped overlap across all twelve tests was 0.789, 0.815, 0.772 and 0.625. The corresponding inspected means were 0.785, 0.806, 0.770 and 0.699. The two grids disagree enough to preclude fine ranking from small overlap differences alone.

**Selective detection.** Omitting upper limits improves the average point error against both inspected and count control, despite worsening the 1 cm overlap by 0.171 and 0.151 under local direction. The mean coherent-volume median error moves the other way, by +0.028 and +0.013 respectively. On secondary, detected gives 22.89 km³ on average against a true 21, while beyond the retained radius the estimated and true contributions average 7.84 and 2.38 km³. Excess exterior volume offsets an interior deficit. The result gives no general reason to discard documented nondetections.

**Directional gap.** For sector under local direction, the mean signed error of −0.005 includes a fork mean of +0.663 and a diffuse mean of −0.697. On fork the average map volume rises from 41.86 km³ under random loss to 89.65 km³ under aligned sector loss, despite the same number of retained observations on each ring. The three sector fits on that field have mean exterior contribution only 0.97 km³ versus 0.77 km³ true. Most of this overestimate lies inside the outer radius. Averaging positive and negative errors across shapes would disguise it.

**Short range.** Removing the two outer rings reduces 1 cm overlap compared with random loss in eleven of twelve pairs under each transport. Under local direction it raises mean absolute log volume error by 0.100, despite twelve recorded interval inclusions. In the secondary field, the retained rings end well before the second pulse’s peak in radial volume density. Mean volume beyond the last ring is 1.23 km³ predicted versus 9.93 km³ true. The secondary fits also show how poorly a volume interval represents local uncertainty. With all 96 inspected locations the empirical volume intervals include truth for all three layouts, yet on average only 0.515 of the true 0.5 cm footprint falls inside the pointwise interval.

![All 84 volume errors per transport against area overlap at each of four thresholds, with each point spanning its two quadrature estimates horizontally](overlap.png)

The spatial question and four thresholds were in the original design. This full descriptive display was specified after the question was set and before reading the prospective scores. In each panel 84 tests reuse the same shapes, layouts and reporting policies across transport models. The horizontal extent joins the two scrambled grids. It measures sensitivity to those grids only. Across all 252 fits, the largest absolute differences between grids were 0.110, 0.096, 0.112 and 0.101 for the four respective cutoffs, and 0.121 for latent coverage. By contrast, the two-grid mean integral of the median map differed from the production integral by at most 0.20% of that integral. The analogous difference for the analytic truth was at most 0.32%. Discontinuous footprint scores are more sensitive to individual quadrature points.

## What changed with transport?

Every fitted continuation used the requested mode. The transport alternatives otherwise received byte-identical survey inputs. Against local direction, the change in mean absolute log map error stayed within 0.00043 on each arm for normalized transport. Tapered advection changed the arm means by less than 0.0012 except on the sector gap.

That exception merits inspection. Tapered advection lowers mean sector error by 0.0102 yet **increases** the error in nine of the twelve individual comparisons. Its largest improvement is 0.1469 on the secondary field with seed 191411. There the local-direction estimate is 33.81 km³ against 21 km³ true, and the tapered estimate is 29.19 km³. Dividing one large improvement among twelve comparisons can mask the other outcomes.

The same survey accounts for **all six coherent volumes over 10,000 km³** across 897,024 retained draws. Each transport's largest draw and highest empirical 99th percentile occurred here.

| Transport | Draws on this survey | Median km³ | 97.5th percentile km³ | 99th percentile km³ | Maximum km³ | Over 10,000 |
|---|---:|---:|---:|---:|---:|---:|
| Local direction | 8,192 | 40.93 | 551 | 1,017 | 23,672 | 3 |
| Normalized transport | 8,192 | 41.42 | 546 | 1,032 | 12,484 | 1 |
| Tapered advection | 32,768 | 34.51 | 337 | 614 | 23,293 | 2 |

No draw in any trial exceeded 1,000 times its own run's median. All draws were kept. These are sample diagnostics. Differing budgets, shared random streams and the small counts make them poor estimators of rare-tail differences. They give no upper bound on the underlying expectation.

## Numerical evidence and implications

All 252 fits passed the original likelihood, map and coherent-volume checks. The summaries restricted to converged runs and pairs therefore repeat the complete results. The smallest retained screen share was 0.9999900, the highest expectation propagation residual was $2.9999984\times10^{-6}$ or smaller, the smallest relative effective sample size exceeded 0.649 and the largest log evidence spread was below 0.0083. The residual sits very close to the registered cutoff. The largest relative change between the map integration rules was below 0.000032 across the three quantiles and below 0.0000051 at the pointwise median. The largest corresponding difference among final coherent volumes was below 0.0024. Agreement between two rules cannot certify the continuous integral. The screening statistic describes its numerical approximation and supplies no guarantee of the true excluded posterior mass.

* The [independent score audit](score-check/receipt.json) reproduced 742 table rows and 17,696 entries with no tolerance failures. All 84 survey identities matched across transports. The [verification guide](REPLAY.md) gives the exact archive, code and assumptions.
* The [simultaneous simulation bounds](../monte-carlo/prospective/README.md) resolve 190 included and 29 excluded intervals. The other 33 are numerically unresolved despite passing the original stopping rules. Capped reports increased the mean interval score relative to inspected for all three transports, even allowing for that simulation error. The 14 transport comparisons leave the sign unresolved on all four protected outcomes. The simulation calculation conditions on the fitted posterior approximation and grid. It says nothing about the physical correctness of the assumed model.

Field studies should retain the distinction between a measured thickness, a minimum and a measurement above an instrument’s range. They should also record inspected locations with nondetections, and show how observations constrain thick deposits and the area outside the last measurements. None of these synthetic results establishes a preferred transport for real eruptions. All four fields and all scores are now available for method development. A future method informed by them needs new, independently specified tests.
