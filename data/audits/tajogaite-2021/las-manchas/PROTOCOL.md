# Las Manchas addition to the Tajogaite survey

[Source review](README.md) · [Signed design inputs](design.json) · [Single new section](section.csv) · [Nearby observations](neighbours.csv)

## Question and timing

How strongly would the published all-site field change if it included one newly recovered post-eruption log on the LP-212 road? Also check sensitivity to the interpretation of the base and to the nearest early survey. Keep this exercise separate from the 282-site catalogue edition.

The section was located through the Elliott et al. Cumbre Vieja sampling trail and the Cornell literature on inclusions. The 100 cm and the printed coordinates were available when setting these contrasts. Searches of tracked source code, Markdown, CSV and JSON before adding the supplement found no Dayton citation, either article DOI, or the exact coordinate strings. The original ledger contains no direct match within 48 m. No evidence was found of this number entering the 282-observation fit, tuning or method development. This search cannot rule out earlier knowledge, unregistered data or indirect overlap between survey teams. The chronology cites Romero et al.

The published La Palma fields, controls, local residuals and nearby probe results have already been inspected. Site separations and values informed this design. Freeze the four inputs and this protocol **before extracting model predictions at LM or running any new scenario**. All contrasts are descriptive. Do not count them as a blinded test, use them to select model settings, or let agreement with predictions determine whether the field measurement is credible.

## Frozen comparisons

[Design SHA-256](design.json) `5eb24a8ec13cba57a59b48f6d7d77f9104da33291c9eb4391c6d3fe0ebcae212` binds sources, location tests, probes, and complete hashes of both tables for every scenario.

| Name | N | Treatment |
|---|---:|---|
| `omit` | 282 | Published fit without LM. Keep all 20 early reported minima fitted at their printed point values. |
| `section` | 283 | Preferred interpretation of the source. Append one 100 cm measurement at 28.606552° N, 17.878136° W. |
| `bound` | 283 | One-sided Gaussian likelihood on log thickness, T ≥ 100 cm, at LM alone. Keep the original 20 minima fitted as points. |
| `section-omit-R13` | 282 | Append the measured section and remove all prior fitting records at a WGS84 geodesic distance ≤100 m from it. Only R13 qualifies. |

The 100 m screen repeats the proximity scale in the [Romero audit](../ROMERO.md). The closest bed is 48.03 m away and represents an early, shorter interval. The screen tests dependence on a nearby observation. It does not equate the two exposures or apply a correction to their measurements.

The [published minimum policy](../../../../docs/methods/reported-minimum-fitting.md) would assign a reported minimum of 100 cm the **same point likelihood** as `section`. The `bound` case is a deliberate noncatalogue sensitivity. Its likelihood CSV retains exactly one lower event, and the analysis uses the engine's Gaussian event conditioning directly. Calling the general fitting CLI on the lower-limit table would erase this contrast. A unit test checks the event probability and first two moments against the analytic truncated normal with independent observation scatter. No other prior, uncertainty, coordinate or setting changes.

## Numerical controls

Use the published reference engine at `8d94fc059fb97d7c1b5330801848731edc29dcab`, SHA-256 `f104a51ba67da750a11540bbcc0d5792bba14d3eff5cfaca8c2699b728581d29`. Reuse only the matching published `omit` posterior and Earth integral. These identities are independent of the catalogue's latest engine.

| Published artifact | SHA-256 |
|---|---|
| [Posterior](https://github.com/siyulai21/tephra-fallout-isopachs/releases/download/artifacts-latest/tajogaite-2021-posterior.npz) | `b8ae24bef100febcc9de6e018999ac505168af2768ab2f1a2a588cf417c81f73` |
| [Integral](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tajogaite-2021/results/wrapped-angular-covariance/earth-integrals.json) | `ed32a722786d23c0093154c07a67613d3fbecf29544abc882530bd251a18fee8` |
| [Receipt](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tajogaite-2021/results/wrapped-angular-covariance/report.json) | `b1412ad8d5ea61b4e046e5375051fe8c0662e433476397e35c15c87ed5e43e7e` |

- Use the same vent, local-direction continuation, all-site regional wrapped covariance, powers, seeds and default quadrature as the reference. Recompute the effective mode on each training set. Require `wrapped-angular-local-direction-v6` for each.
- Use the standard `fit` for measured additions. For `bound`, call the same `Posterior.fit` with the same continuation, regional covariance and power 12, then `RegionalField.from_fit` and the default coherent bank. The public entry point specifically disallows a lower-only training event. No catalogue conversion is made for LM here.
- Save the screening mass, largest expectation propagation residual, minimum relative effective sample size, log-evidence difference between scrambles and relative Earth integral refinement. Apply the engine checks without relaxing thresholds. Preserve failed checks and interrupted runs, flag any affected scenario, and stop for review before further numerical interpretation. Reuse a completed row only after checking its scenario identities.

## Outcomes

1. Compare `section` with `omit`, then `bound` and `section-omit-R13` with `section`. Report the same results for all four cases. The latter two isolate an observation-policy change and an adjacency change respectively.
2. Record 25th, 50th and 75th pointwise primary thickness percentiles at LM in cm. Also record median primary thickness at all nine pre-existing fit positions within 500 m and at the three unmeasured LP sections within 200 m. The [fixed list](design.json) includes all 13 locations in both inclusion and omission scenarios. Quantify the ratio of the omitted-site median to 100 cm and the largest absolute log change among these common probes. Retain observations and unmeasured positions as distinct classes. The primary field marginal excludes the additional scatter of a new preserved bed. No observed-bed coverage claim follows from these percentiles.
3. Integrate the three pointwise thickness maps over the complete Earth under both standard positive quadrature rules. For the final median map separate LAEA radii below 3 km, 3–30 km, 30–300 km and ≥300 km. Report the whole-Earth change and check whether it arises locally or in extrapolation. These are integrals of pointwise percentiles, and do not give volume uncertainty intervals. This exercise does not make a new land-mask estimate, infer density or mass, evaluate holdout skill, or replace the public curves.
