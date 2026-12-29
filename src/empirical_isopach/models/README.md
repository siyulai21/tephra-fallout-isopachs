# Fallout models

[Steered Phase Shapes](../../../docs/methods/steered-single-field.md) is the primary single-field reconstruction. [Regional Reach](../../../docs/methods/regional-flanks.md) is the second choice. Both models estimate separate fields from the survey. Transport trend, Wrapped and original Angular Reach remain explicit comparators. See the [paired 38-eruption review](../../../docs/methods/model-retirement.md) for the earlier predictors and their score and shape tradeoffs.

[Joint SPS](../../../docs/methods/joint-sps.md) and the whole-section single field use [section conditioning](../../../docs/methods/section-evidence.md) with one-sided minima after initialization. The earlier [joint phase reconstruction](../../../docs/methods/joint-phases.md) is a development option for registered phase tables, measured subsets and cumulative thicknesses.

[Gap thinning](../../../docs/methods/gap-thinning.md) bounds edge growth in empty sectors wider than a half-circle and models uncertainty from disagreement with the unwarped fit. Regional Reach adds a distance-dependent flank penalty and a smoother transition for narrow transport. Use `--model angular-reach+gap-thinning` for the preceding fit or `--model angular-reach+transport-trend` for its parent.

For wrapped, Angular Reach and sparse flank, `benchmark` and `review` accept [localized transport](../../../docs/methods/angular-reach.md#localized-transport-for-the-wrapped-family). Use `--transport localized-transport` to let the dispersal direction vary with distance or `--transport narrow-transport` to also resolve narrower distal changes. The wrapped `fit` command supports both. With Angular Reach, narrow transport now requires [repeated crosswind contrasts](../../../docs/methods/angular-reach.md#where-narrow-transport-changes-angular-reach). Otherwise it returns original Angular Reach. Check activation in the review output. Gains in distal prediction vary by survey. For the smooth narrow variant use `--model angular-reach+smooth-narrow`. It runs the same predictor as `--model angular-reach --transport narrow-transport`.

For Angular Reach alone, use [`--transport transport-trend`](../../../docs/methods/angular-reach.md#distal-transport-trend) to transfer broad distal changes where the narrow component lacks repeated crosswind support. The original prediction stays fixed in wide, sparsely sampled sectors of the trend fit. The score and map use the same regional median. This predictive mixture has no joint volume draws.

The [log-radius Gaussian process](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) learns local changes in direction from thickness contrasts at different radii. It can recover secondary lobes and invent unsupported peaks. Use it for comparisons only.

[Directional thinning](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) uses local angular covariance and a smoother core. It improves average measured prediction against wrapped and follows the eastern Vesuvius beds. Compare the neutral control before attributing a change to angular gaps. Unsupported peaks and uncertain thin tails preclude replacing the released volumes.

These two experimental Gaussian processes now [match the moments of limits and intervals](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive). This corrects the influence of isolated limits. Both models fail visual review for sharp indentations and unsupported extensions.

[Gaussian overlap](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) shares information over widening distances. Compare its gap prior with the neutral control. It reduces sharp indentations but misses the distal Mount St. Helens thickening and undercovers held-out beds. Use `--model gaussian-overlap` for experimental benchmarks and map reviews only.

For the [regional correction](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive), call `overlap.fit(data, latitude, transverse=.08)` in Python. Use `.20` for the isotropic control. The correction improves distal interval coverage but worsens median bias and introduces sharp bends. The command-line default is unchanged.

## First passage to the ground

This and the following two sections describe the former settling experiment. Run those recipes at the [pinned research revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f).

Start particles at effective height $h$ above an absorbing plane. Assume constant horizontal wind $u$, downward velocity $w>0$ and diffusivity $D>0$. The first contact time has density

$$
f(t)=\frac{h}{\sqrt{4\pi D t^3}}\exp[-(h-wt)^2/(4Dt)].
$$

At time $t$ the horizontal displacement has a bivariate normal density with mean $ut$ and covariance $2DtI$. Integrating their product over time gives the surface density. Write $b=u/(2D)$, $s=w/(2D)$, $k=\sqrt{b^Tb+s^2}$, $R=\sqrt{h^2+r^2}$ and absorb the flux normalization into vent thickness $T_0$. Then

$$
\log(T/T_0) = b^T x - k(R-h) + \log[(1+kR)/(1+kh)] -3\log(R/h).
$$

Use kilometres and natural logs of centimetres. Only the effective ratios are identifiable. In the WGS84 equal-area chart undo the axial stretch, giving displacement $x$ and radius $r$. For Earth continuation multiply only the wind term by $\sqrt{1-(r/r_{max})^2}$ so all bearings agree at the antipode. This is a regional transport law with a geometric continuation. Particle paths on a sphere and independent physical wind or column-height estimates are outside its scope.

## Controlling unsupported plume growth

The original plume can match one flank while putting an implausible peak far across a gap. The [geological screen](../../../docs/methods/contour-naturalness.md#when-to-withhold-a-recommendation) caught that failure at Vesuvius 1631. This section describes the regularized **single wind** control, available as `settling.fit_single(data, latitude)`. For the current `advective-settling` command see [joint settling](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive).

The untapered planar first-contact density integrates to one. Its value at the vent is $(1+kh)\exp[-h(k-s)]/(2\pi h^2)$. Divide the fitted vent thickness by this density and convert cm to km to obtain a scale $V$ in km³. Add the following soft penalty to the original objective.

$$
\log V=\log T_0+\log(2\pi\,10^{-5})+2\log h+h(k-s)-\log(1+kh),\qquad
P=\tfrac12(\log V/\log 100)^2+\tfrac12(h/100)^2.
$$

The log scale spans two orders of magnitude per standard deviation around 1 km³. A 100 km effective height scale discourages continental plateaus while allowing larger values. Both scales are assumptions. They use no published volume, test row or wind direction. Here $V$ is a regularizer on the parent law. Use the Earth integral for actual deposit volume. The [fit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/src/empirical_isopach/models/settling.py) uses analytic gradients, Gauss–Newton curvature for log volume and exact curvature for log height’s added penalty. It retains the three starts, bounds and failure checks.

Run the following command on [a4bc19dc](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a4bc19dcf3d7bc6c3963df5642050fddae744615) and [7f7ed8d1](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7f7ed8d1271495856f12df64a043fd0f7432faaf) with separate outputs. Use the same 38 inputs and 320 verified folds, including failures, with 10,461 withheld predictions per version. Average eligible folds per eruption, then average eruptions. The middle column tests volume alone by omitting the added height penalty and its derivatives. That trial left Aso-4 at the ceiling, motivating the second penalty. These are development results.

```sh
tephra-isopachs benchmark --model advective-settling --reference eruptions --output settling.csv
```

| Measure | Original | Volume only | Both penalties |
|---|---:|---:|---:|
| Folds passing numerical checks | 310 | 310 | 320 |
| Measured geographic loss ↓ | 1.998 | 1.985 | 1.971 |
| Quadrant loss ↓ | 2.392 | 2.303 | 2.277 |
| Distal loss ↓ | 2.391 | 2.392 | 2.425 |
| 95% coverage, geographic / quadrant / distal | 79.3 / 74.9 / 79.0% | 79.8 / 75.9 / 78.5% | 80.2 / 75.7 / 77.5% |

**Retain both penalties for the single wind control.** All 38 complete fits now pass numerical checks. At Vesuvius the peak moves from 910 to 7 km from the vent. The southern 4 cm reach falls from 3,826 to 27 km, with 49 km east. At Aso-4 the height moves from the 2,000 km ceiling to 417 km. The 1 cm southern reach falls from 3,993 to 721 km and 8 and 16 cm lines reappear. Geographic loss there improves from 2.528 to 2.399, but distal loss rises from 3.148 to 3.403.

**Keep the plume out of publication.** Across all three map scales the revised outlines remain overly round at Taupō and Tajogaite. Aira’s western 4 cm sector still reaches 61 km. Aniakchak T1 gains a displaced 16 cm loop without a qualifying station. YTT misses 24 of 54 measurements at 4 cm against nine before. Over all 223 matched levels, including the failed original fit, qualifying measurement misses rise from 1,201 to 1,245 of 8,633 repeated row–level comparisons. The benefit is specific to runaway extrapolation. Distal undercoverage and a single transport direction remain serious limitations.

## Frozen comparison for directive 268

The following protocol describes the historical model before regularization.

Use all 37 registered fitting editions at `a3471f13`. Rebuild the existing linked, buffered geographic, quadrant and outer-quarter splits, verify the row IDs against published partitions and fit both models afresh inside each eligible fold. Compare the current default wrapped continuation at its standard budget with the single plume. Keep thin or unsupported training sets and account for unavailable folds. No tuning on these holdouts. This is a development comparison on familiar surveys.

- For this survey comparison fit minima as points, upper limits and intervals as events. Use independent Gaussian penalties on log vent thickness, log height, log settling ratio, each Cartesian wind ratio and log residual scale. Centres are $\log(100), \log(15), \log(0.02), 0, 0, \log(0.8)$ with standard deviations $3,2,2,0.3,0.3,0.7$. Use still-air starts at 2, 20 and 200 km with $hs=0.4$. Keep the best converged penalized likelihood.
- Use a log-normal bed mixture with 95% at the fitted residual scale and 5% at triple scale. Add reported log variance once. Approximate coefficient uncertainty with local linearization and responsibility-weighted curvature, conditional on scatter and the chosen mode. This can miss remote modes and give unreliable tails in unsampled directions.
- Primary endpoint is mean measured negative log predictive density in log cm on geographic holdouts, smaller is better. Also check measured central 50% and 95% coverage, the log scores of minimum exceedances, upper limits and intervals separately, then quadrant and distal transfers. Average rows within eligible folds, folds within eruptions, then eruptions equally. Retain paired differences, counts and failures. Do not pool repeated schemes as independent evidence.
- Give [geological review](../../../docs/ADDING_METHOD.md#visual-and-geological-review-of-isopachs) and prediction equal weight. Inspect every level of both all-site fits at full, intermediate and proximal scales, including the inner contours in context. Record unsupported lobes, maxima, geometry and conflicts. A predictive gain alone cannot justify replacement. No production volumes or changes to signed packets in this comparison.

## Run a comparison

Install the project and run from a checkout containing the reference grids and split receipts. Use an empty output path. Omitting both filters benchmarks all registered eruptions with the default suite. Limit BLAS and OpenMP to one thread per process for the catalogue run.

```sh
tephra-isopachs methods
tephra-isopachs benchmark --reference eruptions --output folds.csv
tephra-isopachs benchmark --model angular-reach+regional-flanks --model angular-reach+smooth-narrow --reference eruptions --output preferred.csv
tephra-isopachs review vesuvius-1631 --model angular-reach+smooth-narrow --output paired
tephra-isopachs benchmark --case aira-osumi --model advective-settling --reference eruptions --output plume.csv
tephra-isopachs review aira-osumi --model advective-settling --reference eruptions --output reviews
tephra-isopachs benchmark --model sparse-flank --reference eruptions --output flank.csv
tephra-isopachs review vesuvius-1631 --model sparse-flank --numerics accelerated --output reviews
tephra-isopachs benchmark --model log-radius-gp --reference eruptions --output gp.csv
```

[Results and geological findings](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/README.md#wrapped-versus-advective-settling) include the numerical warnings. The CSV stores one record per family and fold. Blank scores mean no such evidence. The split digest hashes the JSON object of ordered training and test row lists with Python's `json.dumps(..., sort_keys=True)`. The benchmark uses accelerated numerics with the standard wrapped integration budget (power 12). The review uses the same backend by default. Use `--numerics reference` to request the reference solver. The report identifies the candidate backend. The settling optimizer uses L-BFGS-B with bounds of ±30 on log reference volume (log vent cm for the single wind control), 0.05–2,000 km on effective height, 10⁻⁶–5 per km on the settling ratio and 0.08–4 on log-bed scatter. Wind components are unbounded. These are computational limits. An optimizer success can yield physically impossible thicknesses in an unsurveyed direction.

`review` writes `comparison.png` and `support.json` under the eruption slug. The two rows share the full contour extent and the published close-ups. Symbols encode measured values and fitted minima, upper limits or range lower endpoints in doubling bins. The displayed range covers both models' usual levels. A contour shown for comparison can exclude the vent. The JSON counts missing levels, conflicting readings even outside the frames, the grid maximum and the nearest station. A null reach means the field never reaches the level. Radii use the equal-area chart. Inspect the peak even when the thickest plotted line looks unremarkable.

Use the [Python recipe](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) for regional overlap. The default baseline is the signed publication field. For `--baseline angular-reach` we verify the historical wrapped inputs and frames, then refit plain Angular Reach if its gap rule activates. In that case `grid_sha256` is null because this baseline is a fresh fit. Otherwise the baseline reuses the wrapped grid. Check `angular_reach_active` and the candidate’s numerical status.

Check `geological_screen` on both fields. Withhold a recommendation when flagged. Every fit still needs a three-scale review. Read [footprint, transition and field checks](../../../docs/methods/contour-naturalness.md) in `contours` and `thin_contours`. Each `footprint` records directions and component evidence. `from_thinner` compares neighbouring levels and `vs_baseline` compares the candidate against the reference at the same thickness.

Each entry in `contours` includes `largest_loop_turns` for the largest closed outline by area. Look at the [examples and interpretation](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive). Read `loop_metrics` and `geometry` for [bend counts, topology, compactness and concavity](../../../docs/ADDING_METHOD.md#quantifying-contour-shape) on every resolved loop at 1%, 2% and 5% of the perimeter on either side. The `thin_geometry` section covers 0.1, 0.25 and 0.5 cm. The report locates the largest inward turn in east and north km and identifies the nearest input row. A null location indicates no inward turn at that scale. A null list indicates no resolved set of closed loops. Inspect smaller lobes and missing lines separately. These diagnostics never affect fitting or the plotted field.

The `survey` table separates fitted records and archive classes by compass octant at 0–5, 5–10 and 10–20 km. It excludes the vent and samples modern land at 100 m cell centres. An empty dictionary means no rows in that inventory. Current shorelines may differ substantially from the depositional setting. Archive probes can be correlated, selectively recorded or lack detection limits. Neither the land mask nor these counts enter training or scoring. See [interpreting gaps](../../../docs/ADDING_METHOD.md#when-does-a-gap-suggest-upwind).

The [sparse-flank comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/README.md#sparse-flank-experiment) includes a separate check of whether unusually thin beds occur more often in sparsely sampled directions. In `survey.flank_contrasts`, each measured location has a 90° window centred on its bearing. Read `log_ratio` as the natural log of its thickness divided by the exponentiated median log thickness of measured locations outside that window at comparable radii. The directional prior never sees these comparisons.

## Plug in another predictor

Pass a `Model` with a unique name, description and fitting callable to `registry`. An optional fourth callable returns a numerical check flag. The fitter receives only the training Observations and vent latitude. The fitted object returns a `LogMixture` in natural-log cm at WGS84 LAEA coordinates in km. Request latent predictions by default. For preserved beds include scatter and supplied log standard deviations once. No volume sampler or map renderer is needed to compete.

```python
from empirical_isopach.models import Model, registry
from empirical_isopach.models.benchmark import benchmark

def compare(my_fit, output):
    models = registry(Model("trial", "My transport hypothesis", my_fit))
    return benchmark([models["wrapped-angular-covariance"], models["trial"]],
                     output, cases=["aira-osumi"], reference="eruptions")
```

The `fit` command defaults to the primary model. Select `--model angular-reach+regional-flanks` to fit the second candidate or `--model wrapped-angular-covariance` for the archived family. The `volumes` command reads the fit identity. Marginal predictions alone cannot establish uncertainty in an integrated volume.
