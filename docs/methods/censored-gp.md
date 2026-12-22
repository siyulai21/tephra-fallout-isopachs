# What an upper limit tells the field

**Historical comparison.** Reproduce the retired methods at the [pinned pre-cleanup revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f). See the [paired retirement review](model-retirement.md).

**Adopt moment matching for both experimental Gaussian processes.** It fixes a known error when a single limit or range accompanies measurements. Both models predict held-out upper limits better on average. Some other predictions deteriorate, and an unsupported lobe grows at B-Tm. **Both models fail visual review.** Keep the released wrapped reconstructions and volumes.

An observer who reports at most 10 cm has left open a wide range of thinner beds. Fitting a Gaussian at the most likely field value can put much too much mass just below 10 cm. The [shared solver](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/src/empirical_isopach/models/log_radius.py) now uses expectation propagation (EP) for the [log-radius GP](log-radius-gp.md) and [directional thinning](directional-thinning.md). Both retain their original spatial priors, 48 grid combinations, likelihoods and mixture selection rule. A gap in sampling contributes no evidence.

At each grid combination first condition exactly on measured log thicknesses and [reported minima](reported-minimum-fitting.md). Let $b,C$ be the resulting mean and covariance at the remaining sites. For each departure $x=f-b$ approximate its event likelihood by a factor proportional to $\exp(\eta x-\tau x^2/2)$. Remove that factor to obtain a Gaussian with mean $c$ and variance $v$. For observation variance $s^2$ including scatter, find the probability $P$ of the recorded event under $N(b+c,v+s^2)$. With $g,w$ the first two derivatives of $-\log P$ with respect to $c$, the tilted mean and variance are $c-vg$ and $v(1-vw)$. Matching them gives

$$
\tau_{\rm new}=\frac{w}{1-vw},\qquad
\eta_{\rm new}=\frac{cw-g}{1-vw}.
$$

One event needs one update. For multiple events, start at zero, update in parallel and damp after the first step (0.6, falling to 0.25 after 60 passes for oscillating limits). Require undamped changes in both parameters below $10^{-8}(1+|\text{parameter}|)$ within 500 passes or fail. Cholesky factorization of $I+\sqrt{D}C\sqrt{D}$ with $D=\mathrm{diag}(\tau)$ allows shared locations and zero precision. Correct the Gaussian normalizer by each true event probability divided by the corresponding approximate factor's integral under its leave-one-out Gaussian. Use this conditional evidence times the point density to weight the grid.

[Quadrature and analytic tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/tests/test_log_radius.py) check evidence and the first two latent moments. With one upper limit at the prior mean, prior standard deviation 3.25 and scatter 0.2, symmetry gives probability 0.5. Laplace gave 0.340. EP recovers 0.5, the exact mean shift of −2.588 log units (previously −0.541) and variance 3.864 (previously 1.264). A Gaussian with those moments still assigns 9.4% above the prior mean. The skewed latent distribution assigns only $\arctan(0.2/3.25)/\pi=1.96\%$.

For the test with a measurement, correlated upper limit and interval, the absolute log evidence error against joint integration falls from 0.0335 to below $10^{-7}$. A harder test uses two independent noisy limits on one latent value. The true probability is 0.4862, Laplace gives 0.3169 and EP gives 0.4413. Variance remains low at 2.905 against 3.777. Convergence alone cannot certify a good approximation.

## Matched development tests

Use the same [38 editions and Laplace baseline](https://github.com/siyulai21/tephra-fallout-isopachs/tree/838658cf1dbd0deab3b6a69d5b5d7d894b54c610). Of 4,698 rows, 262 give upper limits and 340 give ranges. Of 320 signed training sets, 80 have neither and reproduce unchanged, 30 have a single event and 210 have multiple events. Each model made 10,461 forecasts counting repeated stations. We fixed the comparisons before scoring. These familiar deposits and simulations provide development evidence only.

Read Laplace → EP. Average negative log scores over observations, eligible folds per eruption and then eruptions equally. Lower is better. Score withheld minima as exceedances. Coverage percentages use measurements only.

| Split and model | Upper | Measured | Minimum | Interval | 50% | 95% |
|---|---:|---:|---:|---:|---:|---:|
| Geographic, log-radius | 0.9215 → 0.9167 | 1.3004 → 1.3010 | 1.2924 → 1.2961 | 2.6973 → 2.6989 | 54.87 → 54.79 | 93.39 → 93.42 |
| Geographic, directional | 0.8748 → 0.8710 | 1.3307 → 1.3315 | 1.7007 → 1.7054 | 2.7835 → 2.7846 | 52.67 → 52.54 | 92.37 → 92.30 |
| Quadrants, log-radius | 0.7143 → 0.7122 | 1.6796 → 1.6782 | 1.1152 → 1.1164 | 2.8759 → 2.8764 | 52.29 → 52.23 | 94.63 → 94.63 |
| Quadrants, directional | 0.5530 → 0.5505 | 1.7259 → 1.7257 | 1.3747 → 1.3765 | 2.9595 → 2.9624 | 50.04 → 49.93 | 92.95 → 92.96 |
| Distal, log-radius | 0.5129 → 0.5112 | 1.5976 → 1.5980 | 1.7379 → 1.7431 | 2.4372 → 2.4391 | 42.87 → 42.63 | 84.96 → 85.13 |
| Distal, directional | 0.7209 → 0.7190 | 1.7268 → 1.7273 | 1.9999 → 2.0050 | 2.6446 → 2.6462 | 43.08 → 43.21 | 83.43 → 83.43 |

Geographic upper-limit scores improve for 16/21 eruptions with log-radius and 18/21 with directional thinning. Excluding the largest improvement from each upper-limit comparison leaves all six means favorable, one by just 0.00001. Minimum and interval losses rise in all six. Both models still beat [wrapped](../../comparisons/angular-reach.csv) on mean measured loss in each design. Distal undercoverage remains severe.

**Exploratory site checks.** [Tōya](../../data/audits/toya/README.md) contributes the largest geographic improvement. Removing disputed T017 from training and scoring still reduces its upper-limit loss by 0.0685 and 0.0465 respectively. At T021 the predicted probability of meeting a conditional 10 cm ceiling rises from 0.632 to 0.767 and from 0.764 to 0.870. At Hunga HT76 the probability of meeting the 1.5 cm ceiling falls from 0.0418 to 0.0404 and from 0.0421 to 0.0413. Both models still strongly disagree with that constraint.

**Simulated deposits.** For all 84 surveys in the [fixed simulation design](../../benchmarks/wrapped_angular/calibration_design.py), average the [spatial scores](../../benchmarks/wrapped_angular/calibration_metrics.py) from two 2,048-point scrambles. Each survey has equal weight. Compare the mean of the two median-map integrals with analytic truth before taking absolute log error. Coverage tests pointwise 95% intervals on the true footprint at least 0.5 cm thick.

| Model | Area intersection over union at 0.5 cm | 1 cm | 8 cm | 32 cm | Coverage | Mean absolute log volume error |
|---|---:|---:|---:|---:|---:|---:|
| Log-radius | .706 → .711 | .749 → .748 | .764 → .765 | .716 → .718 | 86.1 → 86.0% | .346 → .351 |
| Directional | .645 → .650 | .691 → .692 | .692 → .690 | .651 → .650 | 79.2 → 78.7% | .457 → .463 |

Both 0.5 cm outlines improve on average. Volume accuracy and coverage worsen. The 12 surveys with detections alone agree to within $10^{-9}$ in log thickness at every probe.

## Geological review and volume sensitivity

We compared both solvers and the released maps at full, intermediate and proximal scales. Use the union of all five display ranges, 243 shared doubling levels across 38 deposits. All attained lines close in the full frames. Both GPs still meet the 90% outer coverage target on only 26 deposits. Fifteen station and level pairs change sides across both models. Twelve are at Mazama, including two new directional misses at B2020-052 and B2020-072. No detached component counts change. A connected contour can still acquire a spurious lobe.

- **B-Tm.** The log-radius 512 cm contour grows from 24.4 to 30.2 km². Rays near 117° leave and re-enter it. Direct evaluation every 0.25° from 106° to 132° and radial root finding give an outer reach of 6.84 → 13.47 km. There is no input within 15° of 117° closer than 210 km. At 12 km along 117° the median rises from 505.6 to 514.9 cm. Exchanging only the 48 mixture weights gives 507.4 cm. Exchanging only the conditional distributions gives 513.1 cm. Directional thinning already extends about 15.5 km here. Require independent flank evidence before interpreting the extension.
- **Hunga.** The log-radius 1 cm line reaches 203 km east-southeast, up from 192 km. The 2 cm line still misses 12 measured beds. The largest change in a direct median-map integral is here, +12.0%. Columns thinner than 1 cm contribute 3.049 → 3.564 km³ while thicker columns contribute 1.161 → 1.150 km³. Directional thinning gains 2.0%, again almost entirely below 1 cm. Neither model has a supported thickness–area fit here. These tails extend beyond the observations.
- **Campanian Ignimbrite.** The log-radius 64 cm area contracts 9.4%. At 128 cm two nearly equal shoulders exchange rank and the longest radius switches from northwest to east. Direct integrals fall 2.8% and 2.3% while segmented exponential estimates change by +8.2% and −8.8%. Across the 30 deposits with limits or ranges the median absolute change in direct integrals is just 0.059% and 0.042%. The direction of change depends on the tail model.
- **Controls.** With no upper limits or intervals at Vesuvius 1631 or Tajogaite, the solver leaves both fields unchanged, including the log-radius southwest high at Vesuvius and the offshore 2 cm patch at Tajogaite. At Tambora both models retain a questionable southern 16 cm lobe despite the westward outer contours. Censoring cannot determine wind from a survey gap.

These are sensitivities of experimental median maps. Neither GP provides a joint volume interval. Retain the published estimates and warnings.

## Why both models fail visual review

![Matched examples of deep indentations at Aira, Minoan and Aniakchak](gp-contour-turns.png)

The crops use registered observations for [Aira](../../eruptions/aira-osumi/README.md), [Minoan](../../eruptions/minoan/README.md) and [Aniakchak](../../eruptions/aniakchak-1931-t1/README.md). A filled point can include a minimum high enough to require inclusion. A lower minimum leaves the side of the line uncertain. The contour can extend far beyond the crop.

The founder flagged sharp bends and indentations in both predictors. We checked this **exploratorily** after scoring. At each level, take the largest closed loop by area and trace 500 equal arc steps counterclockwise from its farthest vertex in the physical equal-area chart. At each sample measure the change in heading between chords to points 2% of the perimeter before and after it. Repeat at 5%. A circle turns outward by 7.2° and 18° respectively. Use the largest inward turn to locate indentations. The [review output](../../src/empirical_isopach/models/review.py) records both directions and the nearest observation to the inward bend.

Compare only the 234 levels attained by all five fields. Counts reuse deposits. The 45° threshold illustrates the distribution and carries no geological pass criterion.

| Field | Median maximum inward turn at 2% | ≥45° at 2% | ≥90° at 2% | ≥45° at 5% |
|---|---:|---:|---:|---:|
| Wrapped | 0° | 0 | 0 | 0 |
| Log-radius, Laplace | 24.6° | 72 | 13 | 85 |
| Log-radius, EP | 24.8° | 73 | 13 | 87 |
| Directional, Laplace | 36.0° | 91 | 15 | 89 |
| Directional, EP | 36.4° | 91 | 14 | 89 |

Starting at the vertex chosen by the contour tracer shifts the revised log-radius count to 72. The Minoan 16 cm turn moves from 45.02° to 44.81°. Mean 2% inward turns within each eruption exceed wrapped in 37/38 log-radius and 38/38 directional comparisons. A smooth contour can still point the wrong way, as at Vesuvius. Review the smaller loops, spacing, orientation and field evidence separately.

We refined the full polar grid from 193 × 240 to 385 × 480 in four examples. Each of the eight revised 2% maxima changed by less than 0.3°. The directional gap adjustment is inactive in all four original surveys. Disabling it reproduces the bends. For a sensitivity check remove each model’s three nearest input rows to its fine-grid bend and refit on the original grid.

- **Aira 256 cm.** Directional thinning turns inward 126.5° about 2 km from the vent. The nearest station is 5.3 km from the bend. Omitting G016, KM99-01 and FK00-06 leaves a 123° bend within 0.7 km of the original. The nearby shape lacks direct control.
- **Minoan 8 cm.** Both turn about 141°. K23-053 (1 cm) and W20-KL49 (44 cm) support a contrast. Omitting both and D26-170 moves the sharpest bend 23 and 33 km respectively. Thickness at the old bend rises to 24 and 20 cm. The data support some thinning but leave the exact indentation uncertain.
- **Aniakchak 1 cm.** Log-radius turns 144° and directional thinning 121°. Each drops below 80° after omission. N03-62 reports a 1 cm minimum. It cannot establish an absence on the thin side.
- **Tambora 8 cm.** The 57° and 74° waists persist after omitting SC55–57. At SC56 both initial maps fall short of the 9.1 cm minimum.

**Decision.** Reject both geometries for release. Improved scores for limits do little to change the bends. Test a smoother spatial prior against real multi-lobe structure and the independent flank evidence it should preserve. Keep the contours tied to the predicted field.

## Reproduce

Install the [comparison tools](../../src/empirical_isopach/models/README.md#run-a-comparison) at each revision separately. Run in fresh destinations, matching input hashes and signed row sets. Running all 640 fits took about 39 seconds with Laplace and 90 seconds with EP locally. Repeat the review for each slug and model. To pool all five fields, pass their combined doubling levels to each call of `review.support` using the grids from `review.pair`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
tephra-isopachs benchmark --model log-radius-gp --model directional-thinning --reference eruptions --output scores.csv
tephra-isopachs review b-tm --model log-radius-gp --reference eruptions --numerics accelerated --output reviews
python -m pytest -q tests/test_log_radius.py tests/test_directional.py tests/test_competing_models.py
```

For simulations, verify the design, iterate `cases()` and fit at `LATITUDE`. At `probes()` evaluate the latent 0.025, 0.5 and 0.975 quantiles and pass each scramble to `spatial_scores` with `true_log_cm` and its area weights. For the map checks follow the [rank selection and three fitted laws](log-radius-gp.md#reproduce). For Hunga subtract complete columns inside 1 cm from the Earth integral using [superlevels](../../src/empirical_isopach/thickness_area/contours.py). Quadrature orders four and eight agree within 0.000001 km³ on the same grid.
