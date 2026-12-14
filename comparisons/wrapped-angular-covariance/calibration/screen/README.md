# Probability omitted by the component screen

The first screen ranks 225,792 components by their point likelihood times a **product of marginal event probabilities**. Its reported retention fraction describes that ranking. Correlation between events can change the probability retained under the joint likelihood. In a synthetic stress test one selection removed 61% of the joint probability while reporting a loss below 0.001%. All eight tests on archived surveys with one or two bounded readings stayed below 0.001%.

The [full 29-survey audit](field/) extends the calculation to the original high-dimensional cases. The simultaneous ranges put three losses above 0.002%. They are Mazama, Laacher See and B-Tm, with no repeated coordinates in those surveys.

Interpret these results at the first selection step. The study uses the [frozen conditional Gaussian calculation](PLAN.md) before subsequent approximations and sampling. A small omitted probability bounds errors in probabilities of events at this step. It cannot control errors in a mean of an unbounded quantity like volume. The [tail calculations](../../enco-tail/) address a different question. This study leaves every survey, fit and held-out prediction unchanged.

A [separate sensitivity study](continuation/) bounds how rebuilding the stored directional variances could change a posterior probability in the complete model. Six cases fail its requirement that every other geometric input match exactly. The [joint geometry comparison](geometry/) covers all 29 cases by allowing the axis scale, support and radius to change too.

The [stored component lists](occupancy/) leave out a larger fraction than the first screen does. In 11 of the 22 packets with bounded readings the absent components exceed 2.5% of total posterior probability. A [field identity result](FIELD-LAW.md) applies at a coarser label resolution. [Ideal probes](PROBES.md) can carry much more information than noisy field measurements, even with [a finite count](PROBE-COUNT.md).

Accounting for [the weights of stored families](variation/) gives larger discrepancies on labels. The [comparison at five locations](marginals/) tests a different quantity. All 1,015 assessed changes in latent thickness probabilities are below one percentage point under the stated simulation and numerical assumptions. The [geometry amendment](MARGINAL-GEOMETRY.md) and [numerical sensitivity](MARGINAL-NUMERICS.md) are necessary for interpreting these comparisons.

## Four archived surveys

Use all surveys with exactly one or two bounded readings in the [29-case edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). Reported minima enter as points. Askja row 136 and Hudson row 124 each supply one finite interval. Huilo has one interval and one upper limit at rows 36 and 8. Satsuma has two upper limits at rows 39 and 50. The selected count, effective continuation and screen mass for the requested local-direction fits matched the archived reports. Only Askja had local directional support in these four baseline fits. The other three used crosswind-polar.

Loss columns give omitted probability in parts per million. The screen targets 10 ppm and the numerical check compares to 20 ppm. “Joint count” is the number needed when ranking by the integrated joint probability to the same 10 ppm target. “Bound count” uses the conservative marginal inequalities in the [design](PLAN.md#numerical-and-decision-checks).

| Survey | Requested continuation | Screen count | Reported loss | Joint loss | Joint count | Bound count |
|---|---|---:|---:|---:|---:|---:|
| Askja | Local-direction | 96 | 0.88161 | 0.88161 | 96 | 96 |
| Hudson | Local-direction | 10,958 | 9.99196 | 9.99196 | 10,958 | 10,958 |
| Huilo | Local-direction | 24,678 | 9.99825 | 9.74622 | 24,584 | 32,631 |
| Huilo | Normalized | 24,296 | 9.99949 | 9.75269 | 24,207 | 32,044 |
| Huilo | Tapered | 24,465 | 9.99792 | 9.73511 | 24,366 | 32,928 |
| Satsuma | Local-direction | 16,368 | 9.99700 | 9.99853 | 16,368 | 16,667 |
| Satsuma | Normalized | 16,333 | 9.99719 | 9.99871 | 16,333 | 16,634 |
| Satsuma | Tapered | 18,161 | 9.99622 | 9.99835 | 18,161 | 18,492 |

With a single event the product is exact. With two events the correlation of standardized readings after conditioning on the points ranges from 0.013 to 0.070 for Huilo and from −0.014 to 0.016 for Satsuma. Full component distributions under the product and joint likelihood differ in total variation by at most 0.00213 in these cases. These limited dependencies leave high-dimensional surveys largely untested.

## A cluster of readings at one position

Use the [four analytic deposits](../DESIGN.md), their exact detections at seed 72437 and **one** position reporting an upper limit of 0.2 cm. Repeat the likelihood of a hypothetical reading there while keeping the location, mean, prior and local-direction geometry fixed. Independent reading scatter remains. The latent field at the position is shared. No site is replicated in the catalogue.

![Joint probability lost as the number of hypothetical upper readings grows, with losses reaching 61 percent and 16 percent for the two fork locations](screen-loss.png)

Three curves in the right panel overlap near 0.001%. All tested product losses are under 10 ppm. With the fitted correlation, 30 of 48 joint losses exceed 10 ppm and 14 exceed 20 ppm by the [declared numerical criterion](PLAN.md#numerical-and-decision-checks). The 48 independence limits stay below 10 ppm. With perfect correlation 31 of 48 exceed 10 ppm and 15 exceed 20 ppm. These are dependent stress cases on four designs. They estimate no catalogue-wide failure rate.

The closest available upper limit can be very distant. On the fork all available limits are on the same nominal 522 km ring. Minute differences after coordinate rounding choose row 92 for the closest rule. Row 88 maximizes the distance to the nearest exact detection. These two results do not establish an effect of distance from the vent. Likewise, a high correlation alone does not imply a large loss. The event's compatibility with the component means also matters.

| Limiting coordinate | Radius (km) | Distance to detection (km) | Mean correlation | Joint loss, 32 readings | Screen count | Joint count | Bound count |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single 43 | 36.8 | 19.4 | 0.438 | 0.005318 | 4,551 | 6,976 | 40,329 |
| Single 91 | 522.2 | 493.2 | 0.956 | 0.00001000 | 7,216 | 7,216 | 7,217 |
| Fork 92 | 522.2 | 229.2 | 0.746 | **0.611091** | 536 | 1,988 | 7,271 |
| Fork 88 | 522.2 | 244.0 | 0.727 | **0.160644** | 350 | 1,564 | 2,756 |
| Secondary 44 | 36.8 | 12.2 | 0.489 | 0.001524 | 2,075 | 3,161 | 12,988 |
| Secondary 91 | 522.2 | 504.6 | 0.959 | 0.00001000 | 3,377 | 3,377 | 3,377 |
| Diffuse 55 | 61.0 | 24.5 | 0.503 | 0.000122 | 2,205 | 2,399 | 43,315 |
| Diffuse 92 | 522.2 | 440.0 | 0.909 | 0.00001017 | 2,582 | 2,588 | 2,599 |

Correlations are averaged over components with their prior times point likelihood, before applying the bounded readings. The exact [results](results.csv) distinguish the small losses near 10 ppm. The conservative rule keeps the omitted probability under 10 ppm throughout the stress test, at a substantial cost for some cases. For fork row 92, the product selects 536 components, the joint ranking 1,988 and the conservative ranking 7,271. With 8 readings the product already loses 0.000270 of the joint mass, rising to 0.02385 at 16 readings.

The [constructed 97-component example](PLAN.md#a-stress-test-of-correlated-upper-limits) shows what can be inferred from the statistic alone. It deliberately assigns large point weight to a component heavily penalized by the product. Holding the screen loss fixed at $3.18\cdot10^{-8}$, its joint loss is 0.7765 at correlation 0.5 and 0.9804 at perfect dependence. At the latter limit direct arithmetic gives $0.99(0.5)/[0.99(0.5)+0.01(0.99)]$. This example has no eruption interpretation.

## Numerical checks and implications

Across 157 cases, 108 used closed forms, 22 stopped at order 128 and 27 at order 256. All met the [registered criteria](PLAN.md). The largest final changes were $4.88\cdot10^{-8}$ in log evidence, $2.05\cdot10^{-10}$ in loss and $2.13\cdot10^{-8}$ in total variation. Relative tail truncation bounds for the clusters stayed below $3\cdot10^{-30}$. Twelve adaptive checks at the largest included and omitted weights agreed within $3.5\cdot10^{-12}$ in log probability. Convergence checks measure stability. Differences of a few parts in a billion near a threshold deserve less interpretive weight than the large stress-test failures.

Report the current diagnostic explicitly as **product-screen mass retained**. For two bounded observations, direct bivariate integration is practical and has a measurable accuracy check. For larger sets of correlated events, establish a bound on omitted mass or check joint probabilities directly before using the screen statistic as a convergence claim. Independent follow-ups examine [finite boxes and monotone integral brackets](BRACKETS.md) and [selection at distinct sites](tilt/). The monotone bounds resolve all 48 conditional cases at 20 ppm. In the distinct-site study all four synthetic networks exceeded 10 ppm, including three above 20 ppm.

[Case table](results.csv) · [Quadrature history](refinement.csv) · [Independent adaptive integrals](adaptive.csv) · [Grouped contributions](groups.npz) · [Column names, source hashes and runtime](receipt.json)

## Reproduce

The [driver](../../../../benchmarks/wrapped_angular/calibration_screen.py) combines the [Gaussian event calculations](../../../../benchmarks/wrapped_angular/calibration_events.py) and [selection rules](../../../../benchmarks/wrapped_angular/calibration_selection.py). Each key in the compressed archive names a row of the case table. For ordinary surveys a row of each array sums one production covariance group over the 882 shapes. The constructed example keeps one row per component. The quick check reconstructs masses and variation from these contributions, replays the numerical decisions and repeats the adaptive integrations.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root="$PWD"
pub="$root/comparisons/wrapped-angular-covariance/calibration/screen"
ref="$root/results/calibration/screen-reference"
model="$root/results/calibration/screen-engine"
out="$root/results/calibration/screen-replay"
python -m benchmarks.wrapped_angular.calibration_screen --verify --output "$pub"
mkdir -p "$ref" "$model"
git archive 61df518fd05b28c0ea04cea0beaa04af0586c3d4 -- data/datasets.json 'data/inputs/*.csv' \
  'eruptions/*/results/wrapped-angular-covariance/report.json' \
  'eruptions/*/results/wrapped-angular-covariance/partitions.json' \
  'eruptions/*/results/wrapped-angular-covariance/heldout.csv.gz' | tar -xf - -C "$ref"
git archive 8d94fc059fb97d7c1b5330801848731edc29dcab -- 'src/*.py' | tar -xf - -C "$model"
(
  cd "$model" || exit 1
  export PYTHONPATH="$model:$root"
  python -m benchmarks.wrapped_angular.calibration_screen --root "$ref" --output "$out"
  python -m benchmarks.wrapped_angular.calibration_screen_plot "$out"
)
```
