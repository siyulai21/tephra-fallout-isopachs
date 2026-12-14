# Distinguishing two diffuse deposits

Two analytic deposits have **50.00 and 121.31 km³** of fallout. Across three layouts their volumes inside the sixth survey ring differ by less than **0.004 km³**. Any procedure attaining 95% interval coverage under both deposits from just those six rings must include *both* totals at least 80.6% of the time under either one.

This is a statement about a specified repeated-measurement experiment. It uses no fitted parameters, forecasts or simulated volume scores. It says what the data could distinguish even if the observer knew both candidate fields. It gives no probability that a real eruption has such a tail.

![Cumulative volumes remain close inside six rings, then diverge. Uniform 95% coverage requires at least 80.6% probability of covering both totals on six rings.](diffuse-limits.png)

The six-ring survey ends 113.83–122.10 km from the vent. The full eight-ring survey reaches 439.36–522.16 km. The left panel uses equal-area radii. The right panel compares the lower bounds on coverage of both totals across layouts. Numbers in parentheses count sites. The uncensored control supplies all 96 noisy thicknesses. The inspected design instead reports an upper limit below 0.2 cm. The random gaps, sector gap and six-ring designs each retain 72 positions with this reporting threshold.

The [complete-ring comparison](mixtures/) asks a different question. If the angular means were known within fixed tolerances, how widely could two compatible volumes still differ? The calculation permits a continuum of exponential thinning lengths and checks when that shape assumption fails.

## What can an estimator learn?

Use the [diffuse field](../DESIGN.md) with 25 km³ in each of two pulses. Keep the narrow pulse and the angular distribution fixed. Change the broad radial scale while holding its central amplitude constant. Correcting for the finite disk gives the [alternative totals](alternatives.csv) below. For each fixed layout give the estimator the positions, orientation, two alternative fields and reporting mechanism. Draw independent errors with standard deviation 0.40 in log thickness. The estimator cannot see the fresh noise or the field label.

**For each pair, at least one of the two fields must incur the specified error with at least the probability indicated.** For example, with 50.00 and 121.31 km³, the multiplicative error threshold is $\sqrt{121.31137/50}\approx1.558$. Over repeated measurements of the less favorable field, the probability of at least that error is bounded below by about 21–25% in the inspected designs and 45–46% with the two outer rings removed. These are lower bounds. Actual probabilities may be higher.

| Broad scale (km) | Alternative total (km³) | Error factor | Inspected | Random gaps | Sector gap | Six rings |
|---:|---:|---:|---:|---:|---:|---:|
| 625 | 31.25 | 1.265 | 8.4–11.6% | 11.3–13.9% | 13.9–16.7% | 41.2–41.9% |
| 1,875 | 80.78 | 1.271 | 30.1–33.1% | 32.4–34.6% | 33.8–36.1% | 46.8–47.1% |
| 2,500 | 121.31 | 1.558 | 21.4–25.4% | 24.4–27.5% | 26.2–29.4% | 45.3–45.7% |

Each percentage range gives the minimum and maximum of the three layout-specific bounds, rounded for display. The reference is always 50 km³. The probability threshold for error changes with the pair. Reporting a 100 cm minimum for the largest values changes the computed bounds by less than $10^{-7}$ in probability for these particular alternatives. This small effect is unsurprising here because the difference arises in the diffuse pulse. It gives no assurance about estimating a thick proximal deposit.

The detected arm can encode nondetections through missing site IDs if the sampling frame is available. Count-control reveals the number detected through its sample size. Both and all other arms are constructed from the same 96 readings. Combining these dependent reports can reveal no more than the full inspected survey plus the known design. All three therefore inherit the inspected lower bounds. Running genuinely new measurement campaigns would be a different experiment.

The [repeat survey comparison](replicates/) asks whether 24 extra readings at the 72 existing positions can compensate for the two missing rings. It allows adaptive allocation, spatially correlated error and a separate threshold on the outermost ring.

## Why the limits hold

The [preregistered calculation](PLAN.md) bounds the total variation distance $d$ between the two laws of the observations. The overlap of these laws is $1-d$. On that shared mass any single estimate must miss at least one of the two log totals by half their separation or more. Thus the larger error probability is at least $(1-d)/2$.

If an interval covers each total in at least 95% of repeated surveys under its own law, switching the law can reduce the probability of covering the other total by at most $d$. Under either law the union bound then gives a probability of at least $0.90-d$ of covering both. For 50.00 and 121.31 km³ on six rings the independent analytic ceilings on $d$ range from 0.1028 to 0.1149. They already imply at least 78.5% probability of covering both. The finer numerical ceilings, 0.0861–0.0936, strengthen this to at least 80.6% across layouts. This applies to a procedure promising repeated-sampling coverage under both fixed fields. A posterior interval need not make that promise.

The [bounds](bounds.csv) also report lower limits on worst-case expected absolute log error and expected log width. Each case lists an analytic bound and the refinement. Only the upper distance bounds apply to the coarsened readings. The lower distance endpoints in [distances](distances.csv) refer to the slightly more informative experiment before ten-place rounding. A lower bound becoming smaller does not by itself prove better estimation.

## Checks and reproduction

The radial integrals recover all broad volumes within $1.4\times10^{-13}$ km³ and the change in log amplitude at every site within $4.1\times10^{-15}$. The single-site affinity formula agrees with independent numerical integration within $9\times10^{-16}$. Both likelihood-ratio grids enclose all nine exact uncensored Gaussian controls. For all 54 survey laws the two brackets overlap. At the finer step the widest distance bracket is 0.001784. The largest mass discrepancy is below $1.84\times10^{-13}$, with negative mass per convolution below $2.88\times10^{-14}$. These are checks of ordinary floating-point calculations. They do not certify rounding error.

[Grid refinements](refinement.csv) · [Source design and table hashes](receipt.json) · [Gaussian bounds](../../../../benchmarks/wrapped_angular/calibration_overlap_bounds.py) · [Driver](../../../../benchmarks/wrapped_angular/calibration_identifiability.py) · [Figure](../../../../benchmarks/wrapped_angular/calibration_identifiability_plot.py)

Use the [tested Python environment](../../../../requirements-tested.txt) at the repository root. Verification repeats both grids, the independent quadrature and the table calculations. The separate scratch run also regenerates the figure.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pub=comparisons/wrapped-angular-covariance/calibration/identifiability
work=results/calibration/identifiability-replay
python -m benchmarks.wrapped_angular.calibration_identifiability --output "$pub" --verify
python -m benchmarks.wrapped_angular.calibration_identifiability --output "$work"
python -m benchmarks.wrapped_angular.calibration_identifiability_plot "$work"
```
