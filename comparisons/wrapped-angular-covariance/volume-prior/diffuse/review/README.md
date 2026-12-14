# Independent reconstruction of the paired decisions

This check was written from the [design](../PLAN.md) before consulting the principal implementation. The independent researcher finished the full reconstruction before inspecting [paired.csv](../paired.csv). Both checks use the same public shapes and the same specified prior. Their agreement addresses the computation, without adding new field evidence.

## What was recalculated

[direct.py](direct.py) recovers the three layouts and masks using the WGS84 ellipsoid and the specified 47° latitude. It discards the random numbers needed only to advance the layout generator. It normalizes the broad shape on the finite disk and integrates the 24 prior centres over log slant distance. It imports no model or benchmark code.

For each true shape $j$, decompose the reading vector into its deterministic part and independent standard normal coordinates along the constant vector, the centred shape difference and the remaining directions. Scale those coordinates by 0.40. The likelihood for each shape and prior centre uses the full matrix $0.40^2 I+16\mathbf{1}\mathbf{1}^\mathsf T$. Cholesky whitening and direct Gaussian summation yield the two log evidences. The remaining orthogonal noise cancels. For a fixed mean error, the log odds are affine in the residual coordinate. Evaluate at −1, 0 and +1, check the second difference, locate the crossing and integrate the conditional choice probabilities over the mean error. Both choices use the same residual. This implementation independently chose adaptive Gauss–Kronrod quadrature, as in one of the principal checks. The primary calculation uses a different quadrature.

[verify.py](verify.py) compared all 216 reconstructed rows with the main paired file. The largest absolute difference, including both directional switches and total disagreement, was below $3.81\times10^{-14}$.

## Why some probabilities print as zero

[tails.py](tails.py) was added **after** comparing the results. Given the mean error, the change of prior adds $\log h(x+\delta)-\log h(x)$ to log odds. Here $\delta=\log(V_1/V_0)$ and $x$ includes the observation mean, the shared anchor and the prior shift. The log density is [strictly concave](../../ORDER.md). Gaussian tails have opposite signs for this difference as $x$ tends to either infinity. There is a single crossing. In every case its absolute standard normal coordinate exceeds 14, with minimum absolute log increment above 0.014 at the two endpoints. Consequently one direction of switching requires a tail with probability below $7.8\times10^{-45}$. The residual still has full support, so the event has positive probability in exact arithmetic. The last column of `tails.csv` is a numerical log-base-ten **upper bound**, not an estimate of the switch rate.

## Run in a fresh directory

Use the project environment with ordinary Python assertion checks enabled. The three scripts write beside themselves. A private copy prevents overwriting prior evidence. Keep the files together.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=comparisons/wrapped-angular-covariance/volume-prior/diffuse
where=$(mktemp -d)
cp "$study"/review/*.py "$where/"
python "$where/direct.py"
python "$where/verify.py" "$study/paired.csv"
python "$where/tails.py"
~~~

Expect 216 paired rows verified, 216 crossings tested, none inside ±14. Exact output digests may change with numerical libraries. For the reviewed run, the SHA-256 of `reconstructed.csv` was `95a2714037b600d2d7b216842d8c2df33b422b143d1efd963028f320d8e7ca12`.
