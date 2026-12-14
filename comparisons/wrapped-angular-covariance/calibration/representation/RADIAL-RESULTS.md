# Could a poorly conditioned basis account for the apparent loss?

The [finite-grid study](README.md) found large changes in the best achievable error for a diffuse deposit when grid resolution doubled. Some of the original radial basis columns were nearly dependent. We repeated the **unrestricted** projections after orthogonalizing each harmonic's radial block at 48 and 80 decimal digits. The transport functions, grid locations and target weights stayed fixed. The angular functions and final fits used binary64 arithmetic.

**All 72 global minima retained the same scale, angular power and transport shape.** The largest movement in a minimum was below $2.84\times10^{-12}$ log RMS. All nine diffuse-tail comparisons still exceeded the prespecified resolution threshold of 0.02, and none of the other 27 did. This evidence supports investigating radial sampling and the loss function for diffuse deposits. Changing this factorization alone has little effect.

## Tests of the computation

The worst original scaled condition number was $3.5974\times10^{10}$ on the 24-ring single pulse, seed 191411, with a 192 km source scale and power two. The same design gave 238 or less after orthogonalization. The largest new value anywhere was $4.635\times10^5$ or less. Every active design had full numerical rank in the independent pivoted check.

The [registered limits](RADIAL.md) compare two floating-point calculations with the same mathematical span. Each grid, layout, scale, power and continuation combination defines one design. The optimization compares 882 means per design.

| Diagnostic | Largest observed magnitude, rounded up |
|---|---:|
| Radial orthogonality residual at 48 digits | $4.0\times10^{-47}$ |
| Relative radial reconstruction error at 48 digits | $1.63\times10^{-47}$ |
| Difference in orthonormal entries at 48 and 80 digits | $3.62\times10^{-41}$ |
| Relative weighted matrix difference before orthogonalization | $1.79\times10^{-16}$ |
| Discrepancy in replaying a stored unrestricted RMS | 0 |
| Shift in any of 576 design minima | $1.08\times10^{-11}$ |
| Difference from a pivoted solver at any new winner | $3.46\times10^{-14}$ |
| Largest endpoint displacement for a global minimum | $2.05\times10^{-10}$ |
| Sensitivity limit for a prior-ball minimum | $1.24\times10^{-14}$ |

The endpoint comparison accounts for the possibility of a different winning mean by forming a residual displacement for **every** candidate before minimizing the error limits. It compares two numerical projections. Neither computation encloses all possible roundoff.

For the prior-ball constraint, orthogonalization changes the coefficient norm, so we compare the two **original** matrices without changing the ball. The reported limit uses the radius times their weighted Frobenius difference. This argument does not validate the geological prior or control the effect of a different grid. Neither result concerns fitted posterior probabilities.

## Data and reproduction

[Designs](radial.csv) · [Global minima](radial-minima.csv) · [Resolution](radial-resolution.csv) · [Digests](radial.json) · [Radial calculation](../../../../benchmarks/wrapped_angular/calibration_oracle_radial.py) · [Replay](../../../../benchmarks/wrapped_angular/calibration_oracle_sensitivity.py)

The first command checks the saved design table against the finite-grid archive, reconstructs the rankings and checks the receipt. To recalculate the projections use the [candidate model snapshot](../RUNS.md#model-snapshots) and the regenerated primary results in the [oracle reproduction folder](README.md#reproduction). The runner resumes by grid. Use the tested Python environment with one BLAS thread.

    python -m benchmarks.wrapped_angular.calibration_oracle_sensitivity \
      --folder "$study/representation" --verify
    (
      cd "$model" || exit 1
      export PYTHONPATH="$model:$root"
      python -m benchmarks.wrapped_angular.calibration_oracle_sensitivity \
        --folder "$folder" --work "$work/radial"
      python -m benchmarks.wrapped_angular.calibration_oracle_sensitivity \
        --folder "$folder" --verify
    )
    python -m pytest -q tests/test_calibration_oracle_radial.py \
      tests/test_calibration_oracle_sensitivity.py
