# Continuous angular error of a coherent field

**A single coherent model field cannot match the synthetic forked fan everywhere.** Even if the angular coefficients could be chosen freely at every radius, the volume-weighted RMS error in natural log thickness has a computed lower limit between 0.00790 and 0.00853 across the three tested orientations. The calculation gives smaller positive limits for the secondary and diffuse fields and a vacuous zero limit for the single pulse. These are mathematical bounds evaluated in floating point. Roundoff is outside the proof.

The [primary study](README.md) samples the deposit at finitely many nodes. Here we integrate a lower bound on the error over a **continuous** annulus. The same lower bound applies to the whole disk because the omitted squared errors are nonnegative. We keep the original full-disk true-volume normalization. The calculation sees no survey readings, fitted means or posterior draws. The training locations determine the model geometry.

## Lower limits by field

The first two limits use order eight, so they apply to a coherent draw with the registered radial basis under any of the three transport choices. The last column concerns a narrower family with corrections through order three. An entry is the range across the three orientations, rounded for display. Each result uses the larger lower limit from its two grids. In every pair here the refined grid supplies that limit.

| Field | Order 8, coarse | Order 8, refined | Refined weight retained | Order 3, refined |
|---|---:|---:|---:|---:|
| Single pulse | 0 | 0 | 93.97% | 0 |
| Forked fan | 0.00712–0.00772 | 0.00790–0.00853 | 92.53% | 0.0740–0.0837 |
| Secondary peak | 0 | 0.00024537–0.00024539 | 91.69% | 0.006067–0.006094 |
| Diffuse tail | 0 | 0.00001567–0.00001585 | 56.57% | 0.006498–0.006546 |

The weight column sums the cell density floors over 2–1,024 km. It loses both the weight outside that annulus and the extra weight in cells with density above their floor. For the diffuse tail this comparison controls little of the distant deposit. The small lower limit is inconclusive about achievable accuracy. The single pulse has only a constant and a first harmonic in log thickness on every ring. Its exact fit in the relaxed family need not survive the model's radial constraints.

## Why the limit applies between sample points

In each radial interval and bearing sector, first replace the true volume density by its minimum bound. Jensen's inequality then bounds the cell average of squared errors below by the square of the cell-average error. Every admissible angular correction through order eight has cell averages in the sampled Fourier space through the same order. Optimizing over *arbitrary* coefficients on each ring can only reduce the error. The [proof and pre-calculation correction](CONTINUUM.md) give the density floors, dilution algebra and derivative bounds.

The refined grid contains 192 radial intervals in log radius and 384 sectors, each half the coarse width. For each mean shape we project the cell averages of the log target minus the irreducible transport terms. We subtract two allowances from the computed residual. The first covers truncation of the midpoint approximation to the cell averages. The second covers the distance above the least-squares optimum estimated from residual inner products. We minimize these lower endpoints across all 588 transport templates. Six reaches coincide after removing a constant and a first harmonic, so one template per group suffices. The finite and long branches include both their extra dilution and the common cubic term.

A positive lower endpoint rules out a more accurate **coherent log field under this loss**. Pointwise posterior medians may use a different mixture of components at each location. Even a poor log-thickness reconstruction can integrate to the correct volume. The upper endpoints in the [grid table](continuum-grids.csv) concern only the discrete projections of exact cell averages. **They are not upper bounds for the continuous problem.**

## Numerical checks

All 24 field, orientation and order checks passed. Six give zero lower bounds. The manufactured ninth harmonic has known continuum error $1/(4\sqrt{2})$ for both tested orders. Its cell result includes a known sinc factor, accounting for the averaging in bearing. Both grids reproduced the cell result within $10^{-12}$ and the truncation limits enclosed it. Across the field calculations the largest discrepancy between the two analytic log-target evaluations was below $1.43\times10^{-14}$, and the largest residual in reducing a transported mean to its angular template was below $3.19\times10^{-12}$ after removing order zero and one.

All computed density floors were positive. They lay below the tested quadrature-node densities and increased or stayed constant on refinement. The largest scaled Fourier condition number was below $2.92\times10^6$. Across all candidate projections the least-squares allowance was below $1.89\times10^{-7}$ RMS, and below $2.38\times10^{-9}$ at each minimizing lower endpoint. The midpoint allowance mattered much more. For example, the smallest refined diffuse residual after choosing the template by lower endpoint was about 0.000131 and the midpoint allowance about 0.000115. On the coarse grid the allowance exceeded the residual, leaving zero information. The [archive](continuum.zip) preserves each template's residual and least-squares correction before ranking.

## Reproduce

[24 comparisons](continuum.csv) · [48 grid results](continuum-grids.csv) · [Checks and digests](continuum.json) · [Cell calculations](../../../../benchmarks/wrapped_angular/calibration_oracle_cells.py) · [Transport and projection](../../../../benchmarks/wrapped_angular/calibration_oracle_dilution.py) · [Driver](../../../../benchmarks/wrapped_angular/calibration_oracle_continuum.py) · [Replay](../../../../benchmarks/wrapped_angular/calibration_oracle_continuum_report.py)

Use the [model snapshot and one-thread settings](../RUNS.md#model-snapshots). The first command reconstructs the rankings and checks the saved results. The full calculation checkpoints each reference truth grid and each grid and seed combination separately.

    python -m benchmarks.wrapped_angular.calibration_oracle_continuum_report \
      --output "$study/representation" --verify
    (
      cd "$model" || exit 1
      export PYTHONPATH="$model:$root"
      python -m benchmarks.wrapped_angular.calibration_oracle_continuum \
        --work "$work/continuum"
      python -m benchmarks.wrapped_angular.calibration_oracle_continuum_report \
        --output "$work/continuum-replay" --bundle "$work/continuum"
      python -m benchmarks.wrapped_angular.calibration_oracle_continuum_report \
        --output "$work/continuum-replay" --verify
    )
    python -m pytest -q tests/test_calibration_oracle_cells.py \
      tests/test_calibration_oracle_continuum.py
