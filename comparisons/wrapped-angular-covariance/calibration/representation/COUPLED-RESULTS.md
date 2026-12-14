# Continuous error with a common radial basis

**The secondary peak leaves at least 0.136 log RMS error in every tested configuration when the coefficient vector stays within the specified prior ball.** The diffuse tail leaves at least 0.0789. All 36 computed lower limits are positive, including those for the single pulse. This tests the model's ability to represent one coherent log field with a bounded coefficient vector, even if the entire true deposit were known. The inequalities allow for integration truncation. They are evaluated in floating point without a proof about roundoff.

The [earlier continuous calculation](CONTINUUM-RESULTS.md) allowed arbitrary angular coefficients on each circle. Here they share the actual model's radial basis across the disk. We also bound their size. This study advances **both** restrictions together and covers more of the distal deposit. The difference between lower limits cannot isolate the cost of any one restriction.

## Lower limits by field

The columns show ranges across three orientations and all three transport choices, in natural log centimetres. The coarser cells use 128 radial intervals in log distance and 192 bearing sectors before the inner omission. The fine cells double both counts. The combined limit equals the fine limit in all 36 cases. Shown values are rounded. Use the [combined table](coupled-combined.csv) for the unrounded calculation.

| Synthetic field | Coarse lower | Fine lower | True volume in fine annulus | Fine weight retained |
|---|---:|---:|---:|---:|
| Single pulse | 0.00219–0.00224 | 0.00332–0.00337 | 99.04–99.10% | 93.26–93.31% |
| Forked fan | 0.05029–0.05380 | 0.05353–0.05715 | 99.58–99.61% | 92.26–92.28% |
| Secondary peak | 0.12681–0.12893 | 0.13616–0.13846 | 98.81–98.88% | 90.82–90.89% |
| Diffuse tail | 0.07422–0.07430 | 0.07899–0.07906 | 98.93–98.97% | 94.94–94.97% |

The fine annuli start between 4.22 and 4.37 km and end at 8,192 km. The exterior accounts for about 0.517% of true volume for the diffuse tail and less than $10^{-25}$ for each other shape. The deposit inside the inner edge of each fine annulus accounts for 0.39–1.19% across shapes and layouts. These contributions are excluded only from the numerator.

### An exploratory comparison with the original grids

The original [finite grid](README.md) uses nodes equally spaced in radial probability and bearing. Its optimum concerns only the nodes. As a check after obtaining the continuous results, pair each computed lower limit with the original prior-ball upper estimate at the same field, layout and transport. The next table counts instances where our continuous lower limit is **larger**. The last column gives the range of signed differences for the finer original grid. None of the negative differences establishes an overestimate because the true continuous optimum may still exceed either number.

| Synthetic field | Original 24 × 48 | Original 48 × 96 | Lower limit minus 48 × 96 optimum |
|---|---:|---:|---:|
| Single pulse | 9/9 | 9/9 | +0.000899 to +0.000934 |
| Forked fan | 3/9 | 3/9 | −0.001166 to +0.000130 |
| Secondary peak | 0/9 | 0/9 | −0.008027 to −0.007882 |
| Diffuse tail | 9/9 | 0/9 | −0.010543 to −0.010501 |

For the single pulse, the lower limits are about 1.369–1.383 times the 48 × 96 values despite the small absolute errors. For the diffuse tail, the 24 × 48 values fall short by more than 0.033. These differences indicate a risk in extrapolating small discrete errors to a continuous field. To reproduce the arithmetic, match each row of [floors.csv](floors.csv) to [coupled-combined.csv](coupled-combined.csv) by shape, seed and mode. Subtract the former's `ball_upper` from the latter's `continuum_lower` and group by the former's shape and ring count.

## How the calculation uses the field

For a model field $g$ and synthetic truth $t$, each expressed in natural log centimetres, the loss is

$$
E(g)=\left[\frac{10^{-5}}V\int_{\mathrm{disk}}\exp(t)(t-g)^2\,dA\right]^{1/2}.
$$

The area is in km² and $V$ is the true volume in km³. A single model component uses one transported mean, one spatial basis and a single vector $\beta$ of 126 coefficients. Fix $\|\beta\|_2\le\sqrt{\chi^2_{126}(0.999)}$. This includes 99.9% of each Gaussian coefficient prior. Amplitude two suffices to cover amplitude one within this ball because halving the corresponding band coefficients preserves the field and cannot increase their norm.

The study uses the [analytic truth fields](../DESIGN.md) and the coordinates in each inspected layout. The coordinates determine continuation and local support. There are no fitted values in the calculation. The restriction on $\beta$ does not imply that 99.9% of any **posterior** lies in the ball. One can also form a field of pointwise posterior medians that has no common $\beta$.

### From cells to continuous lower limits

The [derivation](COUPLED.md) replaces each cell's true volume density in log radius and bearing with a nonnegative lower bound. Jensen's inequality then permits using the square of the cell-average log error. Cells partly or wholly inside the model's inner continuation are omitted, as is the region beyond 8,192 equal-area km. Dropping squared error can only reduce the result. The denominator stays at the **full** true volume, including both omitted regions. Exact harmonic averages use sinc factors. The [area table](coupled-areas.csv) reports three volume fractions that sum to one for each layout and grid. Its separate floor mass also reflects the within-cell reduction in density.

For a trial constrained coefficient vector, the weighted residual gives a lower limit on the minimum via Cauchy–Schwarz. Its norm gives an upper limit for the numerical cell problem. The argument works for any feasible trial, including a numerically imperfect optimizer. Subtracting the midpoint allowances from the lower limit gives the continuous bound. We combine the two lower limits for each fixed model candidate by taking the larger value **before** minimizing across candidates. All [upper endpoints](coupled-grids.csv) concern the minimum over cell averages. They give **no upper bound** on the continuous error.

An error floor in this loss cannot by itself exclude correct total volume. Over- and underprediction can compensate in the integral of thickness. The construction also cannot rank transport choices by predictive accuracy.

## Numerical scope

The analytic inequalities hold in real arithmetic. The midpoint allowances control quadrature truncation using derivative bounds. They leave out floating-point error in evaluating the functions, matrix products and checks. The displayed bounds are numerical evaluations of these inequalities.

All 508,032 candidates across the two grids passed the prior-ball, residual and nesting checks within the registered tolerances. Every design's minimizing lower endpoint was recomputed directly using the weighted rows. The largest disagreement with the condensed matrix products over all [576 such checks](coupled-designs.csv) was below $2.28\times10^{-11}$ log RMS. No candidate in these 36 synthetic cases triggered the extra cancellation check at a residual-square ratio below $10^{-10}$. No negative residual square needed clipping. The largest numerical gap $U-L$ was below $6.32\times10^{-11}$. Some endpoints crossed slightly in the other direction, by up to $4.74\times10^{-11}$, within the $10^{-7}$ tolerance.

The independent checks of point formulas agreed within $2.55\times10^{-11}$ for transported means, $7.78\times10^{-16}$ for basis values and $1.14\times10^{-13}$ for log truths. The manufactured radial dipole has continuous optima of 1.25 and zero. The corresponding exact cell optima are about 1.216163 and zero. Raw matrix arithmetic returned a lower estimate about $1.3\times10^{-9}$ even in the exact-zero case, illustrating why the numerical qualifications matter. Both manufactured cell optima were inside the final bounds allowing for quadrature.

Generating two grids of truth values and 24 sets of witnesses used about 294 CPU seconds across the recorded units. Peak resident memory reported by Linux for the generating process was 419,252 KiB.

## Reproduce

[Protocol](COUPLED.md) · [All combinations](coupled-combined.csv) · [Archive](coupled.zip) · [Receipt](coupled.json) · [Cell formulas](../../../../benchmarks/wrapped_angular/calibration_oracle_coupled_grid.py) · [Residual calculations](../../../../benchmarks/wrapped_angular/calibration_oracle_coupled_fit.py) · [Driver](../../../../benchmarks/wrapped_angular/calibration_oracle_coupled.py) · [Replay](../../../../benchmarks/wrapped_angular/calibration_oracle_coupled_report.py)

Use the [model snapshot and one-thread settings](../RUNS.md#model-snapshots). The driver checks the numerical source [8d94fc05](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8d94fc059fb97d7c1b5330801848731edc29dcab). For a short verification run the first command inside the subshell. It recomputes density floors, quadrature allowances, rankings and diagnostic decisions from the saved witnesses and arrays. To recompute the witnesses, including all direct evaluations, continue with the remaining commands. Generation can resume at any saved truth grid or combination of grid, layout and scale with matching identity and digest.

    (
      cd "$model" || exit 1
      export PYTHONPATH="$model:$root"
      python -m benchmarks.wrapped_angular.calibration_oracle_coupled_report \
        --output "$study/representation" --verify
      python -m benchmarks.wrapped_angular.calibration_oracle_coupled \
        --work "$work/coupled"
      python -m benchmarks.wrapped_angular.calibration_oracle_coupled_report \
        --output "$work/coupled-replay" --bundle "$work/coupled"
      python -m benchmarks.wrapped_angular.calibration_oracle_coupled_report \
        --output "$work/coupled-replay" --verify
    )
    python -m pytest -q tests/test_calibration_oracle_coupled.py \
      tests/test_calibration_oracle_coupled_report.py
