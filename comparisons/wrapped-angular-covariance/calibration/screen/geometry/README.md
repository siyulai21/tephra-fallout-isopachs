# Changing the geometric inputs of a complete posterior

For the 29 historical surveys, **16.63 parts per million of probability** is enough to cover the calculated change in any fixed label probability when substituting the stored geometry for the one recomputed from training coordinates. The calculation covers the six cases where [an earlier comparison](../continuation/) could isolate no change in opposing variance alone. It leaves those original results intact.

This is a deterministic sensitivity bound on **two complete mathematical posteriors**, evaluated with floating-point inputs. It gives no upper bound on differences caused by screening, subsequent weight cutoffs, approximate conditioning, finite draws or other numerical changes. In particular it cannot validate a reported volume against the deposit.

## What changed

Use the same source, observation rows, unscaled training coordinates, coefficients, label identities and conditioning events. The inputs compared are the dimensionless axis scale, inner radius, directional support and sixteen opposing variances. All surveys matched the stored effective mode, 25 crosswind-polar and four local-direction. Both laws use the same 225,792-component roster with the same subset of positive prior probabilities. The study covers only these two branches of the original requested local-direction law.

Thirteen surveys have identical inputs, giving exact zero limits. Ten differ only in opposing variances. For these, Pinatubo layer C and B-Tm have the largest bounds at 16.628 and 14.076 ppm respectively, rounded up. Very small branch weights drive the log-prior term at these two surveys. The state and CDF bounds for Satsuma are below 0.005 ppm. The [ledger](bounds.csv) preserves every input difference, evidence limit, comparison with the earlier study and unrounded result.

The other six cases are shown below. All six differ in the radius. Askja additionally differs in directional support and Shikotsu-1 in axis scale. The largest computed shift in an axis-scaled training coordinate was below $2.4\times10^{-13}$ km.

| Survey | State TV limit (ppm) | CDF limit (ppm) |
|---|---:|---:|
| Aira-Osumi | 0.02920 | 0.02954 |
| Askja | 0.15682 | 0.15684 |
| Aso-4 | 0.06165 | 0.06191 |
| Hudson | 0.06140 | 0.06232 |
| Shikotsu-1 | 10.38055 | 10.38736 |
| Toya | 0.15552 | 0.15577 |

Each tabulated limit is rounded up. A change between the upper limits in the two studies need not indicate any change in the underlying probabilities. The [new derivation](../GEOMETRY.md) compares likelihood ratios in both directions and uses the span of signed log prior changes. It also integrates out the shared local bed. The earlier state included those effects explicitly. Both state bounds apply to the common label and regional coefficient distribution.

## Which events can use these limits?

**Common state.** The first limit bounds total variation (TV) of the label, 126 regional coefficients including padded zeros in the basis, and completed readings at bounded sites. It applies to a fixed set of labels even if that set is chosen after seeing these archived calculations. A particular restriction of a posterior renormalizes its probabilities and may increase the discrepancy.

For example, write $P$ for the complete label law using reconstructed geometry, $P'$ for the complete law using stored geometry, and $Q$ for fixed label weights in an approximation. The state bound $T$ implies

$$
\operatorname{TV}(P',Q)\ge\max(0,\operatorname{TV}(P,Q)-T).
$$

The same subtraction works for a lower bound on the probability that a component lies outside a specified list. This transfers bounds on a shared label statistic even when a field defined from the same coefficients would change. To use the [exact field separation argument](../FIELD-LAW.md), compare $P'$ with an approximation sharing the stored continuation and satisfying that argument's coefficient-law assumptions. No conclusion about finite map resolution follows.

**Changed readout.** A function of a state can change along with the parameters. The second limit bounds the difference of cumulative distribution functions (CDFs) at a fixed latent thickness or coherent volume threshold. It assumes a common location or common positive-area region in **axis-scaled disk coordinates**, using the matching equal-area ellipse for each model. This includes the whole-disk integral. A unit Jacobian alone cannot establish that two arbitrary geographical masks agree. When axis scales differ, applying the result to a fixed *unscaled* projected coordinate also requires a separate position correction.

The proof controls the change in log thickness at the same state outside a set of conditional probability at most $10^{-14}$ per law. The largest resulting log change bound was $2.13\times10^{-10}$ or less. A Gaussian density ceiling from the intercept controls the probability of crossing a threshold within this small margin. The upper bound on a change in a single CDF does not apply to arbitrary events on exact field functions, means of unbounded quantities, shifts of quantiles on nearly flat CDFs, or the integral of pointwise posterior medians.

## Verification and recovery

[Original geometric values](../continuation/continuations.json) · [Additional inputs](additional-inputs.json) · [Final limits](bounds.csv) · [Digests and statuses](receipt.json) · [Derivation](../GEOMETRY.md) · [Model-specific envelopes](../../../../../benchmarks/wrapped_angular/calibration_geometry_bounds.py) · [Driver](../../../../../benchmarks/wrapped_angular/calibration_geometry_report.py)

The envelope checks cover the true Gaussian likelihood at each label, including the $10^{-9}$ diagonal addition, and give no new random confidence statements. The largest discrepancy between the small-difference prior formula and direct log subtraction was below $4.46\times10^{-15}$. The mathematical inequalities assume real arithmetic. The implementation uses binary64 and has no directed-rounding guarantee.

Use the reference extraction, candidate model snapshot and packet locations in [the previous replication](../continuation/README.md#inspect-and-reproduce). The first command validates the saved inputs and reconstructs both sets of bounds. The remaining calculation also opens the original 29 packets, rebuilds both geometries and repeats the isotropic evidence calculation for each.

    python -m benchmarks.wrapped_angular.calibration_geometry_report \
      --output "$pub/geometry" --verify
    (
      cd "$model" || exit 1
      export PYTHONPATH="$model:$root"
      python -m benchmarks.wrapped_angular.calibration_geometry_report \
        --root "$ref" --output "$root/results/calibration/geometry-replay"
    )
    python -m benchmarks.wrapped_angular.calibration_geometry_report \
      --output "$root/results/calibration/geometry-replay" --verify
    python -m pytest -q tests/test_calibration_geometry_bounds.py \
      tests/test_calibration_geometry_report.py
