# A smaller upper limit at 1.4 cm

[Supplementary plan](PLAN.md) · [Original comparisons](../unscreened/comparisons.csv) · [Averaging assumptions](../AVERAGES.md) · [Site evidence](../SOURCES.md)

**At 1.4 cm the full calculation gives a slightly smaller upper limit on the exceedance probability than the archived forecast.** The direction at 1.35 cm is still open. Both forecasts still put the report above their central 95% interval under every co-located averaging law in scope.

The comparison is between two model calculations at one held-out survey location. $P$ retains the original Gaussian label and bounded-reading mixture before posterior screening. $Q$ uses the 8,192 ordered weighted entries in the historical approximation. Each probability below is the supremum, over the allowed finite weighted averages, of reaching the stated thickness. The limiting probability need not be achieved at any one section count.

| Thickness | Full $P$ (%) | Refined $Q$ (%) | Original $P-Q$ (ppm) | Refined $P-Q$ (ppm) |
| --- | ---: | ---: | ---: | ---: |
| 1.35 cm | 2.37751 to 2.39556 | 2.39524 to 2.40129 | −293.28 to +7.83 | −237.69 to +3.10 |
| 1.4 cm | 2.27185 to 2.28929 | 2.28934 to 2.29539 | −291.00 to +4.01 | −235.26 to −0.60 |

Displayed endpoints round outward. One part per million (ppm) is $10^{-6}$ in probability. The [difference table](comparisons.csv) uses full precision and opposite endpoints. The smaller endpoint separation at 1.4 cm is only $6.06\times10^{-7}$ after allowances. A sign this small has no direct archaeological interpretation.

## What changed

This was a **post hoc** response to the widths of two unresolved intervals. Only the deterministic integration of the historical comparator changed. Doubling the number of cells from 8,192 to 16,384 halves the [bracket widths](grids.csv). The nested limits passed component and aggregate checks for both directions. The [adaptive controls](controls.csv) for packet indices 7104 and 1595 fell inside the corresponding finer brackets at both thresholds.

The [full calculation's limits](../unscreened/README.md) are unchanged. Its original simultaneous 95% simulation event protects these selected comparisons under the same ideal random sampling and exact arithmetic assumptions. The full intervals include the original cumulative-weight sensitivity and $10^{-8}$ probability allowance. The refined comparator is widened by $10^{-9}$. These allowances do not certify every floating-point error. No new simulation or change to the source interpretation enters. The calculation assumes co-location and cannot establish the actual count, averaging rule, preservation or spacing of the archaeological sections.

## Replay and first guard failure

The first implementation computed the sums and then [stopped](initial/failure.json) on a mistaken check for 16 scalar controls. The [original selection rule](../../../../../benchmarks/wrapped_angular/calibration_kostenki_report.py) chooses one representative for each of two noise groups. Two thresholds and two directions therefore give **eight** checks. No comparison was saved or inspected from that attempt. The [correction](initial/change.patch) uses the original normalized weights for the index selection and checks all eight ordered identities against the original roster. Reversing the patch recovers the first script with SHA-256 `27d7b5e6ca4849dc9db8d1bc6bd0012fcf3bff29f0c1ae50bc21232df85a492c`.

To check the [receipt](receipt.json), both parent archives and all table bytes from the repository root, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=comparisons/wrapped-angular-covariance/calibration/kostenki/refinement
python -m benchmarks.wrapped_angular.calibration_kostenki_refinement --output "$out" --verify
python -m pytest -q tests/test_calibration_kostenki_refinement*.py
patch -Rs -o - benchmarks/wrapped_angular/calibration_kostenki_refinement.py \
  < "$out/initial/change.patch" | sha256sum
```

Use `--produce` in place of `--verify` with a fresh output directory to write an independent set of tables.
