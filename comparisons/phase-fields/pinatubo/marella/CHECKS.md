# Marella evidence and prediction checks

[Interpretation](README.md) · [Field evidence](EVIDENCE.md) · [Frozen geographic test](PLAN.md) · [Two exploratory tests](FOLLOWUP.md)

## Reproduce the calculation

Use the [tested dependencies](../../../../requirements-tested.txt) from the repository root. For the original calculations use the complete checkout with the cited Pinatubo input, packet and code. The scripts check hashes. The publication files and tests are sufficient to repeat the calculations. The proprietary paper is needed to repeat the geological reading.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m pytest -q tests/test_pinatubo_marella.py
python -m benchmarks.pinatubo_marella --jobs 3 --verify
python -m benchmarks.pinatubo_marella_folds --jobs 3 --verify
python -m benchmarks.pinatubo_marella_folds --jobs 3 --verify --refine
python -m benchmarks.pinatubo_marella_plot
python -m benchmarks.pinatubo_sections --verify
python -m benchmarks.wrapped_angular.verify --case pinatubo-1991-layer-c
```

To regenerate separately, use an empty existing directory with `--write --output DIR` in place of `--verify` in the three Marella computations. Use `--write --folder DIR` for the [figure](../../../../benchmarks/pinatubo_marella_plot.py). The comparisons use power 13 unless stated. Precision tests compare distinct quadrature budgets using the same scrambled sequences. A repeat verifies numerical reproducibility.

## Design and critique

18 December 2026 UTC. The [reader guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md) at `c91544d281076a596eb21e624b75cf55b92fc2ff` has SHA-256 `632f559bdd1ef2742766bd417ffda3ee5fd9bdcdb225969c4129370bea712a0c`. Separate readers used one thread each and private directories, with no external searches, wider intake or comparison until saving their answers. All knew their assignments. The first three had no proposed answer. The director knew the field paper, earlier survey and published reconstruction. The last two reviews were informed. Protected first notes can be checked only if the same authorized storage persists.

| Question and allowed evidence | Limit | First answer SHA-256 |
|---|---|---|
| Which phases, sample windows and contacts support each section? Paper in PLAN alone. Require matching labels, units and documented contacts. Challenge the vertical origin. | 8 min, 55 MB | `9863332b8d2af73b4cfa8409e117136faf1fe4f8ed3dfb9d0e54f8f5c0108f04` |
| Which local thicknesses in cm survive contact and scale checks? Same paper alone, Figs. 3–4 with other controls. Flag disagreement above the larger of 1 cm and 5%. | 9 min, 85 MB | `b0767c436fd8262a4385b324e531aff701636f2c36a17a11049762d09da12c9f` |
| Which localities fit the nominal and outer sectors? Ledger columns through the limits alone. Check identities, distances to 10 m and azimuths to 0.1°. | 6 min, 10 MB | `becd68bcd0f6dd3fc7b1568503682f7d1795ce16ca17ed7e4bf8c3dc6a8ba288` |
| Can the planned decision fail? PLAN, public inputs, code, dependencies and tests at `7dd94dca`. Look for any wrong row, score or breach of the plan tolerances. No experiment results. | 7 min, 20 MB | `edd5ccac37534a0703bb38df51a1339176d5fafdd0c3d0c59bc36a0bc5187d14` |
| Does the gain transfer? Study designs and tables, listed public inputs and implementation at `e22fe92a`. Recompute split membership, signs and sensitivity using FOLLOWUP. No new fits. | 6 min, 12 MB | `ea37fba327533379fc5f829ae6cb1054a01871a0d19b721af89543ac930a4333` |

**Director comparison.** Both paper readers recovered the same reported thickness. Rechecking pp. 553–556 and the rendered Table 4 confirmed the direction of sampling. The internal break remains uncertain. For a scale control I checked the three embedded illustrations of section 18. Starting at the top of each raster, approximate mixed spans in pixels divided by pixels per 10 cm are 220/17, 195/17 and 214/20. Even the two extreme results differ by about a fifth of the smaller span. The graphic reader also found possible leads at sections 2 and 4. Keep them provisional pending measured logs and station ties. No drawing supplies an input. An independent Vincenty inverse check and the director's WGS84 calculation agree on all eight IDs and the 713 m separation.

The method reviewer perturbed withheld responses and checked mixture tails. An initial run encountered a newer working tree, so the reviewer repeated the checks on the specified code by digest. Two numerical failure modes survived the first tests. In constructed data, 0.049 and 0.051 could pass a 0.02 tolerance despite opposite decisions. Computing a relative difference by division first could lose an exact ±20% change. [Regression tests](../../../../tests/test_pinatubo_marella.py) now check both cases. The [calculation](../../../../benchmarks/pinatubo_marella.py) compares five times the absolute difference to the original median with roundoff allowance. It checks decisions by node at both powers, with both regular boundary spacing and a centred coarse grid including endpoints. Those grids have 30 and 33 nominal nodes, respectively. The new checks change no observed decision.

Across the ten local fits the maximum coarse-grid endpoint change is under 0.015 cm and 0.00061 in probability. The largest pointwise change across powers is under 0.012 cm and 0.00009. All-site power 12 recovers the archived regional medians to better than 0.000001 cm. This compares the regional coefficients with the same solver. Replaying the saved field with both solvers changed medians by under 0.000001 cm. All 54 fits pass the native numerical checks. Minimum relative effective sample size exceeds 0.95 and retained preliminary screening mass exceeds 0.99998. Neither diagnostic bounds model error.

The transfer reviewer reconstructed the memberships and paired score changes. I checked the measured means, deletion arithmetic and archived minimum probabilities separately. For all 65 appearances of minima at power 12, log survival from the published CDF and the new default score agree within 0.000001. Replaying the [original splits](../../../../benchmarks/pinatubo_marella_folds.py) also recovers the archived point scores and both medians within 0.000001. The comparison uses new fits for the alternative model. Scores alone cannot reconstruct its full distributions.

## Which scores remain sensitive?

[Fit checks](fold-fits.csv) · [Refined checks](refined-fits.csv) · [Refined predictions](refined-events.csv)

Largest absolute score change across the two models, in nats, for every event exceeding 0.01 in either comparison in the four retested groups. The [locality ledger](../../../../data/audits/Pinatubo-1991/reaudit/localities.csv) gives the original event definitions.

| Group | Event | Power 12 to 13 | Power 13 to 14 |
|---|---|---:|---:|
| Geographic 2 | H01-16 interval | 0.0258 | 0.0072 |
| Geographic 2 | H01-19 interval | 0.0032 | 0.0193 |
| Geographic 3 | P7-008 measurement | 0.0110 | 0.0004 |
| Quadrant 3 | H01-19 interval | 0.0153 | 0.0076 |
| Quadrant 3 | H01-16 interval | 0.0309 | 0.0131 |
| Distal 0 | W09-47 reconstruction | 0.0209 | 0.0133 |

Three scores remain sensitive, including a new flag at H01-19. Keep individual tail magnitudes provisional. The [Hess table](../../../../data/sources/pinatubo-1991/hess-table-1.csv) gives 1–2 mm at SO-114-13 and 2–3 mm at SO-114-27. The latter is the largest single score loss at power 13 in quadrant 3 (−5.06). Both models put little probability in that thin interval. It contributes nothing to the measured comparison. The [mixed horizon](../../../../data/audits/Pinatubo-1991/reaudit/README.md#which-offshore-records-affect-the-reconstruction) W09-47 is a 1.5 cm estimate. Leaving its score out changes the distal measured mean from −0.0054 to +0.0005 at power 13. Both lie inside the margin. At power 14 all four measured groups keep their original classifications.

The largest mean loss among measurements occurs in geographic group 0. WW-17955-1 reports 0.1 cm against bed medians of 0.43 and 0.73 cm. Omitting all five measurements coded WW1 from that group's scores leaves a loss of 0.202 per bed. Omitting all 21 Figure 7 measurements from quadrant 0 leaves a loss of 0.140. These are exploratory deletions from the score comparison. The training observations stay fixed.
