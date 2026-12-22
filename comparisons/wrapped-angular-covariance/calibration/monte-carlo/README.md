# How precisely were the volume quantiles simulated?

**The upper endpoint is harder to reproduce than the median.** Across 29 surveys the typical 95% Monte Carlo range for the simulated median extends by a factor of 1.024 from the reported estimate. For the 97.5th percentile that factor is 1.166. In the historical experiments, a single extra inclusion for tapered advection disappears under [fresh simulation](conditional/).

These are sampling errors conditional on the fitted posterior and final spatial grid in the [29-case edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). They cannot diagnose an incorrect physical tail, an omitted component, a coarse spatial grid or an ambiguous field record. The median here is the median of **whole-deposit volumes** from coherent draws. The integral of the pointwise median thickness map is a different estimand.

![Relative Monte Carlo bounds on the three volume quantiles, with all 29 surveys ordered by their upper endpoint precision](precision.png)

In the separate [prospective study of 252 numerical laws](prospective/), the conditional precision calculation leaves 33 interval decisions unresolved. Comparisons between averaging schemes and reporting rules depend on different experimental designs.

## Survey-level precision

For a reported quantile $Q$ with limits $l,h$ use $\max(Q/l,h/Q)$ as the excursion factor. The table gives medians over surveys and counts exceeding a descriptive factor of 1.2. Such a range does not establish that the simulation error exceeded 20%.

| Probability | Median factor, one survey | Above 1.2 | Median factor, all 29 simultaneously | Above 1.2 |
|---:|---:|---:|---:|---:|
| 0.025 | 1.040 | 0 | 1.049 | 3 |
| 0.500 | 1.024 | 0 | 1.030 | 0 |
| 0.975 | 1.166 | 10 | 1.215 | 19 |

The survey-level ranges jointly protect three quantiles for one posterior. The wider ranges jointly protect all 87. Both account for the five possible sample sizes in the release procedure. The [plan and derivation](PLAN.md) use a fixed-threshold Chernoff bound for independent, unequal-probability draws. Independent integer order-statistic inversion reproduced all limits. Cases with fewer available refinement steps remain covered by the five-budget correction.

The largest excursions for the upper endpoint occur at Enco, Aso-4, Hudson and Taupō. The original algorithm compared successively refined and split estimates. It passed its draw checks in 28 surveys. The checks and these probability bounds answer different questions. Enco alone failed the original check. Even after 131,072 draws its reported upper endpoint of 3,095 km³ has a survey-level sampling range of 2,316–4,161 km³. Better sampling alone cannot make the [Enco tail](../../enco-tail/) physically credible.

[All quantile estimates, limits, ranks and input digests](quantiles.csv)

## Can simulation alone explain a change in historical coverage?

In the [production replay](../historical/production.csv), all fits passed the release checks. The nominal intervals include 10 of 14 targets under local-direction, 10 under normalized transport and 11 under tapered advection. These fractions count dependent targets, including two pairs with identical observations. A historical target is inside the conditional equal-tail 95% interval precisely when its conditional cumulative probability is between 0.025 and 0.975.

Using simultaneous 95% Monte Carlo bounds on all 42 probabilities gives **ten resolved inclusions for each method**. Three targets are excluded above the upper endpoint under all three methods, including both hidden deposits. Only the fourth decision differs. The independent reconstruction of the historical volumes changes none of the 42 counts.

| Method on `multi_lobe-91` | At or below truth | Estimated probability | Simultaneous range | Original decision | Precision check |
|---|---:|---:|---:|---|---|
| Local-direction | 124 / 8,192 | 0.01514 | 0.01009–0.02160 | Outside | Below |
| Normalized transport | 35 / 2,048 | 0.01709 | 0.00759–0.03222 | Outside | Unresolved |
| Tapered advection | 825 / 32,768 | 0.02518 | 0.02167–0.02903 | Inside | Unresolved |

The other multi-lobe survey, `multi_lobe-90`, changes classification from the old short simulation to the production local-direction replay. Its production CDF range of 0.02691–0.03502 clears the inclusion threshold even after simultaneous correction. The original short calculation stays in the record.

The [independent follow-up](conditional/) resolves both uncertainties for `multi_lobe-91`. The CDF ranges are 0.012887–0.021087 for normalized transport and 0.023852–0.024693 for tapered advection. Both lie below 0.025. That study controls the two newly simulated decisions jointly. The previous simultaneous limits and production scores remain unchanged.

[Counts, input receipts and probability bounds](truth.csv)

## What did pairing the saved populations add?

The two populations sample the same bins of cumulative mixture probability. Their discordant threshold indicators estimate variation within a bin. The [follow-up design and proof](PAIRED.md) test a direct exponential bound using that discordance, a variance bound using Bennett's inequality, and an intersection of the direct and original bounds with an explicit error split. Every attainable rank was checked. Each accepted set was nonempty and connected.

Each cell below gives the number of narrower ranges out of 29 and the median ratio of new to original log width, followed by the minimum and maximum ratios. A ratio below one is narrower. Each method protects all 87 endpoints together.

| Method | Lower | Median | Upper |
|---|---|---|---|
| Direct paired | 1 · 1.129 (0.954–1.348) | 10 · 1.025 (0.876–1.078) | 5 · 1.118 (0.653–1.290) |
| Bennett | 0 · 1.085 (1.012–1.270) | 7 · 1.044 (0.904–1.097) | 3 · 1.088 (0.573–1.388) |
| Protected intersection | 0 · 1.026 (1.007–1.182) | 7 · 1.031 (0.917–1.070) | 4 · 1.016 (0.686–1.112) |

Pairing can be informative in particular tails. For Enco the direct method narrows the simultaneous upper-endpoint range from 2,182–4,534 to 2,452–3,954 km³. Across surveys, all three alternatives have greater median width at every endpoint. The direct method and the intersection leave three historical classifications unresolved. Bennett leaves nine. All three leave both uncertain `multi_lobe-91` decisions unresolved.

Keep the original Chernoff ranges as the main diagnostic. Pairing assumes the original unsorted population order, equal bins and independent random variates. Only two samples describe each bin. Where indicators often disagree, little variance reduction remains to offset the cost of bounding that variance or the conservative exponential inequality. The tilt is fixed ahead of observing discordance and may be inefficient in an individual tail. Separate procedures have separate error guarantees. Selecting the narrowest after seeing the results would forfeit the stated simultaneous protection. Treat the protected intersection as a prespecified comparison.

[Paired endpoint results](paired-quantiles.csv) · [Paired historical checks](paired-truth.csv)

## Replay of the 31-survey catalogue

**The archive fixes the simulated values. A seed alone did not recover six of the simulations.** This separate check uses the [31-survey release](https://github.com/siyulai21/tephra-fallout-isopachs/tree/8aecb3c10ed2e47bdec7a6e6b1839eee4744cc67). The historical estimates above still describe 29 surveys.

For all 31, the 425,984 saved volume draws reproduce the printed quantiles. We checked the recorded refinement histories and the final population splits. Only Enco failed the release draw check. To quantify sampling precision, [binomial ranks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/v0-legacy-docs-archive/docs/methods/quantile-ranks.md) protect 93 endpoints and five possible budgets together at 95%, conditional on the fitted laws, independent within-budget simulation and the final grid. On the **same draws**, these limits are narrower at every endpoint than the simultaneous Chernoff limits. Here the factor is the larger of estimate / lower limit and upper limit / estimate. The ratio of upper to lower limit measures the full span.

| Volume quantile | Median factor, Chernoff | Median factor, binomial | Factors above 1.2, Chernoff → binomial | Binomial spans above 1.2 |
|---|---:|---:|---:|---:|
| 2.5% | 1.0492 | 1.0461 | 2 → 0 | 2 |
| Median | 1.0304 | 1.0257 | 0 → 0 | 0 |
| 97.5% | 1.2153 | 1.1954 | 20 → 15 | 27 |

We then regenerated coherent fields from each saved posterior. At the archived count every indexed volume agreed to relative tolerance 10⁻⁷ in 25 surveys. The other six differed at **every** index (18,432 in total). A separate sample stored in each posterior uses seed 31657, 32 fields per population. The stored population, bin, design and shape labels agreed. These labels can be shared by different mixture entries. In these six surveys each of its 64 coefficient vectors differed by more than 10⁻⁷ in at least one coordinate, before integration. This localizes a discrepancy upstream of quadrature. A [covariance factor](../../../../src/empirical_isopach/models/wrapped_angular/field.py) can change sign or rotate inside an eigenspace while preserving the Gaussian distribution. The [factor check](https://github.com/siyulai21/tephra-fallout-isopachs/blob/v0-legacy-docs-archive/docs/methods/quantile-ranks.md#can-a-change-of-factor-explain-the-coefficients) across 301 sampled covariance groups gave relative discrepancies under 4 × 10⁻¹⁴. A change of factor is consistent with these coefficients given the reconstructed picks. The check cannot establish the cause for the separate volume draws.

| Survey | Draws per population, saved → replay stop | Change in 97.5th percentile, saved count | Change at replay stop |
|---|---:|---:|---:|
| Aira | 1,024 → 1,024 | +1.50% | +1.50% |
| Askja | 1,024 → 1,024 | +6.32% | +6.32% |
| Aso-4 | 1,024 → 4,096 | +2.98% | −4.55% |
| Hudson | 4,096 → 4,096 | −5.81% | −5.81% |
| Shikotsu-1 | 1,024 → 4,096 | +11.34% | +1.81% |
| Tōya | 1,024 → 4,096 | −1.63% | −1.33% |

Both columns use the archived percentile as denominator. At 1,024 draws per population the upper endpoint changed from the preceding 256-draw estimate by 20.6%, 12.4% and 18.9% for Aso-4, Shikotsu-1 and Tōya. Each failed the 12% refinement criterion despite passing split and spatial checks. Each passed at 4,096. Enco again exhausted its budget with a warning.

All regenerated endpoints fell inside the original simultaneous sampling ranges, both at fixed count and after stopping. Two apparent rankings reversed. Hudson's lower endpoint rose from 2.076 to 2.127 km³ across Neltume's 2.085. Aso-4's upper endpoint moved from 3,482 to 3,586 km³ at fixed count, then to 3,324 at the new stop, below Youngest Toba Tuff's 3,364. Both pairs have overlapping numerical ranges. Leave those orderings unresolved. Agreement within a range is a diagnostic. The coverage statement concerns fixed-law quantiles, independent of any comparison chosen after replay.

### Repeat the check

From the repository root with NumPy 2.4.6, single-thread OpenBLAS, CPython 3.12.14 or 3.11.18, run the [read-only calculation](../../../../benchmarks/wrapped_angular/calibration_precision.py) below. On this system both installations produced identical JSON lines. Numerical libraries and hardware can change regenerated fields. Use the same input edition when comparing runs and check for all 31 lines before summarizing.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m benchmarks.wrapped_angular.calibration_precision --root . --catalogue --regenerate
```

Omit `--regenerate` for a shorter check of the saved draws, ranks and small sample. The full check uses seed 72821, both archived spatial rules, batched annular integration and every population size through the later of the archived budget and first current stop. `regeneration.archived_budget` compares the indexed fields through their integrated volumes. `regeneration.current_stop` gives the replayed histories. The largest relative difference at one index can reflect a different random draw there. Compare quantiles before drawing a conclusion about volume. The output identifies the archived engine by its reported hash. This reuses the posterior packets with the current reader and sampler. The original software environment and fitting step are outside this replay.

## Reproduce

The following commands reproduce the original 29-survey analysis.

Use the project environment at the repository root. These commands use the [original precision calculation](../../../../benchmarks/wrapped_angular/calibration_precision.py), [paired extension](../../../../benchmarks/wrapped_angular/calibration_pairs.py) and [figure code](../../../../benchmarks/wrapped_angular/calibration_precision_plot.py). No eruption fit is rerun. The historical checks replay the raw populations from the published calibration archives.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
archive=results/calibration/precision-reference
out=results/calibration/precision-check
pub=comparisons/wrapped-angular-covariance/calibration/monte-carlo
mkdir -p "$archive"
git archive 61df518fd05b28c0ea04cea0beaa04af0586c3d4 -- data/datasets.json 'data/inputs/*.csv' \
  'eruptions/*/results/wrapped-angular-covariance/report.json' \
  'eruptions/*/results/wrapped-angular-covariance/earth-integrals.json' | tar -xf - -C "$archive"
python -m benchmarks.wrapped_angular.calibration_precision --root "$archive" --output "$out"
python -m benchmarks.wrapped_angular.calibration_pairs --root "$archive" --baseline "$out" --output "$out"
python -m benchmarks.wrapped_angular.calibration_precision_plot "$out"
python -m benchmarks.wrapped_angular.calibration_precision --root "$archive" --output "$pub" --verify
python -m benchmarks.wrapped_angular.calibration_pairs --root "$archive" --output "$pub" --verify
```
