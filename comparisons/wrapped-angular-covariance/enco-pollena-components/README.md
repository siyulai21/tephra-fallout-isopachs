# The part of the Pollena deposit that remains visible changes the prediction

[Registered experiment](design.md) · [Site audit](../../../data/audits/vesuvius-pollena-472/README.md) · [Separate volume study](../enco-pollena/README.md)

At 37 complete sections of the AD 472 Pollena deposit, hide either the main sequence or the late ash layer. Use the remaining part and the other sites to predict the recorded sum. **When the main sequence was revealed, assigning higher probability to seeing a large fraction of the sum gave the smallest mean Brier loss. When late ash was revealed, simply requiring the sum to exceed the part gave the smallest loss.** Both results held for every tested transport and training panel. They concern prediction at complete sections in this survey.

The [paired site records](joins.csv) show why these are very different tasks.

| Revealed thickness | Median sum / part | Above 1.25 | Above 2 | Above 5 | Above 10 | Above 20 |
|---|---:|---:|---:|---:|---:|---:|
| Main sequence | 1.154 | 11 | 1 | 0 | 0 | 0 |
| Late ash | 7.500 | 37 | 36 | 26 | 12 | 2 |

Counts are out of 37 each. Each row is a different prediction at the same sites. At the two most severe thresholds the small number of main-sequence losses limits interpretation.

## Prediction results

The primary loss is the mean of three squared probability errors, using strict thresholds of 1.25, 2 and 5 times the part. Weight all 37 sites equally. Smaller losses are better. The table shows the range across the original, normalized and tapered transport laws. [All 60 summaries](scores.csv) retain the separate laws, individual threshold scores, two higher thresholds and coverage counts.

| Revealed part | Other sites used in spatial model | Threshold | Uniform fraction | High fraction | Other-site ratios | Part equals sum |
|---|---|---:|---:|---:|---:|---:|
| Main | 36 sums | 0.09026–0.09050 | 0.07960–0.07963 | 0.06636–0.06639 | 0.08282 | 0.10811 |
| Main | 36 sums and 86 minima | 0.12638–0.12669 | 0.09421–0.09432 | 0.06657–0.06661 | 0.08282 | 0.10811 |
| Ash | 36 sums | 0.03243–0.03247 | 0.03566–0.03571 | 0.04946–0.04957 | 0.08282 | 0.89189 |
| Ash | 36 sums and 86 minima | 0.03897–0.03914 | 0.05496–0.05530 | 0.16061–0.16214 | 0.08282 | 0.89189 |

For the main sequence the high-fraction law improved on threshold completion at 30 sites in the first panel and 29 in the second. For ash it improved at only five and three. The sign of each mean difference persisted when removing any one scored site, including the site with missing erosion information. The uniform law also improved on the threshold score with the main sequence revealed and worsened it with ash revealed. The deletion ranges hold the other predictions fixed. They are descriptive sensitivity checks. Overlapping training sets, two related outcomes per site and the nonrandom sample prevent treating the scored forecasts as independent trials.

![Paired Brier differences by revealed component and training panel, showing the reversal in the fraction hypotheses](scores.png)

The scores do not show uniform calibration. When ash is revealed in the panel with minima, the high-fraction law puts only **2 of 37** observed sums in its central 50% interval. Threshold completion puts **32 of 37** there. With the main sequence revealed and the same training panel, high-fraction completion covers **30 of 37** in that interval. [All 2,220 forecasts](forecasts.csv) give the separate CDFs, including both sides of atoms, and the 50% and 95% coverage indicators.

### A check from complementary shares

The identical other-site scores follow from the paired totals. If the main share is $F$ and $t>1$, then $1/F>t$ exactly when $1/(1-F)<t/(t-1)$. The three primary thresholds map to the same set in reverse order. No complete section ties one of them. For the empirical reference, both the binary outcome and the probability from the other 36 sites are complemented after reversing the thresholds. This leaves the three-term Brier average unchanged at **each** held site. The rule that the revealed part equals the sum instead forecasts zero at every threshold, so its two mean losses add to one. Neither identity provides independent evidence from the other mask.

## Scope of the hypotheses

The threshold law conditions the would-be reported sum on exceeding the revealed part. The two fraction laws use an observed share independent of that sum, with a uniform density or density $3f^2$ on $(0,1)$. These act on the **reported** quantities, including scatter in the predictive sum. No extra rounding law or layer-specific measurement model is fitted. The two high-fraction hypotheses are separate. Each assigns its revealed share an expectation of 0.75, so the two cannot jointly describe shares that sum to one.

The historical survey has 51 sites with just the main sequence, 18 with just ash and 17 with both but possible erosion. The second panel enters all 86 as measurements at their recorded minima according to the historical convention. It changes the geometry too. The [inner continuation radius](geometry.csv) moves from 8.602 to 3.535 km and the opposing variances change. Neither conditioning on the minima alone nor a mechanism for selective preservation is identified by this panel change.

Missing an entire layer at a complete section may be a poor proxy for erosion, nondeposition, incomplete exposure or why a section was selected. This experiment supplies no correction factor for a real partial section. It leaves every reported layer, fitted model and volume estimate unchanged.

## Checks and reproduction

* All 123 accepted sites match the transcription, fitting input and reported table. Their projected and geographic coordinates are unique. The zero ash at T38 is kept explicit. The historically accepted sum at source ID 101, site Sez_3, has no erosion assessment. Every component thickness in the join is in cm.
* At each held site the other 36 sums and any permanent training rows determine the predictive mixture of 225,792 components. The locations, including the held location, fix each panel's geometry. The hidden sum enters only to score the forecast. The nonspatial reference uses each of the other 36 complete sections once.
* [Independent checks](checks.csv) use an unpartitioned conditional Gaussian calculation at the first, middle and last target of all six panel and transport combinations. The largest total variation between component weights is below $5.20\times10^{-13}$. The maximum absolute differences are $1.26\times10^{-8}$ or less for log weights, $7.42\times10^{-10}$ for log means, $4.10\times10^{-11}$ for variances and $1.20\times10^{-11}$ for predictive probabilities. Multiplying a withheld sum by eleven left its fitting calculations unchanged. None of the finite-threshold parametric probabilities underflowed.

Run from the repository root. The two training panels across three transports took about 296 single-thread CPU seconds. The tables below are restored from the [fixed historical edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). Add `--resume` to the calculation after an interruption to read completed blocks with matching source hashes.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
root=results/numerics/frozen
out=results/numerics/pollena-components
mkdir -p "$root"
git archive 61df518fd05b28c0ea04cea0beaa04af0586c3d4 data/datasets.json data/inputs \
  data/audits/vesuvius-pollena-472/localities.csv \
  data/audits/vesuvius-pollena-472/workbook-rows.csv | tar -x -C "$root"
python -m benchmarks.wrapped_angular.enco_pollena_mask --root "$root" --output "$out"
python -m benchmarks.wrapped_angular.enco_pollena_plot --input "$out" --output "$out/scores.png"
python -m pytest -q tests/test_enco_pollena_components.py tests/test_enco_pollena_mask_study.py
```
