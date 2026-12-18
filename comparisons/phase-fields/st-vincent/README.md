# Do measurements of one layer improve predictions of two?

**La Soufrière, St Vincent, April 2021.** A field team can distinguish basal lapilli (U1) from overlying ash (U2) at some sections. Elsewhere it might only report their combined depth. If the team reported just U1 near the vent, should we use those readings to predict U1 + U2 at new sites?

**Keep the layer names. Check the value of the extra readings against leaving them out.** Both models beat treating the visible layer as the whole early deposit in all 48 planned comparisons. Neither consistently beat omission. At a 4 km gap the layer readings helped on average because the remaining sums alone gave much poorer forecasts. At 1 km, removing one southwest group from scoring reversed the sign of every single-layer gain over omission.

[Design](PLAN.md) · [Site depths in cm](sites.csv) · [Group membership](splits.csv) · [Predictions](forecasts.csv) · [Scores](contrasts.csv) · [Independent checks](CHECKS.md) · [Field audit](../../../data/audits/soufriere-st-vincent-2021/README.md)

![For the joint model, errors for U1, U2 and omission rise from 0.174, 0.142 and 0.154 at 1 km to 0.290, 0.295 and 0.331 at 4 km. Removing nearby sums makes both layers more valuable on average.](gaps.svg)

## Which deposit?

The test covers **preserved U1 + U2** at 58 accepted sections with two positive readings in [Constantinescu et al., Table S1](https://doi.org/10.6084/m9.figshare.23507363.v1). All 58 targets are arithmetic sums. We hid layers to imitate mixed reporting. No second team measured these exact sums for validation. The actual companion depths at 14 other sites remain unresolved. We use those sites only in a separate check.

At Richmond Vale Academy, S1 3 records 0.5 + 4 cm. [Horwell et al., Table 1](../../../data/sources/soufriere-st-vincent-2021/horwell-table1.csv) gives the same **45 mm** in samples SV_10–12, then 20 mm each for U3, U5 and U6 in SV_06–09. Seven tabletop specimens represent five unit depths. Counting each once gives **105 mm** if the beds form one disjoint stack. The samples were collected on 26 April and may have seen rain. U4 and U7 have no depths there. [Cole et al., Fig. 2](../../../data/sources/soufriere-st-vincent-2021/cole-figure2.jpeg) shows higher beds at section 3. These overlapping records illustrate why extrapolating the early sum to the entire April eruption would be unsafe. See [other station checks](CHECKS.md#field-evidence) and the [whole-sequence audit](../../../data/audits/soufriere-st-vincent-2021/sequence/README.md).

## The comparison

We hid one of 19 geographic groups at a time and excluded training sites within **1 km**, then **4 km**, of any member. Every method predicts the same held-out sites. Among remaining sites within **5 km of the vent**, we supplied either U1 alone, U2 alone, both layers, their sum or nothing. Farther from the vent, we supplied only sums. A separate control passed each visible layer to a cumulative model as if it were the sum.

The **joint** model fits two correlated fields of log thickness. The **fractions** model fits a field for the log sum and an independent spatial field for log(U1/U2). Both add layers in physical units. We matched their expected log sums and spatial covariances before seeing the training depths. With only sums the two prediction rules agree exactly. With one layer they can differ. [How the calculation works](CHECKS.md#prediction-and-its-limits)

Loss is the average squared error in the natural log of the sum in cm, first within each group and then equally across groups. **Gain** is reference loss minus model loss. The [predeclared test](PLAN.md#decisions-and-checks) required ≥0.02 against each control at each gap, still positive after deleting any one group from scoring. This is a practical screen. The groups share training data and the screen supplies no significance level.

| Visible layer and model | Gain over literal use, 1 / 4 km | Gain over omission, 1 / 4 km | Groups better than omission, 1 / 4 km | Gain for the log ratio over omission, 1 / 4 km |
|---|---:|---:|---:|---:|
| U1 joint | +0.220 / +0.127 | −0.020 / +0.041 | 11 / 10 | +0.137 / +0.046 |
| U1 fractions | +0.223 / +0.128 | −0.017 / +0.042 | 11 / 10 | +0.161 / +0.040 |
| U2 joint | +0.059 / +0.080 | +0.013 / +0.036 | 9 / 14 | +0.091 / −0.323 |
| U2 fractions | +0.060 / +0.082 | +0.014 / +0.038 | 8 / 14 | +0.092 / −0.305 |

At 4 km, U2 helps predict the sum while **worsening the split** under both rules. The ratio loss increases even after every single group deletion. At 1 km the joint U2 gain for the sum is +0.063 with equal site weights. Excluding group 3 reduces that to −0.004. Weighting by site rewards performance where more sections were sampled. Neither average measures error over the area of the deposit.

## Which observations made the difference?

The [exploratory follow-up](FOLLOWUP.md) changed the exclusions independently for proximal layers and for more distant sums. For example, excluding layers within 1 km and sums within 4 km gives +0.066 for U2. Removing the 1–4 km band of U2 observations as well reduces the gain to +0.036.

Averaging the two orders of removal gives the following changes in gain. The last column is the effect of removing layers after sums minus the effect of removing layers first.

| Joint model | Removing layers first / last | Removing sums first / last | Mean layer effect | Mean sum effect | Interaction |
|---|---:|---:|---:|---:|---:|
| U1 | +0.038 / −0.013 | +0.075 / +0.023 | +0.012 | +0.049 | −0.052 |
| U2 | −0.013 / −0.030 | +0.054 / +0.036 | −0.021 | +0.045 | −0.017 |

The two mean effects add to the change in gain between gaps, up to rounding. The average effect of removing sums stays positive under every single score-group deletion for both layers and all three prediction rules tested. **Absolute performance got worse** between equal gaps. For example, the joint U2 loss increased by 0.153 while omission loss increased by 0.177. The same ordering need not hold in a particular valley.

- **Southwest, group 3.** The 1–4 km band contains layer sites 74 and 75 and sum sites 36 and 37. At site 67 the observed depth is 2 + 5 = 7 cm. With both gaps at 1 km, the back-transformed log forecasts are 2.96 cm with omission, 2.18 with U1 and 4.01 with U2. Removing just 74 and 75 brings them to 2.96, 3.03 and 3.05 cm. Across the eleven targets the U1 gain changes from −0.562 to +0.025. Compare the [earlier separate-unit test](../../../data/audits/soufriere-st-vincent-2021/geographic/southwest/README.md), which also varied site 48. Here 48 belongs to the held-out group.
- **East, site 68.** The measured sum is 15 cm. Removing 17 sum sites while holding the layer gap at 1 km drops the omission forecast from 13.27 to 4.18 cm. U1 gives 8.72 cm after that removal. The large gain reflects a smaller underestimate. Removing this group from that comparison changes the mean U1 gain from +0.055 to −0.017.

[All four combinations](crossed.csv) · [Gains and absolute losses](crossed_gains.csv) · [Changes by group](effects.csv)

## Is the extra model complexity justified?

Revealing **both** proximal layers instead of their sum gave the joint model −0.005 and +0.011. Resolving **every** training sum gave +0.012 and +0.039. At 1 km, deleting group 51 takes the latter gain to −0.005. At site 51 alone the reference gives 7.74 cm and the joint rule gives 5.93 cm for a 2.1 cm bed. With all pairs, the two models agree on the split and improve log-ratio loss by 0.711 and 0.222 over sums alone. Shortening the assumed correlation length to 1.5 km reverses the 4 km ratio result to −0.413.

The all-pairs joint rule passes both gaps for log sums only if we restore the disputed printed value at 28 or reverse the assumed ratio trend. [The source and training effects](CHECKS.md#the-disputed-reading-at-28) explain why the choice matters. Supplying the original singletons as well changes geography and selection. Neither law gains consistently over the other there. Using an exact Gaussian update for all observed phases first [changes individual forecasts](CHECKS.md#prediction-and-its-limits) but leaves the main decision intact.

**Decision, 18 December 2026 UTC.** Retain the experiment as a development benchmark. Keep the released model, inputs and volumes unchanged. The sums are selected, the scales were informed by this survey, and off-island thickness and later deposition remain untested. On a new survey, fix the geographic groups and phase assignments before scoring. Vary the availability of actual cumulative sections separately from that of phase-resolved sections. Seek measured upper contacts and collection dates where the full deposit is the target.

## Reproduce

Use the [tested dependencies](../../../requirements-tested.txt) and run from the repository root. The [check record](CHECKS.md) gives expected counts, sources, limits and durable revisions.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.st_vincent_phase_gaps --verify
python -m benchmarks.st_vincent_crossed --verify
python -m benchmarks.st_vincent_gap_plot --verify
python -m pytest -q tests/test_phase_projection.py tests/test_st_vincent_phase_gaps.py
```

To propose a correction, cite the S1 number, source table or figure, units and the contact or measurement you would change. See [contributing](../../../CONTRIBUTING.md).
