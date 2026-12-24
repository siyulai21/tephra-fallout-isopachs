# Can a named layer help predict the whole fall at a new site?

**Yes at some locations. Two different ways to model the layers gave almost the same total forecasts.** For the 472 CE Pollena eruption at Vesuvius, the strongest benefit from seeing main beds came at Poggiomarino and Striano. They are only 1.83 km apart.

The joint model failed the [criterion to advance](PLAN.md). Keep the released reconstruction unchanged. These previously studied sections provide a development comparison. They cannot validate the physical completeness of a deposit or its volume.

[Data interpretation](CHECKS.md) · [Design](PLAN.md) · [Information controls](CONTROL.md) · [Follow-up](FOLLOWUP.md) · [Scores](average.csv) · [Reproduce](#reproduce)

## What was visible

The [workbook](../../../data/sources/vesuvius-pollena-472/README.md) separates the main sequence, which already includes some ash, from a later ash package. We use 37 [paired sections](sites.csv) where the audit accepts their sum. We measure success against that recorded sum. There is no second, independently measured total. The [source checks](CHECKS.md#what-the-columns-support) explain why the metre conversion and separation of units are reasonable but uncertain.

In each of [15 tests](support.csv), remove a whole geographic group, including all its readings, before fitting. The 23 paired sites near Nola, Saviano and Cimitile count as one group. At the remaining sites keep only sums at 13 km or farther. Closer in, reveal either the main bed or the late ash. No component is shown at a target. This differs from [completing a partly visible section](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-pollena-fractions/README.md). The mask is artificial. It separates observation type from unknown natural losses.

- **Joint fields** model two positive thicknesses with shared spatial variation. Each prediction adds the two simulated thicknesses in centimetres.
- **Spatial fractions** model total thickness and the varying share of the main bed. Both formulations use the same spatial kernels and log ratio. Both update the probability of which layer thins more slowly.
- **Single-field controls** see the same visible depths. One fits them as totals. Another gets only the information that the total is at least this large. A third omits the near sites entirely. A visible layer need not behave like a fixed detection threshold.

## Total forecasts

The continuous ranked probability score (CRPS) penalizes a predictive distribution for missing the recorded log thickness. **Lower is better.** Scores below give each geographic group equal weight. “By section” instead gives each of the 37 profiles equal weight.

| Training rule inside 13 km | Main visible | Ash visible | Main by section | Ash by section |
|---|---:|---:|---:|---:|
| Joint fields | 0.2293 | 0.2728 | 0.4135 | 0.3029 |
| Spatial fractions | 0.2292 | 0.2669 | 0.3899 | 0.2975 |
| Visible thickness as total | 0.2454 | 0.8415 | 0.3165 | 0.9973 |
| Exceedance only | 0.3960 | 0.2990 | 0.6339 | 0.4392 |
| Omit near sites, cumulative field | 0.2971 | 0.2971 | 0.4311 | 0.4311 |

The joint model needed a 0.02 improvement over each control and a stable direction across sensitivity checks. Its mean differences from spatial fractions were +0.00007 for main and +0.00586 for ash. Treat the first as indistinguishable at this precision. Tightening the ratio prior even reversed the small ash difference. Switching which component was visible by sector gave 0.2883 versus 0.2831. See the [paired contrasts](contrasts.csv), including each group deletion, both fixed thinning assignments and coverage.

Treating ash as the whole bed led to systematic underprediction (mean signed log error −0.893, 27% coverage for nominal 90% intervals). Joint and fraction models gave 93% and 100% coverage with ash visible. With the main bed visible, fitting the visible depth as the total beat both by section but lost by group. These observations do not determine the correct treatment of eroded beds.

## Where the extra information helped

![Map of paired sections and group gains. Poggiomarino and Striano have the two largest gains, both smaller under the two-kilometre exclusion.](geography.png)

In a [second calculation](FOLLOWUP.md), hold the model fixed and add a partial reading where all proximal observations had been omitted. The table shows **reductions** in log-total CRPS for joint fields. Positive values mean improvement. In the second row remove any training group with a paired site within 2 km of a target. This affects eight of the 15 groups. We reuse the results for the other seven.

| Scoring rule | Add main | Add ash | Add main, scoring without the two southern sites |
|---|---:|---:|---:|
| Original groups | +0.0709 | +0.0287 | +0.0055 |
| Wider exclusion | +0.0437 | −0.0073 | +0.0006 |

At the wider separation, section weighting gives **−0.0186** for adding main. The two southern sites retain unusually large gains even after removing each from the other's training set. Omitting both from scoring almost erases the average gain. This is an exploratory check prompted by the scores. It leaves the original fits and decisions intact. [All group gains](gains.csv) · [Second calculation](challenge.csv)

## What changes if the training sums are known?

When all paired training sections supply sums alone, joint log-total CRPS is 0.2135. Revealing both parts everywhere gives 0.2177. The split improves from 0.4950 to 0.4137 on log-ratio CRPS. In the fraction model, revealing both parts improves the split from 0.4978 to 0.4096 and leaves total CRPS at 0.2132, as expected from its independent total and ratio priors. Complete phase logs can help answer a different question even when they add little to a total forecast.

The [released wrapped model](../../../docs/methods/wrapped-angular-covariance.md) was also refitted outside every test group. On paired sums alone it scored 0.3386. Including the 86 natural minima at their reported depths where available improved this to 0.2556. The simpler cumulative model moved the other way, from 0.2132 to 0.2690. These controls differ in coverage and field assumptions. None resolves preservation.

**Extrapolation remains poor.** At Ariano, ID 307, the only distant pair, the nearest remaining paired section is 40.57 km away. Its 5 cm main bed and 7 cm late ash give 12 cm. The joint median with both parts known elsewhere was 5.00 cm. The wrapped median rose from 1.41 to 3.05 cm on including natural minima. Seek independent complete sections along and across that gap before interpreting the distal partition or a volume. Most field support is to the northeast and east.

## Reproduce

From the repository root use the [tested environment](../../../requirements-tested.txt) on Linux x86-64, CPython 3.12.14. The primary implementation at `1ccbd1600df6edfae35e2b743aaa0362bd8042f7` produced the [first results](https://github.com/siyulai21/tephra-fallout-isopachs/tree/0b32d6c31420d15c3467b23c7a5c23d6fcf89263/comparisons/phase-fields/pollena). The second calculation, checks against missing entries and figure are at `ff2fb4514e3a69f43fed7535a0f049e7ecbf3c2e`. The programs read the public evidence directly. Verification writes no catalogue products.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m benchmarks.mediterranean_airfall --verify
python -m pytest -q tests/test_pollena_fields.py tests/test_pollena_challenge.py
python -m benchmarks.pollena_study --jobs 3 --verify
python -m benchmarks.pollena_challenge --jobs 3 --verify
python -m benchmarks.pollena_figure --verify
```

- [Forecast model](../../../benchmarks/pollena_fields.py) · [Study](../../../benchmarks/pollena_study.py) · [Second integrator](../../../benchmarks/pollena_challenge.py) · [Figure](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks/pollena_figure.py)
- The [site table](sites.csv) maps source IDs to the workbook and fitting file. X and Y are relative km in UTM 33N. The [support table](support.csv) describes paired training sites. Bearing is clockwise from grid north.
- The [forecast table](scores.csv) contains 3,367 scored distributions. Target is log cm or log main/ash. Low, median and high are the 5th, 50th and 95th percentiles. Error is predicted median minus observed. Assignment names the broader component, mixture updates prior odds, and tight halves ratio standard deviations. Efficiency is the smallest effective fraction across proposal samples and any mixture. Power is the base-two exponent per assignment. The [averages](average.csv) include group deletion extrema for individual models. [Contrasts](contrasts.csv) delete the same group from both sides.
- [Precision](precision.csv) keeps both runs of the refined panel. **90 of 91** final checks passed. Leave the split with main shown and broader ash fixed in the joint law unresolved. The [numerical review](CHECKS.md#how-a-numerical-check-passed-with-the-wrong-answer) includes a counterexample to relying on run agreement. The [878 follow-up scores](challenge.csv) retain both net sizes. For wider comparisons use the wider row when present, otherwise the original-distance row. Figure verification requires the same rendering stack.
