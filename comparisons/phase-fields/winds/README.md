# Can a layer measured elsewhere tell us the whole thickness here?

**Yes, when the way the layers spread is predictable.** In a synthetic eruption with a 90° wind shift, twelve readings of individual layers and three totals recovered the missing part of the deposit remarkably well. Change only how the layers divide that same deposit and the joint model predicts **worse than using the three totals alone**. Keep the ability to fit mixed observations. Require evidence for how the phases are linked before trusting the result.

[Design fixed before calculation](PLAN.md) · [Independent calculations and critique](READINGS.md) · [Every fit](scores.csv) · [Means](means.csv) · [Decisions](comparisons.csv) · [True areas and volumes](reference.csv)

![Two 1 cm maps and paired mean scores. In the first survey the joint median agrees with the true turned footprint. Changing the split sends the predicted lobe north and reduces overlap to 55.6%.](winds.svg)

The maps show the first indexed survey (mask, fold and repeat all zero), chosen for illustration after scoring. Both maps have exactly the same true total thickness everywhere, the same three distal measurements and the same errors. The teal area covers 13,390 km². Each dot records only one of the two layers. The orange line encloses the joint model’s median thickness of at least 1 cm. Both free medians match the true footprint in **this example**. The chart includes both masks, all four withheld regions and all four noise realizations at the default prior. North is up.

## What the comparison changes

The aim is final primary airborne bulk thickness $T=A+B$ at sections with **no readings of any kind**. All depths are in cm on the same intact surface. Each survey removes an entire 90° span. Six rays remain. At 5 and 11 km each ray has either A or B, and three rays also have a total at 26 or 38 km. Never enter a missing component as zero. At the 24 test points predict the noise-free final thickness, including in the early-visit experiment.

* **Joint.** Two tilted exponential lobes generate both the total and the local fraction $S=A/T$. One label assignment holds across the whole map.
* **Free.** Draw a total surface and a spatially varying fraction surface independently. Keep the same prior distribution for each of these two surfaces as in joint. A single fraction surface applies everywhere. This changes which A and B fields are likely, even though both models predict the same kinds of reports, $TS$, $T(1-S)$ and $T$. Rewriting the same assumptions as sums or fractions alone changes nothing.
* **Anonymous.** Keep the two readings on each ray together but average over both possible names independently for each ray. This withholds **which rays share a phase**. Simply renaming both layers everywhere would leave the total unchanged.
* **Distal** uses the three totals. **Proximal** uses only the twelve named readings in the joint model. **Bound** treats each part as a soft lower constraint on the total. **Naive** calls each part a total. **Full** gets one final cumulative reading at every training site. These controls use the same total library. None runs the released estimator.

The experiment deliberately gives the joint model an exact match in three worlds (aligned, turned and opposed) and the free model a special advantage in recombined. Truth outside the library, incorrect correlations and an unfinished phase test the risks of extrapolation. The [Pinatubo audit](../pinatubo/README.md) motivates a timing check. These are invented fields for development. They supply no new site data, eruption volumes or independent validation.

## Predicting the missing region

Mean continuous ranked probability score (CRPS) on natural log thickness, lower is better. The score rewards predictive distributions that put probability near the true value. Equal weight per test location, then per survey. A printed zero can be rounding. The two possible decay lengths have equal prior probability here.

| World | Joint | Free | Anonymous | Distal | Proximal | Bound | Naive | Full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Aligned | 0.0000 | 0.0071 | 0.0324 | 0.1253 | 0.0666 | 0.1280 | 0.4891 | 0.0092 |
| Turned | 0.0002 | 0.0703 | 0.0052 | 0.1857 | 0.0679 | 0.2312 | 0.4999 | 0.0603 |
| Opposed | 0.0000 | 0.0751 | 0.0083 | 0.4708 | 0.0979 | 0.6093 | 0.7975 | 0.0680 |
| Oblique | 0.4399 | 0.4851 | 0.4370 | 0.4926 | 0.3846 | 0.5116 | 0.6856 | 0.4170 |
| Broad | 0.2414 | 0.2541 | 0.2821 | 0.2427 | 0.2485 | 0.3647 | 0.8083 | 0.2614 |
| Recombined | 0.4392 | 0.0820 | 0.4984 | 0.1857 | 0.5045 | 0.3144 | 0.7270 | 0.0603 |
| Swapped | 0.3145 | 0.1218 | 0.0052 | 0.1857 | 0.4393 | 0.2312 | 0.4999 | 0.0603 |
| Early | 0.1541 | 0.4631 | 0.2755 | 0.4109 | 0.0679 | 0.4730 | 0.5122 | 0.0603 |

Each cell below gives the comparator’s score minus joint’s score with prior probability **0.5 / 0.2** for a long lobe. Positive favours joint. **Bold** meets the planned rule under both priors. The mean gain must reach 0.01, stay positive in each mask, win at least three folds and stay positive after removing any one fold. A dagger marks a warning under at least one prior for coverage, volume error or overlap. The [paired table](comparisons.csv) gives all 48 decisions and 26 warnings at full reporting precision.

| World | Against free | Against anonymous | Against distal |
|---|---:|---:|---:|
| Aligned | +0.007 / +0.008 | **+0.032 / +0.032** | **+0.125 / +0.127** |
| Turned | **+0.070 / +0.078** | +0.005 / +0.004 | **+0.185 / +0.223** |
| Opposed | **+0.075 / +0.101** | +0.008 / +0.008 | **+0.471 / +0.546** |
| Oblique | **+0.045 / +0.075** † | −0.003 / −0.016 † | **+0.053 / +0.086** † |
| Broad | +0.013 / +0.014 † | **+0.041 / +0.066** † | +0.001 / +0.069 † |
| Recombined | −0.357 / −0.351 † | +0.059 / +0.064 † | −0.253 / −0.218 † |
| Swapped | −0.193 / −0.181 † | −0.309 / −0.309 † | −0.129 / −0.091 † |
| Early | **+0.309 / +0.343** | **+0.121 / +0.185** | **+0.257 / +0.234** † |

* **Changing winds.** The gain over free clears the rule at 90° and 180°, and falls short for parallel lobes. The gain over anonymous falls short in both changed directions. The model learns a great deal from measuring the parts even without knowing which rays share a phase. Full totals can be less informative in this small library because the parts distinguish lobe pairs with similar sums.
* **Beyond the exact shapes.** Oblique has intermediate directions, lengths and tilt. Joint wins on average against free but loses the first fold and gives much narrower protection than its nominal intervals suggest. In broad, a thin, far-reaching component belongs to B. The mean gain over free exceeds 0.01, yet two folds favour free. Removing the strongest fold reverses the mean. **The proposed extension beyond the exact examples fails.**
* **Wrong relation or name.** In recombined the split comes from a different pair of lobes. Joint loses to free by 0.357 at the default prior. In swapped the observer misnames the layers on two adjacent rays, keeping depths unchanged. Joint loses to all three comparators. Anonymous is invariant to these local name changes.
* **Wrong date.** All distal readings in early include only half of B. Joint beats the other three leading fits, yet giving it the premature totals more than doubles the error score compared with proximal alone (0.154 versus 0.068). A relative win does not establish that the observed bed was complete.

**Additional checks prompted by review.** The alternating survey itself discloses which rays share a layer. With the pattern known and the assignments correct, averaging over the two possible global namings gives precisely the same total posterior as joint. Anonymous ignores that pattern and averages over 64 assignments. The contrast cannot isolate the value of the actual phase names. In aligned, one realization provides 96% of the gain over anonymous. Leaving it out gives only 0.0012 at either prior. Neither observation changes the fixed scoring rule. Overlapping folds and reused noise are paired stress tests, with no independent sample of eruptions.

## Isopachs, volume and uncertainty

Entries give **joint / free**, at the equal scale prior. Coverage is the fraction of test thicknesses in pointwise 5–95% intervals. A error is mean absolute error in the estimated proportion of the deposit that is A, in percentage points. Overlap averages intersection over union at 1 and 10 cm. Map error is mean absolute relative error in the **integral of the pointwise median map**. Volume hits count how often the central 90% interval of **integrated whole fields** contains the true volume. Volume CRPS uses untransformed km³.

| World | Coverage (%) | A error (pp) | Overlap | Map error (%) | Volume hits out of 32 | Volume CRPS (km³) |
|---|---:|---:|---:|---:|---:|---:|
| Aligned | 100.0 / 100.0 | 0.08 / 11.81 | 1.000 / 1.000 | 0.0 / 0.0 | 32 / 32 | 0.000 / 0.004 |
| Turned | 100.0 / 100.0 | 0.10 / 8.02 | 1.000 / 0.870 | 0.0 / 11.5 | 32 / 32 | 0.000 / 0.065 |
| Opposed | 100.0 / 100.0 | 0.05 / 6.79 | 1.000 / 0.940 | 0.0 / 3.7 | 32 / 32 | 0.000 / 0.032 |
| Oblique | 29.3 / 51.3 | 7.48 / 11.51 | 0.634 / 0.530 | 23.5 / 22.4 | 8 / 12 | 0.239 / 0.217 |
| Broad | 8.7 / 60.7 | 5.27 / 10.87 | 0.711 / 0.607 | 31.7 / 15.3 | 1 / 8 | 0.412 / 0.162 |
| Recombined | 14.3 / 100.0 | 11.40 / 6.93 | 0.582 / 0.883 | 35.4 / 9.1 | 7 / 32 | 0.280 / 0.054 |
| Swapped | 49.1 / 89.8 | 24.47 / 28.90 | 0.739 / 0.884 | 6.6 / 8.5 | 25 / 30 | 0.054 / 0.053 |
| Early | 64.2 / 46.9 | 6.86 / 9.54 | 0.754 / 0.605 | 2.1 / 16.3 | 30 / 20 | 0.017 / 0.115 |

A broad tail changes the question most sharply. Moving just 2.8 cm of B’s vent thickness from a 12 km to a 36 km length raises total volume from 0.8453 to 1.3071 km³. Joint improves overlap but its volume interval misses in **31 of 32 surveys at each prior**. Distal alone covers 28 of 32 at the default prior. Precise contour placement at two levels cannot certify the integral. On exact library examples, even zero-width intervals can cover a known atom. Neither extreme measures general calibration.

## The split can remain unknowable

Here the **readings themselves also stay fixed**, unlike recombined. Start with turned. Beyond 11 km progressively reassign B to A, reaching 40% by 26 km. With $q(r)=\min(1,\max(0,(r-11)/15))$, use

$$
A^*=A+0.4qB,\qquad B^*=B(1-0.4q).
$$

Every total stays fixed. At every proximal measurement $q=0$, so even exact observations cannot distinguish the two splits. B falls from **0.57726 to 0.39716 km³** while A rises from 0.26801 to 0.44811 km³. The best single estimate of B’s volume in the worst case still misses by half the gap, about 0.09005 km³. At 26 km and beyond the corresponding minimum worst absolute log error in B thickness is $\frac12\log(1/0.6)$, about 0.255. A correctly identified layer at those radii would distinguish these alternatives in principle. Another total anywhere would not.

The altered split lies outside the assumed simple joint geometry. This is a limit of the survey without that restriction. It does not establish a 31.2% uncertainty for an eruption. A physically credible model may narrow the possibilities. It must say what information justifies doing so.

## Decision and next measurement

Keep this as a reproducible development benchmark. No changes to released methods, accepted sites or validation. Before a field comparison, seek a section with both defensible distal phase attribution and a verified final window. Prioritize [the Mazama window](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive). For a further synthetic test, vary the phase observed independently across rays, withhold the sampling key, allow off-grid winds and broad tails, and score the value of a distal phase measurement against another total at the same cost. Freeze new worlds before tuning. Use separate field material for validation.

## Reproduce the study

From the repository root with the [tested dependencies](../../../requirements-tested.txt), run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m pytest -q tests/test_phase_winds.py
python -m benchmarks.phase_wind_study --verify
python -m benchmarks.phase_wind_figure --output /tmp/winds.svg
```

[Survey and posterior](../../../benchmarks/phase_winds.py) · [Map integration](../../../benchmarks/phase_wind_maps.py) · [Scoring and comparisons](../../../benchmarks/phase_wind_study.py) · [Figure](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks/phase_wind_figure.py)

Use `--output NEW_DIRECTORY` in place of `--verify` for new tables. The figure reads the archived means and recomputes the example. [Scores](scores.csv) identify world, long-scale probability, mask, fold, noise repeat and fit. Signed log error is prediction minus truth. Near and far absolute log errors separate the inner and outer two radii. Width uses log units. Blank share errors denote unscored quantities. [Means](means.csv) average the 32 rows in each group. Verification requires the full ordered roster, matching flags and keys, and numeric agreement to absolute $10^{-9}$ plus relative $2\times10^{-8}$. The [checks](READINGS.md) cover numerical changes, independently obtained values, costs and limits.
