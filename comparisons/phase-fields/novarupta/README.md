# Can a thin ash layer recover a missing Novarupta section?

[1912 eruption and maps](../../../eruptions/novarupta-1912/README.md) · [Field evidence](../../../data/audits/novarupta-1912/LAYERS.md) · [Mathematics](METHOD.md) · [Study plan](PLAN.md) · [Reproduce](#reproduce)

**The extra readings helped predict nearby Layer H. They did little for the whole deposit.** At 12 sites with cumulative thickness, adding isolated E and H readings improved seven forecasts. Typical error fell from a factor of 2.02 to 1.97. When we hid four southeastern sections together, all four forecasts on the log scale gave less than half the measured thickness. The extra readings made the average error worse.

**Publish a research method. Defer a change to the reconstruction.** The [joint calculation](METHOD.md#conditioning-on-measured-sums) lets a layer constrain its own field while respecting measured sums. It addresses a mathematical failure of the faster approximation. The field evidence still falls short of the planned improvement. The catalogue keeps the provisional 72-site reconstruction and 20.5 km³ bulk volume. No new field volume was inferred here.

## Which measurements enter?

Focus on the first 60 km from the vent. Take 12 measured totals and seven minimum depths from the [reported input](../../../data/inputs/novarupta-1912-airfall-reported.csv). Use each minimum at its stated depth in training. Test it only for underprediction. Leave out the S65 interval. At nine of these 19 stations we can also separate E, H or both. The **paired** calculation uses those 14 layer readings and the 19 cumulative readings, with each sum tied to its components.

The **layers** calculation adds four E and ten H values at 13 other working positions, with both layers at S70. We leave S76H out because its distinct section number shares a rounded position with S7. We protect two more possible overlaps together. See the [station check and conflicting scales](../../../data/audits/novarupta-1912/LAYERS.md). This is a deliberately selected chemical sample set. Its distribution cannot establish the frequency of thin, missing or unrecognized deposits.

At each position the positive fields are E, H and all other primary fallout W. Every realization has $T=W+E+H$. E and H mark depositional intervals that include delayed settling. The rest can contain products of several explosive episodes. The model cannot attribute that remainder to particular phases. It assumes common thickness units and preservation, with an explicit sensitivity to incomplete sections.

## Directly conditioning on sums

Hold out every reading within 2 km of the test station. For the gap remove S5–8 together and their neighbours. Use the same 8 km spatial length and 0.5 log correlation of each ash layer with W in both treatments. These are fixed research assumptions. See [all 74 predictions](allocation-student.csv) and [integration diagnostics](integration-student.csv).

| Held evidence | n | Paired loss | Layers loss | Improved | More than twofold misses, paired → layers |
|---|---:|---:|---:|---:|---:|
| Measured cumulative thickness | 12 | 0.703 | 0.678 | 7 | 5 → 4 |
| Minimum depth | 7 | 0.232 | 0.137 | 2 | 1 → 1 |
| Isolated E | 4 | 0.140 | 0.163 | 1 | 0 → 0 |
| Isolated H | 10 | 0.485 | 0.346 | 7 | 3 → 1 |
| Four cumulative sections together | 4 | 1.073 | 1.128 | 1 | 4 → 4 |

Loss is mean absolute natural log error. For minima use only positive log shortfall and count predictions below half the minimum. Exponentiating mean absolute error gives a typical multiplicative factor. The mean signed measured error is +0.125 paired and +0.128 with layers. For the gap it is −1.073 and −1.128. These folds share training data. The gap repeats four of the 12 targets. The criteria required at least 0.05 improvement, majority gains, no gap deterioration and stability across assumptions. The measured gain of 0.025 and the deteriorating gap both fail.

| Section | Measured cm | Paired cm | Layers cm |
|---|---:|---:|---:|
| S5 Lower Mageik Creek | 341 | 150 | 132 |
| S6 South Trident | 637 | 259 | 246 |
| S7 Katmai River | 469 | 138 | 131 |
| S8 Geographic Harbor | 129 | 34 | 34 |

These are exponentiated mean log predictions. S8 moved from 33.7 to 33.8 cm. The slight improvement leaves a large miss.

**What if we need thicknesses that add up?** The [experimental package model](../../../src/empirical_isopach/models/README.md#experimental-allocation-of-observed-thickness) averages each component in cm under the same conditional distribution and sums those means. In S5–8 order, the paired arithmetic means are 208, 383, 233 and 44 cm. Including isolated layers gives 182, 362, 221 and 44 cm. Large possible depths have more influence on this summary. Both treatments still underestimate every section. This check followed the original forecast comparison and leaves its log scores unchanged.

## How much depends on geography?

The faster **affine projection** allowed a wider challenge. The graphic and contrasts below refer to that approximation. Its scores are useful for prediction comparisons. Its component outputs can violate a [necessary consistency condition](METHOD.md#one-deposit) for conditional means.

![Inner stations, four-section gap and change in H prediction with the withheld area](geography.png)

* **Dependence on the rest of the deposit.** At correlations 0, 0.5 and 0.9, measured loss improved by 0.007, 0.024 and 0.038, while gap loss rose by 0.011, 0.054 and 0.102. At −0.5 measured loss worsened by 0.021. Across 36 setting and correlation combinations only three measured gains reached 0.05. The 36 comparisons reuse one survey.
* **Scope matters.** At 0.5 the projected measured losses were 0.716 from totals alone, 0.712 with pairs, 0.687 with the extra layers, and 0.848 if we called those same isolated depths totals. The last treatment increased gap loss to 1.840. See also the [earlier all-distance endpoint failure](../../../data/audits/novarupta-1912/RESULTS.md). Different domains and predictors preclude comparing their error factors as a model contest.
* **One site matters.** S64 west of Overlook Hill supplied 83% of the net measured improvement at 0.5. Removing it from the score leaves a gain of 0.0046. The seven measured sites inside the cumulative training hull had mean loss 0.873 with layers, the five outside 0.427. All four gap sites were inside. The hull alone misses a lack of local support.
* **A counterexample found in review.** Removing both S37 and S84 turned a 0.054 gap loss increase into a 0.063 decrease. Repeating the gap with only S37 suppressed gave a 0.060 decrease. Suppressing only S84 gave a 0.051 increase. S37 is the isolated H sample near S4 at Katmai Pass. The conclusion depends on one geographic choice even when scores use the same targets.

**Can H transfer to a new area?** Adding the samples improved H against paired in all 36 settings. The [follow-up](SECTORS.md) also compared against a fixed 8 cm and interpolation from isolated H alone. Seven of ten H targets are northwest. When that quadrant is hidden only three isolated H values remain. With the published positions at 0.5, local H loss was 0.345, versus 0.502 for the constant and 0.436 from isolated H alone. Removing a whole quadrant changed those losses to 0.535, 0.502 and 0.693. Rotating the boundaries 45° gave 0.467, 0.502 and 0.548. None of 12 combinations of sector orientation, alternative distances and nonnegative coupling cleared the 0.05 gain against both paired and constant. The result supports investigating local interpolation. Regional transfer remains uncertain.

**Next evidence.** Seek independent cumulative beds with resolved contacts west of Overlook Hill and across the southeastern gap. Measure the whole section and the fine markers at the same exposure, record erosion and the search route, and distinguish late settling from flow contacts. Leave these development scores out of independent validation.

## Reproduce

For the installed implementation use `637d722be3933d15db84933fe2e2f83f903f5649` or a compatible checkout. For the earlier benchmark alone use `b57ee936f00691847401ba3d861e7f539545651c`. Use the [tested stack](../../../requirements-tested.txt). Keep BLAS single-threaded. From the root run

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m benchmarks.novarupta
python -m benchmarks.novarupta_triplet
python -m benchmarks.novarupta_sectors
python -m benchmarks.novarupta_coherence
python -m benchmarks.novarupta_allocation
python -m benchmarks.novarupta_allocation --refine-gap
python -m benchmarks.novarupta_allocation --student
python -m benchmarks.novarupta_triplet_figure /tmp/novarupta-geography.png
python -m pytest -q tests/test_novarupta_triplet.py tests/test_novarupta_allocation.py
~~~

The original allocation command reproduces **two unresolved folds**. Replace the four gap rows for each method with the matching refined results, keeping all 64 single-site integrations. The separate Student run is preferred. Compare the [training masks](folds.csv), [affine predictions and projected log RMS](forecasts.csv), [group scores](scores.csv), [sector predictions in cm](sectors.csv) and [numerical record](METHOD.md#verification). The sector table gives omissions from the named main roster, with separate E-only and H-only additions and simple benchmarks. Its `same` column uses only isolated samples of that marker. The allocation tables give natural logs of cm and use the same masks as `main`. All methods omit every target's companion readings.

The design at `473afef8` preceded numerical results. The only ledger change before computing was the excluded S76H link and explanation at `054ffc1b`. The [geographic follow-up](SECTORS.md), [consistency check](COHERENCE.md), [conditional calculation](ALLOCATION.md), [refinement](REFINEMENT.md) and [weight repair](TAILS.md) were recorded in sequence after earlier results were seen. All are development work.
