# How a single log changes the Mount St. Helens reconstruction

At **2.59 km** from the vent, the airborne bed in [USGS Professional Paper 1250, Fig. 359](../../../../data/audits/mount-st-helens-1980/reinspection/VISUAL-CHECK.md) reads **17.7–18.0 cm** in column A1. With only the original 180 sites, the nearest of which lies 10.37 km away, the median regional map predicts 3,926 cm at A1. Adding that column alone reduces the map integral from **3.820 to 0.654 km³**. Yet omitting A1 from the revised survey changes its integral by just 0.00072 km³.

![The first 3 km dominate the old integral. Adding column A1 increases the relative posterior odds of the 48 km core without the partial sections and decreases them with the partial sections.](profile.png)

The two groups of bars start separately from the original 180 sites. The second group also includes 20 partial sections. Each row adds the named graphical logs to that group's base. A1 is a **column identifier**, distinct from the blast unit of the same name. The profiles exclude direct blast emplacement. The [source audit](../../../../data/audits/mount-st-helens-1980/reinspection/README.md) explains the graphical limits, component assignments and checks against other stations.

## From observations to a map

The [original study design](../design.md) keeps the same source-scale grid and the established rule that fits each partial bed at its reported minimum. The [12 refits](profile-fits.csv) all pass the posterior checks and both whole-Earth integration rules agree to within 0.009%. Here volumes integrate the pointwise median at the finer quadrature. The [case page](../../../../eruptions/mount-st-helens-1980/README.md) also gives the principal raster integral, a separate discretization, and a coherent-draw interval.

| Evidence added to the original 180 | Nearest (km) | Median at A1 (cm) | Median at vent (cm) | Integral (km³) |
|---|---:|---:|---:|---:|
| None | 10.37 | 3,926 | 33,297 | 3.82019 |
| Five graphical logs except A1 | 10.37 | 4,135 | 34,987 | 3.97482 |
| Only A1 | 2.59 | 34.65 | 36.75 | 0.65440 |
| All six graphical logs | 2.59 | 38.07 | 40.32 | 0.65428 |
| Twenty partial sections | 8.42 | 0.82 | 0.71 | 0.58536 |
| Partial sections and the other five logs | 8.42 | 0.86 | 0.74 | 0.57909 |
| All 26 additions | 2.59 | 4.83 | 8.88 | 0.57981 |

The first 3 km in the [annular integration](profile-annuli.csv) account for 2.449 km³ in the old map. Every observation in that fit lies outside the disk. Replacing that extrapolation affects the rest of the map too. Across the [180 matched sites](profile-predictions.csv), 66 regional medians change by at least a factor of two, with a median absolute factor of 1.82. At CAREY1 the 20 cm observation stays fixed while the regional median falls from 38.37 to 2.60 cm. These are in-sample comparisons.

The regional field represents only part of what can vary in the model. At A1 the revised regional median is far below the logged bracket, even with A1 in the fit. The model allows locally correlated variation in the bed and independent scatter. A stable integral can conceal large changes at a particular site. The [independent volume checks](../../../../data/audits/mount-st-helens-1980/reinspection/VOLUME-CHECK.md) also distinguish fresh ash, settled thickness and mass. None of these refits establishes an original bulk volume.

## The effect of A1 reverses

The [subset table](subsets.csv) bounds the posterior probability of each core scale and each local length **before any screening or sampling**. Each of the 128 distinct evidence sets uses all 225,792 proposals. The six bits of the subset index, starting at the least significant, stand for A1, A3, B5, C1, C2 and C7. We condition on the point observations and enclose the *joint* conditional mass of the remaining Gaussian box. The [derivation](../design.md) is analytical. Values in the tables use ordinary double precision and rounded output.

* Without the 20 partial sections, the 12 km core has probability 0.97855 before adding the logs and 0.97955–0.97979 after adding the five other logs. Adding A1 to those five brings it down to 0.50848–0.51170.
* With the 20 sections, the 48 km core has probability 0.99364 before adding the logs. After all six the probability is 0.82650–0.82882.
* In every one of the **32** matched subsets of the five other logs, adding A1 increases the natural log odds of 48 versus 12 km by 5.99–6.23 without the partial sections. With the partial sections it decreases them by 1.85–2.04. The [Shapley averages](influence.csv) over all 720 orders are bounded by +6.1026 to +6.1161 and −1.9533 to −1.9359, respectively. Neither odds ratio is a volume ratio.

The survey bearings enter twice. The main calculation (`subset`) recomputes both the shape prior and the angular attenuation of the polar mean. The planned `fixed-prior` calculation holds the prior at its full-survey value. A further diagnostic (`fixed-both`) holds the mean attenuation there as well. This extra check arose during implementation after identifying the second bearing dependence. All subsets use the polar law. The innermost radius changes the continuation inside the empty disk and leaves the likelihood at retained sites unchanged. With both bearing effects fixed the two intervals for A1 are still +5.3691 to +5.3825 and −1.9533 to −1.9359.

Do not substitute the weights in the screened refits for these bounds. For example, the revised fit assigns 0.032593 to the 12 km core while the corresponding full-law interval is 0.031921–0.032425. This is a detectable approximation in the routine fit despite its internal checks. These bounds alone do not propagate that discrepancy to a map or integral.

## Reproduction

Run from the repository root with the [tested dependencies](../../../../requirements-tested.txt). The scientific specification uses the model of the design. For the refits we used the registered accelerated arithmetic of revision [5570b366](https://github.com/siyulai21/tephra-fallout-isopachs/tree/5570b366e13399526e18171dbd93b0278c415418). Its fingerprint and the three analysis modules are recorded in [profile-engine.json](profile-engine.json). The files under `src` contribute to the engine fingerprint, including map assets. Use a separate directory so subsequent changes there do not affect the replay.

```bash
root=$PWD
run=$(mktemp -d)
git archive 5570b366e13399526e18171dbd93b0278c415418 src | tar -x -C "$run"
input="$root/data/inputs/mount-st-helens-1980-reinspection-fitting.csv"
(
  cd "$run"
  export PYTHONPATH="$run:$root" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -m benchmarks.wrapped_angular.helens_influence --input "$input" --output tables
  python -m benchmarks.wrapped_angular.helens_profile_fits --input "$input" --output tables --numerics accelerated
)
python -m benchmarks.wrapped_angular.helens_profile_plot --output "$run/profile.png"
python -m pytest -q tests/test_helens_influence.py tests/test_field_partition.py
```

The plot reads the checked-in tables. Compare the regenerated tables in `$run/tables` with this directory. The tests compare the conditional density with direct factorization, integrate an actual six-dimensional event with independent quadrature, enumerate all orders and verify the evidence masks, annular sums and paired predictions. The numerical screen, map and event calculations address different errors. The interpretation of a minimum as a full thickness remains a shared model assumption in every row using partial sections.
