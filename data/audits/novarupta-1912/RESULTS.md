# Novarupta · A similar volume can hide an incompatible distribution

[Reconstruction](../../../eruptions/novarupta-1912/README.md) · [Evidence decisions](README.md) · [Design](DESIGN.md) · [Frozen comparisons](ROSTER.md) · [Directional control](FOLLOWUP.md)

**Publish provisionally.** The cumulative map integrates to **20.53 km³** of bulk primary airfall. Its distal extrapolation is in tension with published layer estimates. Preserved sections help predict other complete sections even though they can miss part of the fall. Isolated layers selected for their composition behave quite differently when treated as cumulative endpoints.

![Four omitted section predictions, volume by distance and area under 10 cm or more of fallout](comparison.png)

## How much fallout is thinner than 1 cm?

**Updated after checking the original publications.** The [four accumulated volumes](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/novarupta-1912/READINGS.md#which-volume) give a weighted ceiling near 10.5%. The 7% row is genuine. The [geographical comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/novarupta-1912/README.md) rules out changing only the exterior beyond 643 km as a solution under the published layer assumptions.

**Original exploratory check after fitting.** [Fierstein and Hildreth 1992, pp. 679–681](https://doi.org/10.1007/BF00430778) and [Hildreth and Fierstein 2012, p. 87](https://www.arlis.org/docs/vol1/D/795250655.pdf#page=103) describe roughly 9–14% of each layer's volume outside its own 1 cm isopach. The initial check below used 14% as the largest reported share pending inspection of Table 7 and the original integrations. The authors logged 382 sections and inferred about 17 km³ in total, including 8.8, 4.8 and 3.4 km³ assigned to successive episodes after allowing for delayed settling. The layers we can measure in the field are depositional packages. Reassigning glass to the episode that erupted it is a different operation.

Our map puts **6.62 km³, about 32.3%**, where the *total* bed is thinner than 1 cm. This discrepancy cannot be explained simply by adding overlapping layers. Let $T=\sum_k T_k$ with all $T_k$ nonnegative, in the same physical units and state of preservation. Wherever $T<h$, every layer is also thinner than $h$. Hence

$$
\frac{\int_{T<h} T\,dA}{\int T\,dA}
\leq \frac{\sum_k \int_{T_k<h} T_k\,dA}{\sum_k \int T_k\,dA}
\leq \max_{k:\,V_k>0} \frac{\int_{T_k<h} T_k\,dA}{V_k},
\qquad V_k=\int T_k\,dA .
$$

Even if all the layers reached 14%, the fraction for their sum could be no larger. This is a consistency test on proposed fields with a common domain, definition of a contour footprint and exhaustive layer coverage. It does not establish the true fraction or a bound on nature. Separate thinning fits need not sum to a cumulative median. Differences in extrapolation, survey coverage, mixing corrections or the definition of volume outside a contour could break the comparison. In particular, fitting one curve to each area's ranked thicknesses loses the geographic overlap. Do not rescale the deposit to force agreement.

**Check the integration.** The [signed median grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/novarupta-1912/results/wrapped-angular-covariance/median-grid.npz) is piecewise bilinear in log thickness on equal-area polar coordinates. Split each angular cell. At every radial knot take the lesser and greater log thickness of the two edges. Linear interpolation of these extrema bounds all the intervening rays. For the lower volume integrate the lower envelope where even the upper is below 1 cm. For the upper volume integrate the upper envelope wherever the lower is below 1 cm. Split at every crossing and integrate $r T(r)$ analytically in each piece. This includes disconnected regions. With 16 subdivisions the bounds are 6.60898–6.63426 km³ (32.19–32.32% to the displayed precision). Independent tensor Gauss integration of the plotted interpolant at orders 4, 8 and 16 gives 6.62056, 6.62157 and 6.62188 km³, recovering 20.53009 km³ overall. The numerical enclosure applies to this interpolant, ignoring roundoff. It measures neither grid approximation nor geological uncertainty.

The [survey extent](https://github.com/siyulai21/tephra-fallout-isopachs/blob/55adcc1ec0fcb57a1445500af38f1a65ea4ac657/comparisons/README.md#catalogue-results) gives a separate check. 43.3% of the volume lies outside the stations' convex hull and 22.4% beyond the farthest radius of 643.18 km. Location outside the hull and thickness below 1 cm are different criteria.

## Which field choices matter?

[All 42 comparisons](sensitivity.csv) · [Medians and quartiles at 21 locations](site-checks.csv) · [Four common omitted sections](withheld.csv)

The [published grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/55adcc1ec0fcb57a1445500af38f1a65ea4ac657/eruptions/novarupta-1912/results/principal-volumes.csv) integrates to 20.53009 km³. The table below uses the same direct field quadrature for every fit. Distance is equal-area radius, volume is km³, and area is km². Minima, including those in the challenges, are fitted at their endpoints. The principal **14.2–76.6 km³** conditional interval comes from coherent whole-deposit draws. The alternative fits describe sensitivity to evidence choices and carry no assigned probabilities.

| Fitting choice | Total | Within 30 km | Beyond 500 km | Area ≥1 cm | Area ≥10 cm |
|---|---:|---:|---:|---:|---:|
| Principal | 20.52 | 3.53 | 6.03 | 305,703 | 17,563 |
| Remove 17 marine beds | 22.71 | 3.49 | 6.78 | 328,874 | 26,068 |
| Remove 17 soil profiles | 19.00 | 2.64 | 5.40 | 301,479 | 17,535 |
| Remove both groups | 20.52 | 3.06 | 5.07 | 282,552 | 26,688 |
| Add BB20 at 7 cm | 24.89 | 3.51 | 9.38 | 397,510 | 18,781 |
| Add E and H sample endpoints | 16.53 | 0.60 | 3.45 | 314,775 | 19,531 |
| Add endpoints, fix directional mode | 16.22 | 0.62 | 3.41 | 306,772 | 19,656 |

**Retain the selected soils and marine beds.** Dropping both groups reproduces the principal volume to two decimals but increases the 10 cm footprint by 52%. The 30–200 km contribution grows from 5.67 to 7.00 km³. Removing just the Shelikof stations enlarges the 10 cm area by 35%. Removing the four beds thicker than 20 cm gives 20.15 km³. Using the entire mixed cap at 657K1 has little effect. Loss at the thin rooted soil and duplication among the closely spaced island profiles remain worth checking, with totals of 21.25 and 20.58 on omission.

**Defer three Gulf beds.** Taking BB20 at face value adds 4.37 km³, of which 3.35 lies beyond 500 km. The 1 cm footprint grows 30%. BB24 and BB25 together enlarge it 22%. Check [the core records](README.md#gulf-of-alaska) before relying on any of the three. In contrast, taking all the floodplain material at KIZHUYAK as a depth of 96 cm gives 20.93 km³. A small volume response cannot establish primary origin.

**Retain Katalla with a warning.** Omitting the reported quarter inch gives 18.27 km³, omitting the six early reports gives 17.65, and omitting Katalla and the three eastern Brown Bear cores gives 18.40. The triplet alone has the opposite effect when omitted (22.01). The location, measurement method and coverage of the distal fall matter. Neither a historical estimate nor closely grouped cores resolve the full thin deposit.

**Keep the section readings provisional.** Omission of the tallest section gives 19.34 km³. Excluding tentative material in S1 gives 19.49 and more than halves the local median. Revising the contacts at S6 or S7 gives 20.46 or 20.49. Using 9.5 cm at S8 gives 19.58, using the nearby historical proxy gives 20.53, and dropping the three uncertain coastal totals gives 20.84. Moving S9 to the other catalogue position gives 21.13. Retain the [source choices](PLATE.md) on stratigraphic grounds. Agreement with an expected volume was never the selection criterion.

## What does a minimum mean?

The distinction appears even in training. The observed totals S5–8 are 341, 637, 469 and 129 cm. With all four included their fitted medians are 310, 665, 362 and 71 cm. Adding the 13 selected sample endpoints drops these predictions to 31, 33, 28 and 20 cm. The volume decreases 19.5%, narrowly missing the planned 20% flag. Within 30 km it decreases about 83%. Removing two possible repeats among the extra sites gives 16.20 km³. None of these results justifies treating a layer sampled for glass chemistry as a known cumulative section.

| With S5–8 omitted together | S5 | S6 | S7 | S8 | Typical error factor |
|---|---:|---:|---:|---:|---:|
| Principal rules | 106.3 | 134.6 | 70.8 | 25.1 | 4.77 |
| Include selected layer endpoints | 23.3 | 25.1 | 20.5 | 15.2 | 16.40 |
| Include endpoints, hold directional mode fixed | 23.2 | 24.8 | 20.2 | 15.0 | 16.58 |
| Omit all nine preserved minima | 19.2 | 19.5 | 19.4 | 17.1 | 18.05 |

Each entry is the median thickness in cm, with the final column showing the exponential of mean absolute log error. **Every treatment misses all four by over a factor of two.** These related, selected targets, including uncertain S5, are a development challenge. The test compares model medians with preserved depths. The catalogue's geographic folds score predictive distributions under the observation model. Good average interval coverage there does not preclude a large systematic miss here.

In the original roster only the three treatments adding selected horizons switched to local direction. We then repeated them using the principal polar mode. The severe errors persist. This controls the switch, leaving changes in station geometry and support. It neither isolates the effect of values alone nor tests a joint latent phase model. **Retain the current fitting rule for actual surviving minima.** Defer a change to phase inference until a comparison predicts measured components and cumulative totals on disjoint exposure groups. Include a baseline that drops isolated chemical samples. Distinguish a complete section, a truncated section, a selected layer and an unknown layer assignment.

## How far do the contours move?

[Transects](reach.csv) are an exploratory follow-up to the volume comparisons. Keep the same equal-area rays through Knife Creek (S2), South Trident (S6), BB20 and Katalla even if the station is omitted. Take the outermost crossing, interpolating in log thickness versus radius. Count disconnected portions. A blank distance means no crossing on that ray. Both samplings (513 and 1,026 radii including the vent) agree on all 96 presence decisions. The largest crossing shift on refinement is 0.021 km.

* On the BB20 ray, taking the bed as a 7 cm total extends the 1 cm crossing from 638 to 790 km. If focusing added material and there were no losses, the 7 cm could instead be an **upper limit**. Keeping it censored then gives 620 km and 20.02 km³. Loss and redistribution can coexist, so neither interpretation enters the principal data.
* Removing marine and soil records together pulls the 1 cm contour on the S6 ray from 421 to 256 km even as the 10 cm contour on the BB20 ray expands from 159 to 203 km. Along the Katalla ray, dropping that report alone pulls the 1 cm contour from 431 to 379 km.
* With the 13 selected endpoints, none of these four rays reaches 100 cm. All four reach it in the principal fit. The change warrants testing sample selection in a model of individual components before making geological inferences about the proximal lobe.

## Checks and replay

[Study design](DESIGN.md) at `3e8b2b06`, [roster](ROSTER.md) at `1604c6ca`, citation correction at `f5a5a776`, [exploratory direction check](FOLLOWUP.md) at `434770f0`. The principal fitting table has SHA-256 `da4e050fd5b2d7b9bb28ad6369a0e55190239912ad5080d00ca045cafc0c6183`. The [comparison code](../../../benchmarks/novarupta_sensitivity.py) supplies the exact removals, positions and alternatives for each row. The principal input uses the same [published wrapped angular fit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/novarupta-1912/results/wrapped-angular-covariance/README.md). The other runs refit the same model family. Only the three controls fix continuation explicitly. No other model family was evaluated.

All 42 regional checks passed. With two [quadrature rules](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/input_experiment.py) and seeds 67957 and 81119, the largest relative change in a total or band volume was below 0.0007%, in a threshold area below 0.14%. The 20% flags in the original contrasts and directional controls are the total for `distinct`, `focus`, `endpoints-polar` and `distinct-polar`, the 1 cm area for `focus` and `mixed`, and the 10 cm area for `land`, `land-no-soils` and `no-shelikof`. Compare site medians by ID to the principal column to find twofold changes. For instance, the median at BB5 drops by over 90% with all marine sites removed. Predictions at retained sites describe fitted behaviour. The eight transect runs repeat seven cases with matching areas and volumes and add one upper-limit case.

Use the [installed commands](../../../docs/QUICKSTART.md) from the repository. Use one numerical thread per worker. The full fit and all challenges are expensive. For a short check use the first four commands below. For a partial replay of either run collection use `--only` with space-separated run names, unique per directory. Export requires all runs. Compare the exported CSV files with the adjacent tables at numerical precision.

```sh
python -m benchmarks.novarupta
python -m scripts.build_catalogue --verify
python -m benchmarks.wrapped_angular.thin_fallout eruptions/novarupta-1912/results/wrapped-angular-covariance --check-order 16
python -m pytest -q tests/test_novarupta.py
work=$(mktemp -d)
tephra-isopachs fit --model wrapped-angular-covariance novarupta-1912 --numerics accelerated --output "$work/fit/wrapped-angular-covariance"
python -m benchmarks.novarupta_sensitivity "$work/challenges"
python -m benchmarks.novarupta_sensitivity "$work/challenges" --export
python -m benchmarks.novarupta_reach "$work/transects"
python -m benchmarks.novarupta_reach "$work/transects" --export
python -m benchmarks.novarupta_comparison "$work/comparison.png"
```
