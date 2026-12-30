# Directional support at different distances in single-field SPS

**Development result. Keep the published fit.** This experiment improves Glacier Peak B and two synthetic tests of near-source bias. It also loses one spatial holdout and slightly increases catalogue error. It changes neither the joint solver nor publication defaults. All comparisons start from `bc668d4`, with the existing segmented exponential continuation and no change to the terminal screen.

## Why a crest can miss the deposit

Four thick sections 4–23 km east of the Glacier Peak vent shifted the 1 cm tip from 110.25° to 84.75°. The original distance and thickness weighted bearing still points at 114°. The initial footprint permits a crest within a broad cone around that bearing and uses observations at any range to determine angular gaps. A skewed ellipse can fit distant thicknesses on its flank. Six starting conditions converged on the same solution. The raw crest near 81° leaves the subsequent steering fit too little room to recover.

## A soft constraint inside the footprint optimization

Use the existing five outer quadrature rings and 48 bearings in the equal-area chart. For ring radius R and distinct off-vent positive position i at distance d, normalize the weights `d²/(d² + R²)` to sum to one. A nearby exposure has little influence on the distant bearing even if very thick. The thickness likelihood still uses the entire register, including intervals, ceilings, minima and partial sections. A blank sector supplies no observations.

Let m be the weighted mean of the stations' unit vectors, C its squared length and V = 1 − C + (2π/48)²/12 the angular spread with a bin resolution term. Let M be the corresponding vector of the fitted ring, weighted by thickness. D = ‖M − m‖² measures disagreement in direction and concentration. Add the following loss averaged over rings.

```text
diversity = 1 − sum of squared normalized location weights
loss = 0.5 × alignment × diversity × (C/V) × D × [1 − V/max(V,D)]²
```

Within the observed spread this costs zero. A single position or exactly isotropic set of bearings also gives zero. The loss is invariant to a common thickness multiplier on a ring. A second optimization runs only for positive loss. The solver can trade orientation against width, so evaluate both. See [ring moments and derivatives](../../src/empirical_isopach/models/ring_support.py) and [footprint fit](../../src/empirical_isopach/models/footprints.py).

**One-flank surveys.** Measured thickness that increases systematically across a narrow transect can indicate that the crest lies elsewhere. At each ring regress log thickness and signed transverse direction separately on an intercept and log distance, using the same radial weights. Average repeated log measurements at a position. Exclude limits, ranges and exposed subtotals from these regressions. For residual correlation ρ use `alignment = (1 − ρ²)^(max(0, n_eff − 3)/2)`, with Kish effective sample size for the measured positions. Use one for an unidentified contrast. This residual variance ratio is a heuristic for relative support. Sampling effort and wind remain confounded, especially with few measurements.

## Glacier Peak B

| Full-section diagnostic | Current SPS | Ring support |
|---|---:|---:|
| 1 cm tip bearing clockwise from north | 84.75° | 108.75° |
| 1 cm reach / transverse span in km | 952 / 431 | 505 / 248 |
| 1 cm tip without four BE82 sections | 110.25° | 113.25° |
| Bulk volume in km³ | 36.51 | 11.84 |
| Bulk volume without BE82 in km³ | 15.77 | 12.10 |
| Median crest miss at 18 occurrence positions | 36.6° | 12.7° |
| Matched spatial error, 23 sections | 0.906 | 0.818 |
| Matched distal error, 7 sections | 0.823 | 0.799 |

The revised crest points east-southeast. Absolute width decreases, but width divided by reach increases from 0.45 to 0.49. The 1 cm line still falls short of Lost Trail Pass. Wildcat Lake's 0.2 cm ceiling is exceeded in both fits (1.39 and 1.51 cm). Matched spatial error improves on 12 measurements (1.136 to 0.932) and worsens on nine ceilings (0.597 to 0.674). Both fits lose the block with the seven nearest sections. Dropping all 21 ambiguous records leaves nine sections and a 102° tip at 4.06 km³ for the candidate. The volume is conditional on distal attribution.

For the directional check use [Kuehn et al. (2009)](https://doi.org/10.1016/j.yqres.2008.11.003), [supplementary Table S1](https://static.cambridge.org/content/id/urn%3Acambridge.org%3Aid%3Aarticle%3AS0033589400005779/resource/name/S0033589400005779sup001.pdf), with the [station decisions](../../data/audits/glacier-peak-b/stations.csv). Take numbered occurrences with coordinates and explicit B in the bed column, excluding alternatives and question marks. Collapse 84 and 85 at their shared position. Compare each bearing with the thickest point at that radius on a half-degree grid. These stations were outside the fit. Occurrence can be off-axis, so angular miss is a diagnostic of location agreement only.

## Transfer and counterexamples

Across 109 registers, fit each training split independently. Use [four spatial blocks and the distal quarter](../../src/empirical_isopach/joint_sps/surveys.py) plus the nearest quarter of distinct radii. Count a range or bound as satisfied inside its allowed set. Average absolute natural-log distance over paired sections. Folds use 193 × 240 grids and complete maps use 289 × 480. The designs overlap.

| Omitted positions | Matched sections | Current SPS | Ring support |
|---|---:|---:|---:|
| Spatial block | 9,623 | 0.64471 | 0.64680 |
| Farthest quarter | 2,381 | 1.02387 | 1.02514 |
| Nearest quarter | 2,437 | 0.51908 | 0.51928 |

The first trial matched the angular moments directly and lost three spatial folds. Accounting for spread reduced that loss to one. Adding the transverse regression reduced the paired spatial error increase from 0.00334 to 0.00209. All catalogue comparisons are development results. The current fit returns 423 of 436 spatial folds, the candidate 422. Akutan Nateekin block 4 loses a supported terminal band on three grids, excluding nine more sections. Mocho Enco spatial loss rises by 0.191. Reclús R1 moves 12° with error down 0.011 and volume down from 17.41 to 9.81 km³. Check that change against external evidence before adoption.

Across all full fits, 65 volumes are unchanged to numerical precision. All 1,048 candidate levels (666 displayed) form single vent-enclosing loops. The 1% and 2% sharp-turn counts match the baseline. At 5%, Hudson H1's rounded 4 cm upwind tip moves from 89.7° to 92.2°, adding one flag. At 577 × 960 it remains 92.3° and Glacier Peak B's 1 cm tip shifts less than half a degree. The main unresolved questions are plume width, one-flank surveys and the dependence on ambiguous observations.

Synthetic controls used 5 sites at 0.8–6 km and 18 at 40–400 km with log scatter 0.25. The profile in cm was `200 (1 + r/10)^−1.6 exp[−9r (1 − cos θ)/(15 + r)]`, θ measured from the true direction. On 96 new rotations and noise draws per design, mean crest errors at 200 km were 11.96° → 4.27° with near sampling offset by 45°, 11.24° → 4.41° with a turning axis, 1.40° → 1.40° with balanced sampling and 15.44° → 15.64° with distant sampling offset by 45°. The last case motivated the transverse regression after the first 24 draws. Fresh simulations test these designs only.

## Reproduce a paired fit

```python
from empirical_isopach.core.catalog import data_directory, datasets
from empirical_isopach.core.phases import read_phases
from empirical_isopach.joint_sps.templates import survey_template

for record in datasets():
    table = read_phases(data_directory() / record["phases_file"])
    for enabled in (False, True):
        sections, mesh, raw = survey_template(table, ring_support=enabled)
        print(record["slug"], enabled, raw.segmented().volume() if raw else None)
```
