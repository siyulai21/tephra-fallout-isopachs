# Directional support at different distances in single-field SPS

**Primary section fit.** Steer an outer ring only when its initial axis still leans toward nearby stations after the more distant observations turn away. Repeat this check within every training split. A gap in sampling supplies no invented observation.

[Joint SPS](joint-sps.md#unassigned-shape) uses the same single field for its soft volume range and for the starting geometry of an independently supported unassigned field. Named components keep their individual evidence. The segmented continuation and support screen are unchanged. See the [combined publication check](#combined-publication-check) for the current comparison.

## Earlier single-field experiment

The development checks below compare 109 registers at `f950df7` with the previous method and the first draft (`3305e4a`) replayed on those inputs. Ten registers subsequently changed. The earlier Glacier Peak B numbers document the original test.

## Why a crest can miss the deposit

Four thick sections 4–23 km east of the Glacier Peak vent shifted the 1 cm tip from 110.25° to 84.75°. The original distance and thickness weighted bearing still points at 114°. The initial footprint permits a crest within a broad cone around that bearing and uses observations at any range to determine angular gaps. A skewed ellipse can fit distant thicknesses on its flank. Six starting conditions converged on the same solution. The raw crest near 81° leaves the subsequent steering fit too little room to recover.

## A soft constraint inside the footprint optimization

Use the existing five outer quadrature rings and 48 bearings in the equal-area chart. For ring radius R and distinct off-vent positive position i at distance d, normalize the weights `d²/(d² + R²)` to sum to one. A nearby exposure has little influence on the distant bearing even if very thick. The thickness likelihood still uses the entire register, including intervals, ceilings, minima and partial sections. A blank sector supplies no observations.

For each ring let **m** be the weighted mean of the stations’ unit vectors and **p** the analogous mean with complementary weights `R²/(d² + R²)`, normalized separately. Let **M₀** be the initial mean of the 48 unit rays weighted by predicted thickness, before adding the directional loss. Define `C = ‖m‖²` and `V = 1 − C + (2π/48)²/12`. V measures angular spread with a term for bin resolution.

1. Compare the signs of `cross(m, p)` and `cross(m, M₀)` in two dimensions. They must agree and the turn must be resolved. This screens out a crest that already turned past the distant survey.
2. Require `sin²(angle(m, M₀)) > V`. A broad plume can have a short moment vector. Using its bearing keeps a large angular error visible while allowing a centered plume to be wider than the sampling corridor. A vanished moment supplies no direction.
3. With the initial fit fixed, repeat both checks after dropping each distinct occupied position in turn. Recompute both survey vectors and the spread for every deletion. Stability is the fraction that still pass, set to zero if the original check fails. This measures sensitivity of the survey geometry. The prediction tests below refit from scratch.
4. Freeze this weight for the second optimization. Let M be the current fitted moment and `D = ‖M − m‖²`. Average the following soft penalty over the five outer rings.

```text
diversity = 1 − sum of squared normalized far weights
loss = 0.5 × stability × alignment × diversity × (C/V) × D × [1 − V/max(V,D)]²
```

Within the observed spread this costs zero. A single position or exactly isotropic set of bearings also gives zero. The loss is invariant to a common thickness multiplier on a ring. A second optimization runs only for positive loss. The solver can trade orientation against width, so evaluate both. See [ring moments and derivatives](../../src/empirical_isopach/models/ring_support.py) and [footprint fit](../../src/empirical_isopach/models/footprints.py).

**One-flank surveys.** Measured thickness that increases systematically across a narrow transect can indicate that the crest lies elsewhere. At each ring regress log thickness and signed transverse direction separately on an intercept and log distance, using the same radial weights. Average repeated log measurements at a position. Exclude limits, ranges and exposed subtotals from these regressions. For residual correlation ρ use `alignment = (1 − ρ²)^(max(0, n_eff − 3)/2)`, with Kish effective sample size for the measured positions. With fewer than two distinct measured positions, alignment is zero. With a pair but insufficient rank, variation or effective sample size for the regression, keep unit alignment. This residual variance ratio is a heuristic for relative support. Sampling effort and wind remain confounded, especially with few measurements.

## Glacier Peak B

| Full-section diagnostic | Previous SPS | Ring support |
|---|---:|---:|
| 1 cm tip bearing clockwise from north | 84.75° | 108.75° |
| 1 cm reach / transverse span in km | 952 / 431 | 505 / 248 |
| 1 cm tip without four BE82 sections | 110.25° | 110.25° |
| Bulk volume in km³ | 36.51 | 11.84 |
| Bulk volume without BE82 in km³ | 15.77 | 15.77 |
| Median crest miss at 18 occurrence positions | 36.6° | 12.7° |
| Matched spatial error, 23 sections | 0.906 | 0.818 |
| Matched distal error, 7 sections | 0.823 | 0.799 |

The revised crest points east-southeast. Absolute width decreases, but width divided by reach increases from 0.45 to 0.49. The 1 cm line still falls short of Lost Trail Pass. Wildcat Lake's 0.2 cm ceiling is exceeded in both fits (1.39 and 1.51 cm). Matched spatial error improves on 12 measurements (1.136 to 0.932) and worsens on nine ceilings (0.597 to 0.674). Both fits lose the block with the seven nearest sections. Dropping all 21 ambiguous records leaves nine sections and a 102° tip at 4.06 km³ for the candidate. The volume is conditional on distal attribution.

For the directional check use [Kuehn et al. (2009)](https://doi.org/10.1016/j.yqres.2008.11.003), [supplementary Table S1](https://static.cambridge.org/content/id/urn%3Acambridge.org%3Aid%3Aarticle%3AS0033589400005779/resource/name/S0033589400005779sup001.pdf), with the [station decisions](../../data/audits/glacier-peak-b/stations.csv). Take numbered occurrences with coordinates and explicit B in the bed column, excluding alternatives and question marks. Collapse 84 and 85 at their shared position. Compare each bearing with the thickest point at that radius on a half-degree grid. These stations were outside the fit. Occurrence can be off-axis, so angular miss is a diagnostic of location agreement only.

## Transfer and counterexamples

Across 109 registers, fit each training split independently. Use [four spatial blocks and the distal quarter](../../src/empirical_isopach/joint_sps/surveys.py) plus the nearest quarter of distinct radii. Count a range or bound as satisfied inside its allowed set. Average absolute natural-log distance over paired sections. Folds use 193 × 240 grids and complete maps use 289 × 480. The designs overlap.

| Omitted positions | Sections available to all three | Previous SPS | First draft | Revised |
|---|---:|---:|---:|---:|
| Spatial block | 9,804 | 0.639637 | 0.642766 | 0.639845 |
| Farthest quarter | 2,428 | 1.015652 | 1.016886 | 1.015677 |
| Nearest quarter | 2,477 | 0.529066 | 0.529274 | 0.529134 |

The revision restores Akutan Nateekin block 4. Across all 9,813 sections available to both current and revised fits (423 of 436 blocks), error changes from 0.640375 to 0.640582. An eruption bootstrap with 5,000 resamples, seed 534, gives a descriptive 95% interval of −0.00059 to +0.00101 for the difference. Weighting eruptions equally gives a change of −0.00061. Excluding Glacier Peak B and Reclús R1, section-weighted spatial error rises from 0.63981 to 0.64027. These are development comparisons. The same cases informed the revision.

- Reclús R1’s 1 cm tip turns from 114.75° to 126.75° and its reach falls from 881 to 606 km. Matched spatial error falls from 0.622 to 0.611, while near-quarter error rises from 0.918 to 0.949. The volume changes from 17.41 to 9.81 km³. A more southerly bearing alone does not establish the true axis or volume.
- Mocho Enco’s spatial penalty falls from 0.191 to zero. Millennium’s falls from 0.069 to 0.00017. The largest remaining increases are Sakurajima Take (+0.059), Zavaritskii 1831 (+0.056) and Aguilera A1 (+0.036). A trial that removed all concentration information weakened both target turns. An earlier test based on unnormalized transverse displacement missed a synthetic proximal bias because the fitted plume was broad.
- All 1,050 revised single-field levels (668 displayed, plus distinct diagnostic levels down to 0.1 cm) form single vent-enclosing loops. Counts of inward bends and sharp tips at 1% and 2% of perimeter match the published model. Hudson H1 retains the draft’s extra outward turn above 90° on the 4 cm contour at 5%. It remains a rounded tip at 577 × 960. The two target bearings change by less than half a degree on that grid.
- At relative volume tolerance 10⁻⁸, 92 of 109 estimates stay fixed. The largest reductions outside the two motivating cases occur at Akutan 1600, Fuji Futatsuzuka and Kurile Lake KO. The loss can narrow a footprint once activated. The segmented volume response therefore deserves a separate check against evidence for width and reach.

Synthetic controls use 5 sites at 0.8–6 km and 18 at 40–400 km with log scatter 0.25. The profile in cm is `200 (1 + r/10)^−1.6 exp[−9r (1 − cos θ)/(15 + r)]`, θ measured from the true direction. Across 48 rotations and noise draws per design (seeds 120–167), mean crest errors at 200 km were 9.64° → 5.09° with near sampling offset by 45°, 9.12° → 4.99° with a turning axis, 1.48° → 1.48° with balanced sampling and 15.74° → 15.76° with distant sampling offset by 45°. A one-sided distant survey remains a counterexample.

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

## Combined publication check

For the previous publication and its registered data, see [904ca02](https://github.com/siyulai21/tephra-fallout-isopachs/tree/904ca028534668df7e81995d4ba4b5266c90adc4).

Rebuild all 109 single fields and 55 joint fits on that same input revision. For each training set, estimate the reference from the retained sections and recompute the unassigned shape weight. The table pools available predictions by count. Loss is absolute natural-log distance to the reported value or admissible interval, zero inside a bound. The splits informed development. These comparisons measure regressions on known cases and need a future independent test.

| Target | Holdout | Scored / eligible in both | Previous | Published |
|---|---|---:|---:|---:|
| Single field | Spatial blocks | 9,847 / 9,921 | 0.639124 | 0.639298 |
| Single field | Distal | 2,437 / 2,492 | 0.990213 | 0.990170 |
| Joint section | Spatial blocks | 6,498 / 6,965 | 0.628527 | 0.607549 |
| Joint section | Distal | 1,719 / 1,742 | 1.077246 | 1.083562 |
| Joint package | Spatial blocks | 5,627 / 6,833 | 0.787353 | 0.791118 |
| Joint package | Distal | 907 / 950 | 0.711759 | 0.715642 |

The largest improvement is in spatially withheld joint sections (3.3%). Distal section and both package errors rise by about 0.5–0.6%. The count available in each eruption, split, target and observation class stays the same. All 30 existing unassigned maps have positive sharing weight. Component membership and sparse-bed classifications stay unchanged.

At 1 cm, Glacier Peak B's farthest bearing moves from 84° to 107.25° clockwise from north and Reclús R1 from 114.75° to 126.75°. The unassigned tip at Mount St Helens extends from 412 to 433 km. The southern reach of the Millennium unassigned contour contracts from 340 to 292 km while its tip reaches 1,678 km. In the 177 displayed unassigned contours the sharp outward turns at 4 cm for Mount St Helens and 2 and 4 cm for Millennium follow narrow plumes. Retain those flags for inspection. All displayed single-field and individual component contours have one resolved loop each.

Seventeen single-field and 32 joint volumes change. Glacier Peak B shifts from 36.38 to 12.53 km³ and R1 from 17.41 to 9.81 km³. Changes can go either way in the joint fit. Hudson 1991 shifts from 10.43 to 5.56 km³, Novarupta from 48.56 to 31.78 km³ and Taupō 232 from 60.59 to 91.98 km³. Large changes show sensitivity to the extrapolated footprint. Holdout performance alone cannot establish volume accuracy or identify the source of unresolved ash.
