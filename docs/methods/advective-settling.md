# Joint advective settling

**Use for experiments only.** The [settling model](../../src/empirical_isopach/models/settling.py) can turn with distance, recover inner contours and resolve a distal high. It can also put a wide skirt on the wrong flank. Retain [Angular Reach + transport trend](angular-reach.md) for publication and smooth narrow as second choice. Both geological review and held-out prediction must support a change.

## What changes physically

Sum local thicknesses before applying one observation likelihood. The contributions represent effective transport regimes. The observations do not identify phases, wind histories, independent layers or column heights. Different regimes can dominate at different ranges even when each has a fixed mean wind.

Use the [first-passage coordinates and Earth taper](../../src/empirical_isopach/models/README.md#first-passage-to-the-ground), with $x$ the tapered displacement, $r$ the untapered radius, $R=\sqrt{h^2+r^2}$ and $k=\sqrt{|b|^2+s^2}$. A freely transported contribution in cm is

$$
T(x)=\frac{A h(1+kR)}{2\pi\,10^{-5}R^3}\exp(hs-kR+b^Tx).
$$

Here $A$ is the volume in km³ on the untapered plane. Keep one such population so a genuine downwind maximum remains possible. Add two **vent-fed** populations with independent winds. Replace $hs$ by $hk$ and average the drift factor over wind rotations $Q_\phi$ with von Mises concentration $\kappa=12$ and mean angle zero. For $y=xr/(R+h)$ the average is

$$
E_\phi[\exp(y^T Q_\phi b)]
=\frac{I_0(\sqrt{(\kappa+y^Tb)^2+(y_1 b_2-y_2 b_1)^2})}{I_0(\kappa)} .
$$

The wind acts over at most $r^2/(R+h)=R-h$. Hence each vent-fed contribution peaks at the vent, since its exponential factor is at most one and $(1+kR)/R^3$ decreases. This is an empirical near-source modification. For these terms $A$ is a calm reference volume at rate $k$. Integrate the fitted total over Earth to estimate volume. Adding the amplitudes would give the wrong answer.

Add a fourth, freely transported population only with [repeated narrow crosswind contrasts](angular-reach.md#where-narrow-transport-changes-angular-reach) in the training observations. Rotate $x$ counterclockwise by $\gamma(r-300)/(r+300)$ radians with $r$ in km. This turns the plume bearing clockwise for positive angles, preserves the integral on each annulus and leaves other components free to refit. The 300 km pivot and concentration are development choices. A gap, a coastline or one isolated high cannot activate this term. Activation changes the height prior spacing too.

## Fitting and uncertainty

- Fit log cm with the [single wind bed likelihood](../../src/empirical_isopach/models/README.md#frozen-comparison-for-directive-268). Use minima at their reported values, upper limits and intervals as events, and known log variance once. Score held-out minima as exceedance events.
- For $n$ populations use prior heights $H_i$ geometrically spaced from 4 to 60 km. Gaussian penalty centres for $(\log A,\log h,\log s,b_E,b_N)$ are $(0,\log H_i,\log(0.5/H_i),0,0)$ with widths $(5,1.3,1.7,0.3,0.3)$. The optional turning wind has width 1 on each wind coordinate and $\gamma$ has width $\pi/6$ about zero. Centre log scatter on $\log(0.8)$ with width 0.7.
- Also penalize log amplitudes about their mean with width 1.2, heights about zero with scale 100 km and log calm central thickness $\log[A(1+kh)/(2\pi\,10^{-5}h^2)]$ about $\log(60)$ with width 2.3. These assumptions constrain extrapolation without inserting zero-thickness records.
- Use the best converged penalized likelihood from three L-BFGS-B starts. Initial heights span 1–12, 6–60 and 20–200 km. See [initialization and scaling](../../src/empirical_isopach/models/settling.py) for training-only wind starts. Flag any failed start or active bound and retain its fold. The local Gauss–Newton covariance conditions on scatter, mode and support selection. It misses uncertainty between solutions and can understate extrapolation risk.

## Development comparison

Use the 38 inputs, historical wrapped levels and verified splits at [7f7ed8d1](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7f7ed8d1271495856f12df64a043fd0f7432faaf). The control is the regularized single wind at that revision, also available as `settling.fit_single`. We explored alternatives on complete surveys before freezing this candidate for scoring. Two free winds still displaced inner levels. Two vent-fed components alone missed distal highs. Tests of an angular gap deformation on a related variant increased estimated volumes. These are familiar cases, with no independent validation.

Run in fresh destinations at each revision. The review defaults to the published product. Use `--baseline wrapped-angular-covariance` for the archived comparison and `review.support` on the fixed levels visible across the wrapped receipt's three views for matched counts.

```sh
tephra-isopachs benchmark --model advective-settling --reference eruptions --output settling.csv
tephra-isopachs review mount-st-helens-1980 --model advective-settling --reference eruptions --output paired
```

Both versions passed numerical checks on all 38 complete fits and 320 folds, with 10,461 withheld predictions each across overlapping designs. The fourth population activated at Calbuco and Mount St. Helens, and on 14 training complements. Average within folds, then within eruptions, then equally across eligible eruptions. Lower negative log predictive density is better.

| Measured holdout | Single wind | Joint | Improved eruptions | Coverage at 50%, single → joint | Coverage at 95%, single → joint |
|---|---:|---:|---:|---:|---:|
| Geographic | 1.971 | 1.698 | 28/38 | 36.2 → 40.0% | 80.2 → 84.6% |
| Quadrant | 2.277 | 2.192 | 19/37 | 31.0 → 33.2% | 75.7 → 81.6% |
| Outer quarter | 2.425 | 2.028 | 26/38 | 29.9 → 35.6% | 77.5 → 79.8% |

Minimum and interval losses improve on all three designs. Upper-limit loss rises from 0.835 to 0.847 geographically and 0.338 to 0.628 distally, falling from 0.731 to 0.519 by quadrant. Laacher See loses 0.894 geographically and 2.744 distally. Mazama loses 2.343 by quadrant. Coverage still falls well short of nominal.

### Thin flanks and withheld sites

The following controls were selected from observations before fitting. Compute distance on the log scale from each fitted median to the reported value or admissible interval, then average over rows within each case. Thin and thick controls both improve in each case. Thin-side means across cases fall from 2.394 to 0.438 and thick-side means from 2.662 to 1.298. Blank directions supply no wind observation.

| Survey | Thin row IDs | Thick comparisons | Thin error, single → joint | Example in cm, observation → single → joint |
|---|---|---|---:|---|
| Aira–Ōsumi | 26, 45–47 | 17–18 | 2.03 → 0.68 | 26 · 2 → 35.02 → 6.79 |
| Changbaishan B-Tm | 70–71 | 104–105 | 0.67 → 0.00 | 71 · ≤0.64 → 2.46 → 0.30 |
| Ilopango TBJ | 70, 72 | 29, 132 | 2.62 → 0.54 | 72 · 0.35 → 6.21 → 1.02 |
| Laacher See | 4, 104 | 62, 109 | 4.19 → 0.79 | 4 · 0.2–0.3 → 29.66 → 0.49 |
| Mazama | 16, 302 | 206, 297–298 | 2.84 → 0.41 | 302 · 0.50 → 14.79 → 0.83 |
| Shikotsu 1 | 70, 120, 230 | 91–92, 189 | 2.01 → 0.21 | 70 · 15 → 112.52 → 13.74 |

A retrospective check uses [flank contrasts](../../src/empirical_isopach/models/review.py) to group the existing geographic predictions. Select measured locations with at most 10% of off-vent locations within ±45° and thickness at most half the median of ≥5 other measured locations outside that sector within a factor of 1.5 in radius. Average records at a location, then locations per eruption, then eruptions. For 52 locations in 13 eruptions, mean absolute log error falls from 2.112 to 1.395. Predictions above twice the reading rise from 36.5% to 47.4%. The subgroup depends on observed thickness. This is evidence of persistent overprediction on some thin flanks.

### Mount St. Helens 1980

Of 104 measured beds at ≥200 km, 30 reach 1 cm. The single wind covers two, three contributions cover ten, a fourth with zero turn covers 19 and the fitted turn covers 28. These complete-survey fits also cover 0, 9, 2 and 1 thinner beds respectively. With the turn, 9/13 reach 2 cm and 0/3 reach 4 cm in prediction. The model recovers the distal lobe but misses its crest. It predicts 2.17 cm at the 7 cm reading on row 105. The 1 cm southwest reach grows from 7.5 to 41.2 km. At 40 km due southwest, the second vent-fed term supplies 0.91 of 0.95 cm.

**The outer-quarter test fails here.** With 52 beds withheld, both versions miss all seven ≥1 cm. The median of the 52 predictions drops from 0.095 to 0.013 cm against 0.18 cm observed. Loss rises from 2.406 to 3.275 and 95% coverage falls from 80.8% to 67.3%. Geographic loss improves slightly from 1.982 to 1.959. The distal high needs observations to locate it.

### Geological judgment

Inspect [all three scales](../ADDING_METHOD.md#visual-and-geological-review-of-isopachs) alongside the published grids. Use 193 radii and 240 bearings, 720 at Calbuco, Fuji and St. Helens to match primary resolution. Refine both settling versions to 385 radii and twice the bearings. The joint review command uses the finer grid for narrow distal tips and reports the population count and turn in `support.json`. Counts below refer to 223 fixed levels. An unresolved level cannot count as enclosing the vent.

- Resolved levels rise from 184 to 221, and levels enclosing the vent from 161 to 221. Cordón Caulle 32 cm and Mazama 1,024 cm are absent. Detached highs without a qualifying reading fall from four to one, at Pirehueico 64 cm. Missed qualifying observations fall from 1,245 to 1,043 of 8,633 repeated row–level comparisons. Refined grids give 1,245 and 1,042.
- Among adjacent levels with both minor/major ratios below 0.9, 17/151 turn at least 10° across 15 eruptions, against 0/102 for single wind. Some turns are abrupt. The 4 to 8 cm Aso-4 rotation is 64°. Its 1 cm southern reach grows from 721 to 1,169 km. The Aira 4 cm western reach grows from 61 to 65 km despite the improved site fit. Shikotsu’s 8 cm northwest reach contracts from 137 to 48 km.
- At 2% of perimeter, ≥45° inward bends appear on five standard levels, previously zero. Inspect St. Helens 4, Campanian 16, Cordón Caulle 1 and Hunga 1 and 2 cm. Hunga's unsupported southern lobe extends 452 km at 1 cm. The combined [geological screen](contour-naturalness.md) issues no hold. Review of the 257 levels spanning the three fits and wrapped reference finds two more sharply indented levels and a detached Tambora 32 cm high without a qualifying reading. Separately, 43/114 thin levels at 0.1, 0.25 and 0.5 cm have sharp inward bends across 19 eruptions. These counts persist under refinement.
- Direct median Earth volumes range from 0.48 to 2.35 times the published maps. Refinement changes joint volumes by at most 0.52%. Small quadrature errors cannot resolve extrapolation uncertainty. St. Helens gives 1.10 km³ directly, 1.07 by segmented exponential, 1.06 by Weibull and 12.24 by power law with the [same rank selection](wrapped-volume.md). Hunga lacks a usable rank band. Treat these as sensitivity results only.

**Do the new lobes need the data?** A follow-up omission check at Sakurajima An-ei shows why a single count can mislead. The detached northeast 2 cm loop reaches 445 km on the fine grid. Row 71 is its only qualifying observation inside. Omitting 71 leaves a 444 km loop. Omitting 72, a 3 cm reading outside the loop, removes the lobe and reduces northeast reach to 39 km. All three refits including the control pass numerical checks. Treat the high as sensitive to one distant reading.

At Vesuvius 1631 the 4 cm eastern reach grows from 49 to 60 km and the southern reach falls from 27 to 22 km. Its western extension still needs evidence. Taupō’s 1 cm line projects 97 km north beyond the northern stations. Pollena develops a 207 km northeast reach at 2 cm. At Tajogaite the coast cuts the survey short and the joint model misses southern beds. YTT remains overly round. These failures preclude general adoption.

The next test should constrain the breadth and direction of vent-fed fallout using independent flank evidence. Preserve genuine secondary highs and test the effect of removing entire traverses before recommending the method.
