# How far should a contour reach into a large empty sector?

**Keep [Angular Reach + transport trend](angular-reach.md) as primary and smooth narrow as second choice.** The experimental `angular-reach+gap-thinning` removes the Mount Spurr edge expansion. It also underpredicts some withheld beds. Use it to examine sensitivity to interpreting a wide survey gap as faster upwind thinning.

## Why the edge grows

[Mount Spurr](../../eruptions/spurr-1992/README.md) has 61 partial sections covering different parts of three 1992 falls. Its largest empty arc runs clockwise from 114.19° to 349.26°. Angular Reach stretches distances before fitting. That also changes the fitted field. A local expansion near an edge can outweigh the distance penalty there, even when the transport trend is already switched off. The northern observations constrain part of the June lobe. There is no measurement of western absence.

| Spurr 1 cm contour | Wrapped without warp | Published | Trial |
|---|---:|---:|---:|
| Due west, km | 30.42 | 21.76 | 13.59 |
| At 339°, km | 39.85 | 47.41 | 38.18 |
| Furthest west projection, km | 31.60 | 28.72 | 19.46 |
| Area, km² | 2,540 | 2,235 | 1,578 |

These are interpolated equal-area radii and projections. Direct trial crossings give 13.59 and 38.16 km on the two rays. The longest trial ray still reaches 38.63 km at 343.5° inside the gap. The direct median integral drops from 0.736 to 0.709 km³, including 0.179 to 0.157 km³ in the gap. The site-bracket exponential estimate falls from 0.711 to 0.696 km³ while both unstable power and Weibull extrapolations rise from 8.72 to 10.29 km³. These laws reflect extrapolation choices. The trial supplies no joint volume interval.

## An upper bound after fitting

The [predictor](../../src/empirical_isopach/models/wrapped_angular/gap_thinning.py) uses only training locations to select the arc. Count distinct nonzero directions in the unstretched equal-area plane. Return the original predictor for fewer than four bearings or no empty arc wider than 180°. Even a single intervening spoke splits an arc. Let S be cubic smoothstep clamped to [0, 1]. Strength increases as S((width − 180°)/30°). The thresholds are development assumptions. Islands, access and preservation can also create wide gaps.

Fit the primary predictor and an unwarped wrapped control to the same rows. Call their latent log-cm medians m and b. For angular distance d from the gap centre, half-width h and distance r in km to the nearer of vent or antipodal rim, compute

```text
v = r² / (r² + 3²)
A = cos²(π/2 × min(d/h, 1)) × S(r/3)
p = 2 log(1 + v A)
w = strength × [1 − v S((d − h) / min(30°, 180° − h))]
τ = 0.1 (1 + A)
Δ = −w τ logaddexp(0, (m − b + p)/τ)
```

The corrected median m + Δ never exceeds m. For gaps ≥210° the weight is one throughout the arc **including both endpoints**, so m + Δ ≤ b − p there. At distances large compared with the core, p approaches log 4 on the central ray. This changes the level of the curve without enforcing a monotone radial derivative. The bound against b is partial for 180–210° gaps. Beyond an edge the transition can lower values on surveyed rays. At the poles the directional effect vanishes but the smooth minimum can still lower the peak.

Translate each mixture component by Δ with weights unchanged. For new beds add Δ² to the component variance as an experimental allowance for ambiguity about wind. Preserve reported error once. The bound concerns the latent median. Adding scatter cannot repair a biased regional map.

## Matched development comparison

Use the [40 input editions at 42f30287](https://github.com/siyulai21/tephra-fallout-isopachs/tree/42f30287900160f2908fc568a4242899de69cae5) and [337 paired splits](../../comparisons/gap-thinning.csv). Rebuild gaps in each training set, including all buffers. The 118 active splits (3,002 withheld rows) use fresh fits of both predictors. The other 219 return the identical primary fit and reuse verified signed scores. Average eligible folds within eruption, then eruptions within design. Arrows run from published to trial. Lower log loss is better. Coverage uses measured beds only.

| Holdout | Measured loss | Minimum loss | Upper loss | Interval loss | 95% coverage |
|---|---:|---:|---:|---:|---:|
| Geographic | 1.3188 → 1.3365 | 1.520 → 1.567 | 0.798 → 0.790 | 2.821 → 2.841 | 92.85 → 92.47% |
| Quadrant | 1.89652 → 1.89657 | 1.361 → 1.401 | 0.605 → 0.605 | 3.073 → 3.077 | 88.65 → 88.63% |
| Distal | 1.5534 → 1.5553 | 1.864 → 1.865 | 0.616 → 0.616 | 2.569 → 2.579 | 88.44 → 88.63% |

In 37 splits the holdout itself opens a gap wider than 180°. Among these geographic folds measured loss rises from 1.697 to 1.798. Hunga has the largest survey-level geographic and quadrant regressions. Across active splits, misses among measured beds ≥1 cm rise from 92 to 102 of 960 geographic tests and 178 to 189 of 595 quadrant tests. Distal misses stay at 10 of 125. Spurr's minimum-event score worsens on all eight splits. There are no measured totals there.

A distance-only alternative allowed local growth over the primary. A gentler bound still increased geographic and distal loss. Removing the extra scatter raises trial geographic loss to 1.345. A wider transition cost a 1 cm site at Fuji. Narrowing it and fading directional contrast in the 3 km core followed visual development checks. These surveys cannot supply independent validation.

## Geological decision

Inspect [the same frames and loops](../ADDING_METHOD.md) on each paired grid. Eleven full fits change and 29 stay identical, including the radially truncated Tajogaite survey. Across 235 display levels, 41 intervening doubling levels down to 1 cm and 120 thin levels (0.1, 0.25 and 0.5 cm), all 398 loops resolve. The eight ≥210° gaps have 1,653 of 19,987 in-gap bearing–level comparisons extending past the unwarped control before correction and zero after, including 327 to zero of 1,404 at Spurr. These are dependent grid comparisons. Small residual overshoots remain at St Helens and Bunmei in the partial transition.

All 4,905 input rows retain their 1 cm classifications. The St. Helens distal lobe survives. At Spurr four qualifying minima remain outside 1 cm. One June minimum of 8 cm drops from a 4.93 to 3.85 cm prediction. Across display levels six more measurements and three more minima fall outside their qualifying contours. Two additional measurements miss thin lines. These counts can repeat sites across levels.

With 500 samples per loop and 2% perimeter chords the totals stay at 29 inward bends ≥20°, four ≥45° and 16 outward ≥90°. Shifting the sample origin by half a step or using 1,000 or 2,000 samples raises the first count to 30 in both fits. No new detached loops appear. The 5% check adds a broad southwest indentation at Vesuvius 1631 on the 4 cm line, 13 km from the nearest site. Direct crossings on 480 bearings confirm 23.2° there (19.2° at 2%). The 32 cm Spurr loop is smooth on the refined check. Treat the reduced westward extent as a sensitivity result. Independent evidence of search coverage or wind would help distinguish missing downwind beds from an upwind gap.

## Reproduce

From this revision with the input editions above, write to fresh destinations. The benchmark command refits even the identical splits. Repeat the review command with each registry slug. For the extra contours use `review.support` with the same fields and levels extended below the display floor.

```sh
tephra-isopachs benchmark --model angular-reach+transport-trend --model angular-reach+gap-thinning \
  --reference eruptions --output results/gap-thinning.csv
tephra-isopachs review spurr-1992 --model angular-reach+gap-thinning --numerics accelerated \
  --reference eruptions --output results/gap-review
```
