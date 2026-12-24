# When should a wide gap imply faster thinning?

The [experimental crosswind correction](crosswind.md) follows changing sampled directions and tests the thin shoulder at Mount St. Helens.

**Earlier edition and component of the [primary model](regional-flanks.md).** For an empty sector wider than a half-circle, `angular-reach+gap-thinning` bounds the regional median and uses disagreement between two fits to model uncertainty about an unobserved bed. The founder selected this [Angular Reach](angular-reach.md) variant for the [preceding catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6d05b152351c63cff0a05683373be0679166427b/eruptions/README.md) to limit unsupported widening into potential upwind sectors. The development tests improve prediction into withheld quadrants and reduce a western overextension at Mount Spurr. Geographic loss and missed minima increase. Use [smooth narrow](angular-reach.md#second-choice-smooth-narrow) as the second choice.

## Why an edge can grow

[Spurr](../../eruptions/spurr-1992/README.md) has 61 partial sections from three falls. Its widest empty arc runs clockwise from 114.19° to 349.26°. Angular Reach stretches distances **before** fitting, so changes to fitted parameters can more than offset the intended thinning near an edge. The transport trend is already off there. The northern observations support part of the June lobe. No station establishes absence to the west.

| Spurr 1 cm contour | Wrapped without warp | Transport trend | Gap thinning |
|---|---:|---:|---:|
| Due west, km | 30.42 | 21.76 | 18.93 |
| At 339°, km | 39.85 | 47.41 | 38.79 |
| Furthest west projection, km | 31.60 | 28.72 | 22.99 |
| Area, km² | 2,540 | 2,235 | 1,805 |

Direct crossings give 18.92 and 38.77 km on the two trial rays. The longest ray still reaches 38.88 km at 342° inside the gap. The median integral drops from 0.736 to 0.719 km³, including 0.179 to 0.167 km³ in the gap. The site-bracket exponential estimate falls from 0.711 to 0.699 km³ while both unstable power and Weibull extrapolations rise from 8.72 to 9.73 km³. The model supplies no joint volume interval.

## Two training fits and a one-sided bound

Use only the training rows. Count distinct nonzero bearings in the unstretched WGS84 equal-area plane. Return the transport-trend fit for fewer than four bearings or no empty arc wider than 180°. Even one intervening spoke splits an arc. Let S be cubic smoothstep clamped to [0, 1]. Strength increases as S((width − 180°)/30°). These are prior assumptions. Access and preservation can also create wide gaps.

Fit the transport-trend model and unwarped Wrapped control. Call their latent natural-log cm medians m and b. For angular distance d from the gap centre, half-width h and distance r in km to the nearer of vent or antipodal rim, the [implementation](../../src/empirical_isopach/models/wrapped_angular/gap_thinning.py) uses

```text
v = r² / (r² + 3²)
A = cos²(π/2 × min(d/h, 1)) × S(r/3)
p = log(1 + v A)
w = strength × [1 − v S((d − h) / min(30°, 180° − h))]
τ = 0.1 (1 + A)
Δ = −w τ logaddexp(0, (m − b + p)/τ)
```

The latent median m + Δ never exceeds m. For gaps ≥210° the weight is one throughout the arc **including both endpoints**, so m + Δ ≤ b − p there. The central pressure approaches log 2 at regional distances. This constrains thickness without imposing a monotone radial derivative. The bound against b is partial between 180° and 210°. The transition can lower values on surveyed rays. Directional dependence vanishes at the poles but the smooth minimum can still lower the vent peak.

Translate every component by Δ with weights unchanged. For new beds add w²[(m − b)² + p²] to the variance. This treats model disagreement and directional pressure as independent log-scale risks. When m is already small, Δ can be negligible despite considerable uncertainty about the wind. Retain reported error once. Wider predictive intervals cannot repair a biased regional median.

## Prediction and geological review

Use [40 editions at 42f30287](https://github.com/siyulai21/tephra-fallout-isopachs/tree/42f30287900160f2908fc568a4242899de69cae5) and the 337 signed partitions, including buffers. Rebuild gaps per split. The 118 active splits use fresh paired fits (3,002 withheld rows). The other 219 return the identical transport-trend predictor and reuse verified scores. Average eligible folds within eruption, then average eruptions within design. Arrows run from transport trend to gap thinning. Lower log loss is better. Coverage uses measurements only.

| Holdout | Measured loss | Minimum loss | Upper loss | Interval loss | 95% coverage |
|---|---:|---:|---:|---:|---:|
| Geographic | 1.3188 → 1.3269 | 1.520 → 1.553 | 0.798 → 0.796 | 2.821 → 2.832 | 92.85 → 92.68% |
| Quadrant | 1.8965 → 1.8803 | 1.361 → 1.369 | 0.605 → 0.605 | 3.073 → 3.071 | 88.65 → 89.35% |
| Distal | 1.5534 → 1.5536 | 1.864 → 1.865 | 0.616 → 0.616 | 2.569 → 2.575 | 88.44 → 88.63% |

Measured quadrant loss improves by 0.011–0.021 when dropping any single eruption. Geographic loss rises by 0.006–0.009 in the same test. On active splits the 95% quadrant width rises from 6.75 to 7.03 log units. Among measured beds ≥1 cm, misses rise from 92 to 97 of 960 geographic tests and 178 to 183 of 595 quadrant tests. Distal misses stay at 10 of 125. All eight Spurr minimum-event scores worsen. Spurr has no measured totals.

In 37 splits the holdout itself opens a gap wider than 180°. Among those quadrant folds measured loss rises from 2.257 to 2.275. When the full survey also has a wide gap it falls from 2.026 to 1.961 on active quadrant folds. This distinction is retrospective. Never feed the full survey into a split. The first trial doubled p and used Δ² as extra variance. Geographic loss rose to 1.337 and a new broad indentation appeared at Vesuvius 1631. The revision followed those results. Both tests are development evidence.

Inspect [matched frames and closed curves](../ADDING_METHOD.md) at full, intermediate, proximal and thin-bed scales. Eleven full fits change and 29 stay identical, including the radially truncated Tajogaite survey. Across 235 display levels, 41 intervening doubling levels down to 1 cm and 120 thin levels (0.1, 0.25 and 0.5 cm), all 398 loops resolve. In eight ≥210° gaps, extensions past the unwarped control fall from 1,653 of 19,987 in-gap bearing and level pairs to zero, including 327 to zero of 1,404 at Spurr. Counts are dependent grid samples. Partial activation leaves small residuals at St. Helens and Bunmei.

All 4,905 input rows retain their 1 cm classifications. The St. Helens distal lobe survives. At Spurr four qualifying minima remain outside 1 cm. One June minimum of 8 cm drops from a prediction of 4.93 to 3.85 cm. Across display levels six more measurements and three more minima fall outside qualifying contours. Two additional measurements miss thin lines. Counts can repeat sites across levels.

With 500 samples per loop and 2% chords the totals stay at 29 inward bends ≥20°, four ≥45° and 16 outward ≥90°. Shifting the sample origin by half a step or using 1,000 or 2,000 samples raises the first count to 30 in both fits. Counts match per loop at 1%, 2% and 5%. No new detached loops appear. Independent search or wind evidence would help distinguish missing downwind beds from an upwind gap.

## Publication comparison

The published comparison uses the [preceding catalogue at a71ab54b](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a71ab54b599844c1388d1bc14d871aee49bb6807/eruptions), including the revised Novarupta inputs. Refit each of the 118 activated splits on its own training partition. Where the rule returns the transport-trend predictor, carry forward the verified field or held-out score. The fit receipt records which values were carried forward and the old packet digest. The fold tables mark activation separately from that of the full survey.

The rule activates in 11 of 40 full fits. The other 29 median grids, view frames and direct volumes are identical to the preceding edition. The published split scores reproduce the mean measured losses above to four decimal places. The contour review used common frames at all three scales. Across the published levels and the three diagnostic thin levels, both editions have 27 inward bends of at least 20°, including four of at least 45°, and 16 outward bends of at least 90° at the 2% chord scale.

At [Vesuvius 1631](../../eruptions/vesuvius-1631/README.md), the 4 cm contour reaches 36.3 km due south after thinning, down from 39.9 km. To the east its reach stays at 50.5 km. The survey gap still contains 47.8% of the integrated median volume and the southern flank remains provisional. At [Reventador](../../eruptions/reventador-2002/README.md) the 2 cm contour loses its last enclosed field site and drops off the plate. The 0.5 cm diagnostic line misses two more measured beds. Inspect these limitations alongside the [case-by-case volumes and scores](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6d05b152351c63cff0a05683373be0679166427b/comparisons/principal-volumes.csv).

## Reproduce

Write to fresh destinations. The benchmark command refits even the identical splits. For the historical review run the commands at the preceding catalogue revision. It compares the earlier trend with the signed gap-thinning publication. Repeat the review with each registry slug. For the intervening levels call `review.support` on the same fields with the doubling sequence extended to 1 cm.

```sh
tephra-isopachs benchmark --model angular-reach+transport-trend --model angular-reach+gap-thinning \
  --reference eruptions --output results/gap-thinning.csv
tephra-isopachs review spurr-1992 --model angular-reach+transport-trend --numerics accelerated \
  --reference eruptions --output results/gap-review
```
