# What a smooth isopach can hide

**Historical comparison.** Reproduce the retired methods at the [pinned pre-cleanup revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f). See the [paired retirement review](model-retirement.md).

A smooth line can point the wrong way or put too much fallout beyond the survey. A detached lobe can have strong field support. Use the following checks alongside [bend counts and the three map views](../ADDING_METHOD.md#quantifying-contour-shape). Give the geological assessment and held-out prediction equal weight. The diagnostics locate features for inspection. None assigns a wind, clips a contour or changes a fit.

## When to withhold a recommendation

Use wrapped and original Angular Reach to **locate differences**. Both can be wrong. A bend, fork, abrupt turn, broad fan, displaced maximum or detached lobe calls for inspection. One measurement can support a high without establishing its shape. A blank sector gives no thickness. Check the observations, phases, topography and sampling opportunity.

The review command writes `geological_screen` for each field. **Withhold** the fit from recommendation pending review if any of these patterns appears at $t\ge1$ cm. The first two require closed outlines at **both** $t$ and $2t$. Examine thinner lines separately.

- **Repeated oscillations.** At each level a loop has at least three inward bends of ≥20° at both 1% and 2% of its perimeter, with at least 180° of total inward turning at 2%. Sum the magnitudes of the negative turns and divide by the chord step in samples to account for overlap. Also require two of the 2% runs to have arc midpoints at most 10% of the perimeter apart, the full span of the broadest two chords. Read `closest_inward_20_fraction` on each loop, including runs across the seam. Pairs meeting the curvature criteria without clustering appear in `review_lobes_cm` for inspection.
- **Extreme extension.** At each level more than half the area lies in sectors with no sites and the longest radius exceeds four times the farthest surveyed radius anywhere. Check where the longest ray lies. The two extremes need not occur on the same flank.
- **Reversed flanks.** Within one distance band $[r,1.5r]$, two 45° sectors with centres ≥90° apart each have at least two distinct locations. All readings at each of the thick locations establish ≥$2t$ yet their model medians are ≤$t/\sqrt{2}$. The thin locations establish ≤$t/2$ with medians ≥$t\sqrt{2}$. Use only the endpoint that proves the inequality. Repeats cannot add votes. Inspect the reported row IDs and check independence.

**Inspect** still requires all three views, numerical checks and prediction tests. Repeat concerning cases on a finer grid, shift the sector boundaries and check phase-matched field evidence and site omissions. Keep missing or unstable results provisional. Record evidence for retaining a genuine irregularity. Reject a fit with a confirmed physical contradiction, even with excellent held-out loss. Recurrence across independent deposits rules out a general recommendation until corrected and retested. A clean screen cannot override geological objections.

### Can these rules preserve real lobes?

We used the [analytical calibration fields](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/calibration_design.py) at 1, 2, 4, …, 64 cm. Single, forked, secondary and diffuse deposits × three orientations × seven survey designs give 84 dependent controls. A single ≥45° inward bend at 2% would flag 42/84, as would a recurring 5% hull deficit. Multiple loops alone would flag 21. The combined screen withheld **0/84** intact fields and **84/84** fields distorted by evaluating thickness at $r(1+0.25\cos(12\theta))$.

Rotating the field 180° against unchanged observations caught 53/84 reversals with point measurements alone. Allowing informative bounds raised detection to **70/84**. All 12 surveys missing the central sector and two count controls escaped. Decisions held on both 193 × 240 and 385 × 480 polar grids, using zero plus log-spaced radii from 0.01 km to the Earth chart rim. These development challenges include an exploratory refinement. Performance on new eruptions remains unknown. The width of a data gap cannot recover the missing wind evidence.

**Why require clustering?** Without the spacing test the screen also withheld 21 of 45 smooth sums of separated wind lobes. With it, none was withheld and all 84 imposed oscillations remained flagged. This refinement used the challenge itself. A gentler ripple can escape and close real lobes can trigger a hold. In particular, inspect borderline cases under resampling.

For this stress test use the calibration module’s inspected design with seeds 760211, 760213 and 760217. Sum $n=1,\ldots,5$ gamma pulses of shape 2, scale 36 km, angular concentration 6, 12 or 24 and a common turn of 8° alternating in sign from positive. Divide 36 km³ in proportion to $0.82^j$. For zero-based pulse $j$ offset the bearing by $360j/n$ degrees plus the corresponding entry of (0, 11, −9, 7, −3)°. Both grid resolutions gave the same decisions.

## How to read a comparison

Run both references in fresh directories. The [review command](../../src/empirical_isopach/models/README.md#run-a-comparison) also supports the unmodified Gaussian overlap model with `--model gaussian-overlap`.

```sh
for ref in wrapped-angular-covariance angular-reach
do
  tephra-isopachs review vesuvius-1631 --model advective-settling \
    --baseline "$ref" --reference eruptions --output "results/vesuvius-$ref"
done
```

Read `comparison.png` with `support.json`. Follow each line from the proximal view through the intermediate view into the full deposit. Use `contours` and then `thin_contours`. The [calculations](../../src/empirical_isopach/models/naturalness.py) use complete median outlines in physical equal-area kilometres, before cropping. Polygon areas approximate the traced footprint. Keep the continuous-field integrals for volumes.

1. **Separate empty directions from limited distance coverage.** In `footprint.sectors`, compare area and maximum radius in eight 45° sectors centred on N, NE, E and so on. Count distinct off-vent locations, including bounds. For each occupied sector compare the farthest location with the farthest reading that establishes at least this level. `empty_sector_fraction` is the fraction of total area in sectors with no site. `beyond_survey_fraction` counts the disjoint fraction beyond the farthest site in each occupied sector, using a 360-sided circular cut. These coarse sectors can mix near-vent sites with regional gaps. Inspect the actual rays, shorelines, land access and thin beds before inferring [upwind thinning](../ADDING_METHOD.md#when-does-a-gap-suggest-upwind).
2. **Detect a lobe shifting sides even at constant area.** In the candidate’s `vs_baseline`, compare the area ratio, signed area change per sector and `sector_redistribution`. For sector area shares $p_i,q_i$ the latter is $\tfrac12\sum_i |p_i-q_i|$. It ranges from zero for identical shares to one for disjoint sectors. Uniform dilation gives zero. A change entirely within one sector can escape it. Inspect the centroid in east and north km, too.
3. **Check fans, axes and spacing.** `minor_major_ratio` is the square root of the smaller divided by the larger eigenvalue of the filled footprint’s area covariance. Values near one indicate weak elongation and unreliable orientation. `axis_deg` is the major line clockwise from north modulo 180°, undefined for a circle. An axis cannot distinguish opposite directions. In `from_thinner.change`, read the axial turn, area ratio and centroid displacement in units of the thinner line’s equivalent radius $\sqrt{A/\pi}$. Compare the 10th, 50th and 90th percentiles of radial spacing in km. Follow each ray to the **first** exit from each level, so a second high cannot falsely widen the gap. Inspect crowded and widely separated flanks on the map.
4. **Trace broad indentations through neighbouring levels.** Fill holes in the vent component, take its convex hull and split the area missing from that hull by sector. Divide each piece by the whole hull area. For two adjacent levels, sum the smaller of their two fractions in each sector. `recurring_deficit_fraction` measures how much concavity recurs on the same flanks. Check `recurring_deficit_by_sector` for its location. Two different clefts in one sector can coincide by this measure. Compare it with signed bends at all three chord lengths.
5. **Separate highs from holes.** `detached` lists every high component excluding the vent, including a sole displaced maximum. `pockets` lists enclosed thin areas. Check each area and its row IDs. A high requires a measurement or lower endpoint at least as thick as the level. A low requires a measurement or upper endpoint strictly below it. A minimum cannot establish a low. A straddling interval proves neither. These rows lie inside the traced polygon. Check the interpolated values and refine near a boundary. A single qualifying row does not establish the shape.
6. **Keep failures visible.** A missing line, unresolved geometry or a field reaching the grid rim gives no footprint comparison. Inspect `grid_peak`, `candidate_checks_passed` and the included and missed beds. Spacing and recurring deficits require both vent components. Never bridge a missing level. A blank panel may also mean that the contour lies outside its frame.

## Findings across 38 eruptions

We examined both three-scale comparison atlases, including the [regional residual](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive), against wrapped and original Angular Reach. We added the original single-window overlap and the two preferred fits as controls. For a fixed denominator use the **223 eruption–level pairs displayed by wrapped**, across all views. A method cannot drop a difficult level by changing its display limits. The atlas and paired review can show additional levels. Check 114 thinner levels separately at 0.1, 0.25 and 0.5 cm. These are exploratory comparisons on familiar inputs. Closely spaced contours and shared parent fits are dependent.

Counts by eruption and model use two descriptive screens chosen after inspecting the maps. **Shift** counts resolved levels with redistribution ≥0.25 against **each** reference. The next column restricts that count to levels with no inward turn ≥45° anywhere at the 2% scale. **Recurrence** counts adjacent pairs with shared hull deficit ≥0.05 over eligible vent pairs. **Highs** counts detached components lacking a qualifying row over all detached components. The two references necessarily have zero shifts against themselves. The thresholds have no calibrated error probability.

| Field | Resolved / tested | Shift | Without deep bend | Recurrence | Highs without a row | Thin recurrence |
|---|---:|---:|---:|---:|---:|---:|
| Wrapped | 223/223 | 0 | 0 | 0/185 | — | 2/76 |
| Angular Reach | 223/223 | 0 | 0 | 0/185 | — | 2/76 |
| Sparse flank | 223/223 | 1 | 1 | 3/183 | 0/3 | 1/76 |
| Original settling | 175/216 | 54 | 54 | 0/118 | 3/21 | 0/74 |
| Regularized settling | 184/223 | 56 | 56 | 0/124 | 4/23 | 0/76 |
| Log-radius GP, Laplace | 220/223 | 46 | 32 | 62/169 | 3/19 | 16/76 |
| Log-radius GP, EP | 220/223 | 46 | 32 | 62/169 | 3/19 | 16/76 |
| Directional, Laplace | 220/223 | 30 | 24 | 88/171 | 2/14 | 23/76 |
| Directional, EP | 220/223 | 30 | 24 | 89/171 | 2/14 | 23/76 |
| Gaussian overlap | 218/223 | 22 | 21 | 8/168 | 2/13 | 2/76 |
| Regional overlap | 219/223 | 22 | 19 | 18/168 | 5/25 | 7/76 |
| Regional overlap + Angular Reach (declined) | 219/223 | 24 | 21 | 18/170 | 5/23 | 7/76 |
| Angular Reach + smooth narrow | 223/223 | 1 | 1 | 0/185 | 0/1 | 5/76 |
| Angular Reach + transport trend | 223/223 | 1 | 1 | 0/185 | 0/1 | 4/76 |

The screen withheld regional overlap with and without [Angular Reach](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) at Mazama for clustered oscillations. Its closest pair at 2 cm is right at 10%. Both log-radius GPs triggered holds at two eruptions and both directional fits at three. The Minoan directional and YTT regional fits need lobe review even though bends are farther apart. Original settling at Vesuvius 1631 triggered extreme extension at 4–8 and 8–16 cm. The eight holds excluding Laplace repeats persisted at 385 × 480. [Regularization](../../src/empirical_isopach/models/README.md#controlling-unsupported-plume-growth) removed that extension. No survey triggered replicated reversal. Neither preferred method triggered a hold.

The original Aso-4 settling fit failed numerical checks. Only that row excludes its seven standard and three thin levels. Both settling versions shift 56 times when those flagged levels are included. Regional overlap misses 64 cm at Aso-4 and Calbuco and 128 and 256 cm at YTT. Compare [held-out scores and coverage](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) separately. The regional term improved outer-quarter measured loss from 1.851 to 1.783 against original overlap, yet 95% coverage reached only 82.6%.

## What to inspect on the maps

- **Aso-4 and Cerro Hudson.** At 1 cm the maximum southern-sector radius is 1,640 km wrapped, 1,639 km Angular Reach and 3,095 km regional. The only fitted site in that sector lies at 98 km. At Hudson the 4 cm northwest sector contains no site. Its areas are 350.5, 158.5 and 409.4 km² respectively. Southeast, 105 of 117 locations affirm ≥4 cm. The regional extension there merits a separate judgment.
- **Vesuvius 1631 and Tajogaite.** At 4 cm, empty sectors account for 93% of the original settling footprint, 15% after regularization, 48% wrapped, 34% Angular Reach and 22% regional. Even the references need scrutiny. Tajogaite has all eight sectors occupied. At 1 cm regional overlap still puts 25% of its area beyond those sectors’ survey radii. Inspect the coast. Its 1 cm area is 0.67 times Angular Reach’s, yet its 32 cm area is 12.4 times as large. The thicker line misses 7 of 42 measurements against 39 for Angular Reach.
- **Sakurajima An-ei.** The 4 cm regional and Angular Reach areas differ by less than 0.1%. Eastward sector reach drops from 45 to 32 km while westward reach increases from 12 to 21 km. Redistribution reaches 27%. Neither line has a deep bend. At the additional 2 cm level, eastern reach drops from 198 to 43 km.
- **Tambora and Taupō.** Between 8 and 16 cm Tambora’s regional axis turns 76° and the spacing percentiles are 12, 120 and 258 km. Angular Reach gives 3° and 85, 134 and 165 km. Resolve phase coverage before interpreting a wind shift. At Taupō the 1–2 cm recurrent deficit rises from 3.5% with Angular Reach to 15.8% regional, yet the regional 2 cm line misses seven fewer measured beds.
- **Detached or hollow contours.** Tajogaite’s log-radius EP field encloses a separate 52 km² high at 2 cm without a qualifying reading. At Mount St. Helens the large regional 2 cm high contains 12 qualifying measurements. Both preferred fits shift at 4 cm there, where seven measured beds support a separate patch. The two regional thin pockets at Campanian Ignimbrite have two and four qualifying rows at 2 and 4 cm. Review both sides of the boundary.
- **Thin beds.** The primary method’s four recurring pairs involve Calbuco, Mount St. Helens twice and Taupō. Keep the [transport trend and smooth narrow ordering](angular-reach.md#second-choice-smooth-narrow) with the extrapolation warnings. Similar standard-level counts cannot decide between them.

## Reproduction and sensitivity

Use the unchanged fitted inputs at [a4bc19dc](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a4bc19dcf3d7bc6c3963df5642050fddae744615). Run the original settling model there and the regularized single wind at [7f7ed8d1](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7f7ed8d1271495856f12df64a043fd0f7432faaf). See the [joint settling comparison](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) for the current command. Check each grid and input digest. Use the two published grids, [historical Laplace and EP fits](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) and [regional overlap](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) with transverse growth 0.08. Use accelerated numerics for the comparisons. Original Angular Reach falls back to wrapped on 17 surveys. Smooth narrow uses the primary grid at St. Helens and Calbuco where their crosswind fits coincide, and plain Angular Reach elsewhere. Standard grids have 193 radii and 240 bearings. The primary grid uses 720 bearings at St. Helens, Calbuco and Fuji, smooth narrow at the first two.

For each field call `models.review.support(field, data, {}, levels)` with the sorted union of `visible_levels_cm` from wrapped’s `deposit.json` map views, then separately with the three thin levels. Match by eruption and cm. Use `models.naturalness.contrast(reference["footprint"], candidate["footprint"])` for each reference. Count `resolved` footprints, shifts, adjacent pairs with a recurring deficit value, highs and pockets as defined above. Use the first call for the screen and the second for thin recurrence. Historical signed packets retain their original diagnostics.

Rotating sector boundaries by 11.25°, 22.5° and 33.75° gives 22–23 regional shifts and 18–21 recurring pairs including the original partition. We refitted Aso-4, Hudson, An-ei, St. Helens, Shikotsu, YTT, Tajogaite, B-Tm, Pinatubo, Campanian and Taupō at 385 × 480. All 65 resolved regional levels retain their component and hole counts. The largest relative area change is 1.73% at St. Helens 2 cm. No recurrence classification changes in 53 eligible pairs. Grid stability leaves the geological uncertainty intact.
