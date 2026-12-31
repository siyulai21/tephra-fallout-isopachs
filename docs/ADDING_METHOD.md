# Revise the reconstruction

Document the proposed geometry or observation change, affected inputs and why the available field evidence supports it. Compare the incumbent and candidate fields on the same audited rows, geographic partitions, observation policy and physical integration domain. Fit and tune each holdout with training data. Record new scientific assumptions and keep an immutable reference to the preceding calculation. [Validation and reproduction](VALIDATION.md)

## Visual and geological review of isopachs

Give geological plausibility and quantitative prediction **equal weight** in choosing a reconstruction. Record each judgment separately. Require both to be satisfactory before recommending a replacement. The primary single-field model is [Steered Phase Shapes](methods/steered-single-field.md). Compare it first with [Regional Reach](methods/regional-flanks.md), the designated second choice. A material failure or unresolved conflict in either assessment makes that case provisional. Publish negative comparisons with the warning beside the map and volume.

Apply these checks to existing and new methods for every eruption. Recheck all affected layers after a data change and the full catalogue after a general model change. **Start with the flags on each map, including inherited ones.** Equal totals can hide a persistent problem, a moved bend or a new defect replacing an old one. Compare changes only after inspecting each edition on its own.

1. **Trace every level at every scale.** Put the incumbent and candidate on the same frames with the same stations, units and levels. Start with the printed plate. Use the grid to follow crowded, cropped, unlabeled and detached lines. Record what leaves each frame and check beyond the outer line. A change in automatic display limits can hide a lost lobe. Read the proximal contours again within the full-deposit picture.
2. **Read the deposit geologically.** At the proximal scale check vent geometry, the first few kilometres, thickness maxima, nesting and holes. In the intermediate view trace changes in direction, bends, necks and bridges between station groups. At full extent check lobes, distal closure, thin beds and reach into unsampled or independently identified upwind sectors. Look for artefacts from terrain, coastlines, sampling and interpolation. Multiple phases can produce genuine turns or separate maxima.
   - Inspect curvature, spacing, eccentricity, orientation and topology. Follow transitions between lobes and check for oscillations, sharp indentations, narrow protrusions and unsupported isolated patches.
   - Use [turns on every closed loop](#quantifying-contour-shape) in `review` output to locate bends. Check nearby observations, refine the grid and compare smaller loops by eye. A turn angle alone cannot establish geological support.
   - [Measure the whole footprint and changes across levels](methods/contour-naturalness.md). Compare both wrapped and original Angular Reach. Check the area and reach of each flank, coverage by direction and distance, centroid, elongation, axial turn, spacing, repeated indentations and evidence inside detached highs and enclosed lows. Read the measurements with the maps even when every bend count is zero.
   - Look for artificial concentric bullseyes at the vent, displaced maxima or secondary peaks without supporting observations, and abrupt transitions from proximal to distal contours.
   - Challenge excessively diffuse fans, upwind spread and extension into unsampled directions. Check whether rigid or rounded outlines miss measured thickness structure or changes in dispersal direction.
3. **Challenge the interpretation.** Read the [geological screen](methods/contour-naturalness.md#when-to-withhold-a-recommendation) for repeated oscillations, extreme extrapolation and replicated reversals. Withhold a recommendation while any such conflict remains. A confirmed artefact can disqualify a method even when its prediction score improves. Compare both flanks and opposing bearings at like distances. Overlay actual values, qualifiers and documented non-detections. Separate a survey gap from a searched absence. Check any wind inference against independent, phase-matched evidence. Query the field at conflicting sites and withhold influential stations or sectors. Avoid hand clipping, imposed axes and invented zeroes.
4. **Report the two judgments together.** Identify the level, scale, observations, strongest contrary evidence and remaining test. Pair this with held-out geographic and directional scores, coverage, one-sided minima, known-deposit recovery and changes in direct and thickness–√area volumes. A median line can miss individual noisy beds. Look for coherent spatial errors and consequential unsupported volume. Treat cases used to design the change as development evidence.

### Resolve each flagged contour

1. **Inventory both editions.** Identify the input and fit revisions. Match by eruption, layer, thickness, loop and location. Include the union of displayed levels, the thin checks below and any missing or open outlines. Record inherited, new, moved and resolved features. Confirm an apparent fix at the old location and thickness even if display limits changed. A single closed loop can still have a sharp notch.
2. **Locate and challenge.** For each flagged contour inspect every run at 1%, 2% and 5% of perimeter. These chord lengths complement the three map views. Locate the turn in kilometres from the vent, check neighbouring contours and bracket the feature with finer log-thickness steps. Refine around the worst turn until its location and severity stabilize. Repeat on a finer spatial mesh and check sampling sensitivity for borderline features. Inspect the unflagged contours too, including abrupt changes of spacing or reach.
3. **Explain the geometry.** Compare nearby sections on both sides at similar radii, their bounds and the strongest contrary observation. Check the whole field, each named phase or lobe, any pool and unassigned excess individually. For a bend in a sum, overlay the component fields and verify that their intersection explains it. A supported narrow plume can have a sharp tip. Neither elongation nor a sum label alone explains a flag.
4. **Record a decision per flagged level and per map.** Cite the location, affected scales, evidence, competing explanation and conclusion in the review or field audit. Explain every run if several share a level. Retain a supported feature with its rationale. Withhold a recommendation for an unexplained feature or confirmed artefact, name the next test and flag any provisional publication beside its map and volume. After a correction repeat both geological and predictive review. An unchanged count, a good score or a previous acceptance cannot close a flag.

The [section publisher](../scripts/README.md#phase-layers-and-relief) prepares a local checklist from the full fitted grids. Other methods can use [the same findings](../scripts/visual_review.py) on each full `support` report. The small `bends` summaries in Atlas packets count only severe 2% turns. They cannot certify a review.

**Example.** [Kikai–Akahoya before correction](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d01052cd2e4f41cda08163c5ab88f054b8598f92/docs/sections/kikai-akahoya.json) had one deep inward bend. At 16 cm the northern flank turned 63.1° over 2% of its perimeter. A closer sweep found a worse turn near 15.1 cm. [Rechecking the same field evidence](methods/steered-single-field.md#development-check-against-d4e8976) showed the revised 16 cm turn fell to 7.6° with the same reach. The nearby 45 cm section still needs its underprediction reported.

[Catalogue review](../eruptions/README.md) · [Vesuvius example](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c998c758d1f1bb2876f2b1452c56118117e54d53/eruptions/vesuvius-1631/README.md#geometry-and-prediction) · [Publication policy](maintenance/README.md)

## Quantifying contour shape

Match thicknesses and grid resolution where possible. Report the radial and angular node counts for each fit. Check differences again at a common resolution when comparing a refined tip to a coarser grid. Record the union of the doubling levels from both maps, even where one model never reaches a level. Check 0.1, 0.25 and 0.5 cm separately to expose thin tails beyond the display range. Calculate on complete outlines before cropping the three map views. The [review command](../src/empirical_isopach/models/README.md#run-a-comparison) compares a candidate to the signed publication grid. For example, to compare original Angular Reach against the published grid with gap and flank thinning, run

```sh
tephra-isopachs review mount-st-helens-1980 --model angular-reach \
  --numerics accelerated --reference eruptions --output results/review-original
```

Open `results/review-original/mount-st-helens-1980/comparison.png` beside `support.json`. Read the published and candidate sections separately. Use `--baseline wrapped-angular-covariance` for the earlier wrapped edition or `--baseline angular-reach` for original Angular Reach. The [matched example and 38-eruption results](methods/contour-naturalness.md#findings-across-38-eruptions) include [regional overlap](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) and the [single wind correction](../src/empirical_isopach/models/README.md#controlling-unsupported-plume-growth). The [joint settling example](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) shows why a new lobe needs tests on thin flanks, distal holdouts and changes in the inner contours.

1. **Count bends.** The [measurement code](../src/empirical_isopach/models/review.py) joins paths across north in the equal-area plane. Follow each closed loop counterclockwise from its farthest vertex using 500 equally spaced samples around the perimeter. At each sample measure the signed change in direction between the incoming and outgoing chords. Each chord spans **2%** of the perimeter (10 samples). Repeat at 1% and 5% to distinguish short kinks from broad turns. On a circle the outward angles are 3.6°, 7.2° and 18° at 1%, 2% and 5%.
2. **Flag short runs.** Screen for inward turns ≥20°, deep inward turns ≥45° and outward turns ≥90°. Count a contiguous run meeting a threshold once, including a run crossing the sample origin. Two runs separated by a sample below threshold count twice. Report each threshold and scale separately. The 20° counts already include the 45° turns. Find both extrema, their nearest stations and the corresponding arc lengths in kilometres in each contour’s `loop_metrics`. Check narrow tips and sharp indentations against the surrounding beds.
3. **Check shape and topology.** Report the number of loops and levels with multiple loops. A second boundary can enclose a hole or a detached patch. For each loop with area $A$ and perimeter $P$, compactness $4\pi A/P^2$ approaches one for a circle and falls for long or irregular outlines. The area fraction missing from its convex hull, $1-A/A_{\rm hull}$, measures concavity. Compare changes between successive levels with station support, directional reach and the share of volume in the widest survey gap. A highly elongated lobe can have strong field support.
4. **Report denominators.** In `geometry.by_scale.2pct.inward_45`, `bends` counts runs over all loops, `levels` counts affected thickness levels once each and `main_levels` restricts the level count to the largest loop by area. Repeat with `inward_20` and `outward_90`. Use `thin_geometry` for sub-centimetre levels. Report unresolved levels separately. A missing line gives an empty list. An unclosed or non-simple outline gives null. Both exclude the level from the resolved count.

### Historical single-field example

The [65-survey comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/38d78fd7ef5e27e353382120a9cf5330d62dede3/docs/ADDING_METHOD.md#current-single-field-maps) had no 1% or 2% bend flags. The 5% chords picked up the waist of Tajogaite and several elongated tips. Recalculate the counts for the edition under review.

### Two bends on one contour in the earlier transport trend

![Two inward turns above the 45° threshold on the 0.1 cm St. Helens contour. The profile shows two separate runs.](methods/contour-bends.png)

At Mount St. Helens, the outer 0.1 cm contour turns inward by 85.3° on the northern flank and 52.2° on the southern flank. Thirteen of the 500 samples meet the threshold in two groups. Record two bends and one affected level. The deepest turn lies 25.8 km from the nearest accepted station. The [1 cm publication line](../eruptions/mount-st-helens-1980/README.md#primary-reconstruction) has no comparable inward bend. The more distant 0.1 cm line tests extrapolation outside the displayed footprint.

### Archived contours across 38 eruptions

The [transport trend maps](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a71ab54b599844c1388d1bc14d871aee49bb6807/eruptions) show 224 distinct eruption–level pairs and 225 closed loops. The extra loop is the 4 cm patch at Mount St. Helens. The three thinner checks per eruption add 114 levels and 115 loops, including a separate 0.5 cm loop at Calbuco. All levels resolved. Each entry counts **distinct bends / affected levels**. Measure each chord over the indicated fraction of its own loop, on each side of the point.

| Contours | Arc per side | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|
| Displayed | 1% | 1 / 1 | 0 / 0 | 0 / 0 |
| Displayed | 2% | 8 / 7 | 0 / 0 | 6 / 6 |
| Displayed | 5% | 9 / 7 | 0 / 0 | 26 / 18 |
| 0.1, 0.25 and 0.5 cm | 1% | 11 / 7 | 4 / 3 | 1 / 1 |
| 0.1, 0.25 and 0.5 cm | 2% | 18 / 13 | 4 / 3 | 10 / 9 |
| 0.1, 0.25 and 0.5 cm | 5% | 20 / 15 | 2 / 2 | 26 / 19 |

The [archived case table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/comparisons/principal-volumes.csv) gives 2% counts per eruption. Each case links all three scales in `support.json`. The short indentations at St. Helens register at 1% and 2% but vanish at 5%. The broad waist at Taupō on the 0.25 cm line first exceeds 45° at 5%. Read the scales separately. A single feature can register at several scales.

**Check borderline flags.** Keep the same outlines and chord fractions. Shift the starting point by half of one sample interval, then separately repeat from the original start with 1,000 and 2,000 samples per loop. Across all 340 loops, every displayed count held at all three scales. Only the [Laacher See 0.25 cm line](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/eruptions/laacher-see/results/angular-reach+transport-trend/support.json) changed classification. Its maximum inward turn at the 2% scale rose from 19.98° to 20.09° in each repeat. This adds one flag to the 18 thin inward bends ≥20° in the table. Inspect the curve and its nearby measurements before interpreting a small difference in counts.

### Worked comparison across 38 surveys

The [development comparison](methods/angular-reach.md#geometry-and-field-support) covered 233 eruption–level pairs on the grids from [PR 285](https://github.com/siyulai21/tephra-fallout-isopachs/pull/285). Its union of levels can differ from the levels on the current publication plates. Entries below give **distinct bends / affected levels** across all closed loops at the 2% scale. The last column counts levels with more than one loop. B-Tm’s 1,024 cm line exists only in early narrow.

| Model | Resolved levels | Inward ≥20° | Inward ≥45° | Outward ≥90° | Multiple loops |
|---|---:|---:|---:|---:|---:|
| Original Angular Reach | 232 | 11 / 10 | 0 / 0 | 5 / 5 | 0 |
| Early narrow | 233 | 480 / 112 | 316 / 92 | 239 / 86 | 20 |
| Smooth narrow | 232 | 11 / 10 | 0 / 0 | 6 / 6 | 1 |
| Angular Reach with transport trend | 232 | 11 / 10 | 0 / 0 | 6 / 6 | 1 |

The transport trend still has four deep bends on three of 114 additional thin levels. Two occur on the Mount St. Helens 0.1 cm contour and one each on the Calbuco 0.1 and 0.25 cm contours. Check the mapped sites before deciding what a flag means. At St. Helens a separate 4 cm patch has field support. At [Vesuvius 1631](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/eruptions/vesuvius-1631/README.md#primary-reconstruction) the 4 and 8 cm lines show no inward turn at the 2% scale. Yet 49.6% of the modeled volume lies in a 214° sector without thickness stations. The southern extension remains questionable. Refine the radial and angular mesh around any consequential feature and repeat the measurements. These thresholds help locate problems and carry no automatic model-selection weight.

## When does a gap suggest upwind?

Upwind is opposite the transport direction for a given phase, height range and time. A cumulative deposit can have several such directions. Thin beds are harder to find and preserve, so the observation pattern can carry information. Its meaning depends on how sites entered the survey.

- Compare opposite bearings in the **same distance bands**. Use thickness gradients, grain size, secure correlations, contemporaneous winds or phase-specific accounts. A dip in site counts alone cannot separate thin fallout from lack of opportunity to observe it.
- Reconstruct the sampling frame from traverses, examined sections and cores, intact horizons, preservation, access and reporting practice. Distinguish a site with no target entry from an inspected section with no bed. Only a defensible detection limit supports a quantitative upper bound. Coastal truncation can end terrestrial sampling even when the plume continues offshore.
- For a future model, separate the chance of a visit, survival and detection of a bed given fallout, and inclusion in the report. A gap weighs against a thick lobe when many independent, suitable sites were searched with high sensitivity. Where sampling effort or preservation is unknown, compare alternative detection assumptions and retain uncertainty. Avoid counting the same field evidence twice through site density and measured thickness.
- Test with a known downwind sector hidden, a transect truncated at a coast, a genuinely searched thin flank, and phases with turning winds. Check recovery of the concealed lobe, false upwind extensions, coverage and visual plausibility before adopting a directional penalty. Keep external checks independent of whichever records inform the fit.

Distinguish **angular coverage** from **radial reach**. Plot each off-vent bearing against distance. A shoreline can stop sampling beyond a certain radius even where nearer sections span the compass. A geographic holdout can create an empty sector where the actual survey has none. Recompute coverage from training sites in each fold and inspect the full survey separately. The [sparse-flank experiment](../src/empirical_isopach/models/sparse-flank.md) tests both cases.

The [comparison tool](../src/empirical_isopach/models/README.md#run-a-comparison) reports the observation classes and land fraction separately. [Vesuvius and Tajogaite](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/README.md#what-a-missing-sector-means) illustrate the distinction.
