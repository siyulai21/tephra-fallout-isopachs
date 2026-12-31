# Steered Phase Shapes for the publication catalogue

Use `tephra-isopachs sections aso-4 --output results/aso` for the primary [whole-section field](section-evidence.md). Use `tephra-isopachs fit aso-4 --output results/survey` to reproduce the signed source survey. Use a fresh output directory for each fit. [Browse maps](../../eruptions/README.md) · [Download volumes, diagnostics and reviews](../../comparisons/principal-volumes.csv) · [Earlier Regional Reach edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c494a31a826e40affeac36cdbec86d88bb882677/eruptions)

## What the surface represents

The primary **Single field** targets the whole sequence. Reduce the phase register by physical section. Fit one [SPS profile](steered-survey.md) with [site-specific exposure and censoring](section-evidence.md#conditional-fit) throughout the shape fit. A partial section supplies at most a floor. The recovered fraction is uncertain. There is no subsequent deposit-wide thickness multiplier. Compare [Joint phases](joint-sps.md) where the register supports components.

The signed **Source survey** uses the original fitting table. Its target can be a single layer or a composite. The survey comparisons and case diagnostics below retain that target. Regional Reach stays available with `--model angular-reach+regional-flanks`.

The primary section fit first checks for [directional bias from proximal sampling](ring-support.md). Steering allows the axis and angular width to change with distance. The shape fit penalizes unsampled flanks where forward evidence continues. The monotone radial adjustment and positive log contrast preserve angular order at a fixed radius. The subsequent local correction below can change that order. Neither the previous map nor a published volume enters the fit. Primary fits integrate over missing log thickness and use lower-tail survival information as described in the observation policy. Report held-out log distances separately by kind. The signed survey keeps point fitting and reports separate exceedance scores. Both preserve upper limits and ranges. A survey fold too sparse for a directional shape gets a radial prediction and a flag. A full survey this sparse cannot produce a directional map.

The Interactive Atlas starts with the thickest isopach in the doubling sequence (0.5, 1, 2, 4 cm and so on) that encloses at least 95% of the modeled observation locations for the selected map. If even 0.5 cm falls short, the Atlas keeps that contour and reports the coverage. This display choice leaves the volume estimate and the contours used for extrapolation unchanged. Historical survey figures used a 90% target.

## Sharp turns between contour checks

A directional change in log thickness can almost cancel radial thinning over a short interval. Even a smooth steering function can then fold an isopach sharply while both adjacent contours look regular. Check the calibrated training grid before computing areas, selecting the terminal band or fitting the joint sum. Apply this check to steered whole sections and individually fitted named packages. Split lobes, unassigned mixtures and sums can have genuine saddles and receive no direct correction. The signed source survey keeps its original fit.

1. [Trace the outer crossing](../../src/empirical_isopach/models/phase_transport.py) along each bearing. Subdivide each 0.35 natural-log step below the vent into 16 intervals over the steering screen's thickness range. Use 500 equal arc samples and 2% chords. Only a closed loop reaching the [deep inward turn threshold](../ADDING_METHOD.md#quantifying-contour-shape) of 45° activates the second step.
2. Let $z$ be the calibrated log field. Compute a reference $b$ with the same footprint, flank attenuation, amplitude and radial calibration, omitting the directional gain and local core change. On each ray [fit a nonincreasing sequence](../../src/empirical_isopach/models/steered_survey.py) to $z-b/2$ by weighted least squares. Weights proportional to squared radius represent annular area on the log grid. Where steering already leaves at least half the reference decline, an ordered ray needs no displacement.
3. Smooth only the displacement with a Gaussian of width one steering slope interval (5° in bearing and the equivalent $\pi/36$ in log radius). Wrap across north and take zero displacement outside the radial mesh. This softens the half-slope target. Keep the vent fixed and accept only a smaller worst turn with no higher peak. Recompute ranks, segmented extrapolation, joint constraints and predictions from the resulting surface.

These are regularization choices. A finite set of levels can miss a narrow feature, and a reduction can leave a severe bend. Review individual contours, local evidence, topology and the joint layers at every scale. A genuine direction change can also create a shoulder.

### Development check against d4e8976

The [previous edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/d4e8976ca123b0d4fe40857c1e58ab02d089ecc6) already showed the Kikai–Akahoya defect. Use its registers and compare the same four spatial blocks and distal quarter with every step refitted on training data. Across 113 eruptions (57 joint) all 565 holdouts gave identical predictions and coverage. Pooled mean absolute natural-log distance stayed at 0.705774 for 13,301 available single-field sections and 0.711131 for 15,182 matched joint section and package scores. Repeated designs overlap. These splits do not demonstrate a predictive gain.

A separate Kikai sensitivity used the full publication grid and ten smaller groups. Assign sorted unique projected positions by NumPy `default_rng(0).permutation(n) % 10`, keeping all visits together. The correction activated in seven fits. Section error improved from 0.21740 to 0.21547 (449 single-field tests). Joint error rose slightly from 0.24763 to 0.24952 (449 sections and 324 packages). This interpolation test has nearby training sites and does not establish extrapolation skill.

Compare all 404 layers at 2,370 displayed levels plus the distinct 0.1, 0.25 and 0.5 cm checks, 3,426 layer–level pairs in total. Kikai alone changed. Review of its nine layers from core to full extent found no new sharp turns, holes or detached patches. At 16 cm the worst inward turn on the single field fell from 41.8° / 63.1° / 77.0° to 4.4° / 7.6° / 8.2° on 1% / 2% / 5% chords. Doubling radial and angular resolution gave 63.1° to 7.6° at 2%. A separate 12–20 cm sweep in 0.05 cm steps found 31 of 161 levels with a 2% inward turn of at least 45° before correction and none afterwards. The worst turn was near 15.1 cm. The 16 cm reach stayed at 323.6 km. An earlier global tightening of steering cut it to 285 km and lost the 45 cm Mizukami site. The local change retains that site inside the contour but still underestimates it (16.75 to 16.09 cm). The single and joint estimates moved from 137.16 to 137.20 and 160.26 to 161.48 km³, respectively. The joint estimate still depends strongly on the unresolved component.

## Anchored segmented exponential

Use the fitted median on the WGS84 equal-area grid. For each quarter-octave level within the observed range, find the complete superlevel area including every component. Count distinct station coordinates whose fitted and observed values agree on the side of the contour. An upper bound can establish the thin side, a range must put both endpoints on the same side, and a minimum can establish the thicker side only. This holds at every tier of the primary fit. The signed survey retains threshold bracketing in the initial search for replay. The counts below refer to those surveys. If no band qualifies, see [one-sided scenarios](section-evidence.md#conditional-fit).

Reject nonpositive areas, contours reaching the antipodal rim and changes of more than 5% when the grid is coarsened in both directions. First establish a continuous band. Apply the following tiers in order. The counts describe this initial selection, before extending it. Within the first tier that works, take the run starting at the thinnest eligible level. Each quarter-octave step must be present and area must strictly decrease toward thicker contours.

| Support tier | Perimeter within survey hull | Distinct sites on each side | Minimum consecutive levels | Cases |
|---|---:|---:|---:|---:|
| quarter-perimeter | 25% | 3 | 5 | 57 |
| limited-perimeter | 10% | 2 | 5 | 6 |
| sparse-brackets | unrestricted | 1 | 5 | 4 |
| short-brackets | unrestricted | 1 | 3 | 1 |

Five levels cover one doubling. The last tier allows at least half a doubling in a narrow thickness range. Hunga has four levels. Flag every fallback tier. If no tier qualifies, withhold the volume estimate. The hull can bridge unsampled sea, and neighboring ranks are strongly dependent. These are exploratory support rules, with no claim of calibrated coverage.

### Follow the evidence beyond the initial band

For a catalogue **single field**, step outward from a quarter-perimeter or limited-perimeter band one quarter-octave at a time. At each step require all the following.

- Area increases strictly, the next rank is present, and the area still passes the resolution and Earth-rim checks.
- The station hull contains at least **5%** of the perimeter.
- At least **three distinct coordinates on each side** have a compatible native SPS value and an observation that establishes that side. A minimum can support the thick side. On the thin side a measured value or upper endpoint must fall strictly below the rank. The column `bounded_thinner_sites` records this stricter count.

Stop at the first failure. The extension cannot initiate an isolated run or rescue an unbracketed survey. It moves the join in 28 of 68 surveys. Report these as `extended-perimeter` with a limited-support warning. SPS already uses [angular gaps and sampled flanks](../../src/empirical_isopach/models/footprints.py) to limit unsupported spread. Requiring broad hull coverage again can truncate a lobe with measured distal fallout. A narrow group of sites can establish continued transport along one bearing while leaving most of a loop unconstrained. Sparse fallback bands keep their original selection. [Joint SPS](joint-sps.md) applies the same extension independently to each named field, the conditional excess and the single field fitted to the section register. Their anchors can differ. The survey tests below concern single fields only.

### Fit and integrate the continuation

Let $x=\sqrt{A}$ in km, $t$ in cm and $(x_0,t_0)$ the outermost accepted rank. Fit at most the outer nine levels, spanning two doublings, by least squares through the anchor. With $d_i=x_0-x_i$ the positive rate per km is

$$k=\frac{\sum_i d_i \ln(t_i/t_0)}{\sum_i d_i^2}.$$

This window limits the leverage of thick proximal levels while averaging over changes in slope near the boundary. The complete mapped columns inside the contour give $V_{\rm core}$. Beyond it, integrate a continuous sequence of exponential segments. Set $k_j=k/2^{j/2}$ and $t_j=t_0/4^j$. Each segment starts at $x_j$ and ends at $x_{j+1}=x_j+\ln(4)/k_j$. Stop at $X=\sqrt{A_{\rm Earth}}$, truncating the last segment.

$$V_{\rm bulk}=V_{\rm core}+2\times10^{-5}\sum_{j:x_j<X}\int_{x_j}^{\min(x_{j+1},X)}x\,t_j\exp[-k_j(x-x_j)]\,dx \quad (\mathrm{km}^3).$$

The factor $2x$ comes from the area differential. Do not add another slab under the mapped core. Thickness quarters as the segment length grows by $\sqrt{2}$, so distant segment volumes asymptotically halve. These are prescribed breakpoints, chosen in development after observing distal underprediction. The initial slope and join alone come from the supported band.

### From the same curve to the map

The core retains its fitted thickness at every point. Outside it, find the total area of the native SPS field at least as thick as the location of interest, including all separate patches and excluding holes. Evaluate the segmented curve at the square root of that area. This single monotone transformation preserves the ordering of thickness and lets the plume bend with distance.

To draw a line at $t$ in segment $j$, solve $x=x_j+\ln(t_j/t)/k_j$. Then find the native SPS threshold enclosing $x^2$ and trace it on the original interpolant. An outer label can therefore move to a different native contour. Its outline, position, orientation and any detached patches come from SPS at the new area. A level below the Earth-wide minimum has no finite ring. The method never stretches a lobe or changes a bearing independently.

[The implementation](../../src/empirical_isopach/publication/segmented.py) tabulates 4,097 log thresholds with extra resolution near the join. It interpolates native log thickness before applying the transformation. The publication checks the resulting areas at the doubling levels and independently integrates mapped thickness with four Gauss nodes per dimension in every polar cell. Both must agree with the curve within 0.01% relative error. The PDF and web map use the same thresholds. Exported lines are simplified for viewing.

Contour limits, station enclosure, gap volumes and bend checks use the continued field. Held-out forecasts and quartile integrals still describe the native fit. The quartile surfaces do not bound the segmented estimate. [Joint SPS](joint-sps.md) transforms each component’s outer ranks separately before adding their thicknesses.

**Read the sensitivity alongside the estimate.** The [algorithm](../../src/empirical_isopach/thickness_area/terminal.py) also gives a single slope using up to one doubling. The historical whole-profile multi-segment exponential, power law and Weibull fit the selected run and can change the core too. In the volume CSV, `principal` selects only the anchored segmented estimate. The [catalogue](../../comparisons/principal-volumes.csv) retains `terminal_cm` for the join, `terminal_rate_per_km` for its initial rate and `one_octave_km3` for the single-slope diagnostic.

**Kurile Lake motivates the extension.** The [KO survey](../../eruptions/kurile-lake-ko/README.md) includes a cluster of beds across the Sea of Okhotsk. Stopping at 4.76 cm put 24 of 42 measured beds at least 1 cm thick outside the 1 cm line. The 10% alternative reached 1.19 cm and gave 79.4 km³. With continuous evidence down to 0.707 cm, the native 1 cm outline encloses 38 of those 42 beds. Estimated bulk volume rises from 46.0 to 81.3 km³, including 26.3 km³ beyond the new join. The 0.5 cm rank has only two thinner sites and does not qualify. Only 6.2% of the perimeter at the join lies inside the hull. Closely spaced lakes and possible [sediment focusing](../../data/audits/kurile-lake-ko/README.md) limit interpretation. Compare `mapped_sps_cm` with `interpolated_median_cm` in each station table.

### What happens when stations are withheld?

This is **development evidence**. KO prompted the change. The 5% and 10% alternatives were compared on the same previously used partitions. We refit SPS on the training coordinates of each of the 565 saved partitions and repeated the support decision without the withheld records. We scored the mapped thickness at each measured test bed on a 193-radius, 720-bearing grid. The native column below uses the untransformed median prediction. Mean absolute natural-log error weights each measured bed equally within a design. Lower is better.

| Withheld set | Paired folds | Paired beds / measured | Native SPS | Original segmented | Extend to 10% | Extend to 5% |
|---|---:|---:|---:|---:|---:|---:|
| Geographic block | 262 | 3,483 / 3,515 | 0.848 | 0.961 | 0.926 | 0.925 |
| Angular quadrant | 210 | 2,892 / 3,464 | 1.346 | 1.655 | 1.628 | 1.621 |
| Outer quarter | 63 | 982 / 1,011 | 0.857 | 1.351 | 1.300 | 1.296 |

Only 535 folds support a paired comparison. Twenty-one training sets require a radial fallback and nine more lack a qualifying band. With the 5% extension, average error falls in each design even after omitting any one eruption. Results on a 129 by 240 grid agree in direction. Directional transfer remains uncertain. Campanian Ignimbrite worsens on quadrant holdouts, and resampling eruptions gives a 95% range of −0.092 to +0.007 for the quadrant change (5,000 draws, seed 10823, distal then geographic then quadrants). The 5% and 10% variants are close. Both still predict measured beds less accurately than native SPS on these pairs.

For 5% versus the original screen, minimum violations change from 1,475 to 1,473 in geographic blocks, stay at 1,665 in quadrants and fall from 304 to 301 distally. Conflicts with upper bounds or ranges change from 469 to 472, 416 to 418 and 187 to 184 respectively. These are point comparisons to observed constraints. The probabilistic scores on the case pages still evaluate the native predictor.

We retained 5% for the single-field publication because it preserves more supported native geometry and gave the smallest mean error of the three segmented options in each design. Eliminating the hull minimum changed only two more joins and did not recover additional missed bed–contour pairs in the full surveys. These checks cannot verify offshore extent or the integrated volume.

## Interpreting the estimates

Read the [current volumes](../../comparisons/principal-volumes.csv) with the [column definitions](../OUTPUTS.md). For a section fit, subtract `section_tail_km3` from `principal_volume_km3` to recover the mapped core. The [68-survey comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/docs/methods/steered-single-field.md#what-changes-across-68-surveys) gives historical examples including Aso-4 and Tambora. Its primary column refers to those signed survey targets.

## Prediction and geological review

Use the [current section comparison](section-evidence.md#development-comparison) and the case-specific reviews. Compare measured errors, minima, ceilings and ranges separately. Recompute every fitted field from training data in each split. Check individual contours at all three scales and note unsupported reaches even on smooth maps.

The [earlier survey review](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/docs/methods/steered-single-field.md#prediction-and-geological-review) records geographic, quadrant and distal scores against Regional Reach, including worse distal upper-limit loss. The [paired survey forecasts](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/steered-survey.csv) and [survey map reviews](../../eruptions/map-reviews.csv) retain those evidence definitions.
