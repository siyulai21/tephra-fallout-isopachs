# Reconstructing fallout from whole sections

[Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/) · [Sequence volumes](../../comparisons/principal-volumes.csv) · [Individual volumes](../../comparisons/joint-volumes.csv) · [Joint scores](../../comparisons/joint-scores.csv)

The same register now supplies the primary single field and any mappable components. **Single field** always targets the sequence, including at Kikai–Akahoya, Neltume, Huilo and Enco. **Joint phases** opens first when the fit resolves several packages or a package and unassigned fallout. A named subtotal can omit fallout. **Source survey** preserves the earlier signed result for its original target, which can be one unit.

The single field and joint sum are alternative reconstructions. Never add their volumes. No result here identifies an unassigned deposit as co-ignimbrite ash or supplies a joint uncertainty interval.

## What one log can tell us

1. [Reduce the register](../../src/empirical_isopach/core/sections.py) by SectionID. Sum disjoint beds in cm before taking logs. Preserve both endpoints of intervals. A missing upper endpoint passes through a sum. In a partial section only the known lower endpoints survive. A partial section containing only upper limits gives no whole-section bound. Its beds can still constrain packages.
2. Treat a complete undifferentiated log as evidence on the sum, regardless of correlation confidence. The [intake rules](../NEW_ERUPTION.md) classify lower-only readings as partial. Even if a research table labels a minimum complete, the solver infers no finite ceiling. A partial log never establishes absence.
3. Fit A+B jointly when both fields exist. Their nonnegative sum constrains each member from above when a finite upper endpoint exists. Never split a pooled bed equally. If B is missing from the model, only the upper bound can constrain A. A direct A reading can put a floor on an inseparable A+B map. An explicit A|B alternative uses an equal likelihood mixture when both interpretations are evaluable. Unknown attribution contributes to section evidence without identifying a phase.
4. Share one unit of weight across visits to a coordinate. Divide the visit weight between a derived total and its direct bed evidence when both enter. Share the bed weight between readings. Do not count initial excesses as independent measurements.
5. Use the [published initialization](joint-sps.md#how-complete-sections-constrain-the-footprint) with positive differences seeding an excess field only when independently mappable. Complete sections with no remaining thickness still constrain it. Without an excess map, an unresolved whole section can cap the represented subtotal. It cannot force the mapped phases to fill missing units.

For example, a complete 10 cm section containing a resolved A+B interval of 6–8 cm leaves at most 4 cm for everything else. Even if the model currently predicts just 2 cm for A+B, those other components cannot claim 8 cm of room without a penalty.

## Conditional fit

[Implementation](../../src/empirical_isopach/joint_sps/evidence.py) · [Tests](../../tests/test_section_evidence.py)

SPS still initializes geometry from reported thresholds. The final fit restores the source events. With predicted log thickness μ and scale σ equal to log 2 combined in quadrature with any known log error, a minimum L contributes −log Φ((μ − log L)/σ). Its gradient never pulls a prediction down. Use the other tail for an upper limit and a probability difference for a range. Point readings use a smooth robust log error with transition scale 1.5σ. Structural caps and floors incur no cost on their feasible side. These are regularized composite scores conditional on the initial template. They do not describe an independently estimated preservation process.

**Single field.** The register supplies only section locations and thickness constraints. An initial experiment that also changed reach lost accuracy on measured distal sections. With minima present, fit one log multiplier with a zero-centred Gaussian penalty of scale log 1.5 and a search radius of that same size. Allow no increase in overrun of an explicit upper limit in training. Test the full step and two halvings against the objective and contour checks. With all minima, the upper scale remains unidentified. The regularization sets it. In the development comparison below 23 fields approach the positive bound, including Spurr and Cerro Negro 1995. Scores should be read with this sensitivity in mind.

**Joint field.** Fit a log amplitude and a smooth change in radial reach per field. Each component starts from its own footprint. The whole-section field contributes a soft volume range of half to twice its estimate on the sum, once. It supplies no phase direction. The original support tiers and segmented law remain unchanged.

At a finite section ceiling U, form the sum B after replacing each disjoint resolved package's prediction by the larger of that value and its reported lower endpoint. For a pooled bed apply this once to the sum. Penalize half the squared positive part of log(B/U)/σ in addition to the observation loss. Only components with room to change contribute derivatives of this penalty. A zero or negative initial remainder never becomes an observation of zero. The constraints are soft because section and model errors can be large.

The directional basis has covariance cos⁶((θ−φ)/2) with three Fourier harmonics. Its direct influence vanishes on the opposite ray. Shared parameters, other readings and the area transform can still couple directions. Scale log reach by 0.55, by r/(r + median positive source radius) in the SPS chart, and by n/(n+8) for n distinct supporting positions and eight fitted parameters. Leave minimum-only shapes fixed. Bound the reach transform smoothly at log 4 and check radial ordering. Use a 0.25 log scale for the amount step and standard normal coefficient penalties.

Propose a step with local derivatives and test it on the rebuilt segmented fields. Try the full, half and quarter steps, then full and half amount-only steps. If aggregate squared finite-ceiling overrun increases, test a common downward adjustment of at most log 2. Require an improved objective, at most a factor 1.5 change in each component volume and acceptable geometry. Otherwise retain initialization. This controls a weighted total, with no guarantee at every section.

## Map and volume agreement

Each component and the single field keep their native core. Outside the join the [segmented exponential](steered-single-field.md) fixes area as a function of thickness. A multiplier moves the join thickness and all thresholds together. Invert the same fitted area ranks and trace the equivalent native SPS level. Check the exported polygons after geographic rounding against the analytical area using the original equal-area projection. For a pooled view, subtotal or joint sum, add thicknesses pointwise and integrate by summing the constituent volumes. Never extrapolate the sum again.

In the development comparison below, across 254 displayed outer levels the median absolute relative area difference was 0.021% and the maximum was 0.038%. The test allows 0.1% for line discretization. Separate spatial quadrature checks every individual field volume to relative tolerance 0.01%.

## Development comparison

This is an exploratory comparison on the 82 registers at [d7e73aa](https://github.com/siyulai21/tephra-fallout-isopachs/tree/d7e73aaf3c2e59c5dae32563da5d01b22c21a46f). The two designs overlap. Refit after withholding each of four spatial blocks and separately the outer quarter of distinct radii. Keep co-located visits together. Use 289 × 480 for publication and 161 × 240 inside folds. Reselect support and excess and recompute the reference from training data only. Score mean absolute natural-log distance to the admissible set, zero inside it. Each available held-out record counts equally. For single fields compare identical sections before and after censoring. For joint fields compare with the previous segmented joint fit on the same training sections. No historical single-layer target stands in for a sequence.

| Target | Spatial blocks scored / eligible | Earlier → current | Outer quarter scored / eligible | Earlier → current |
|---|---:|---:|---:|---:|
| Single, measured | 3526 / 3559 | 0.9244 → 0.9056 | 1023 / 1055 | 1.5287 → 1.4601 |
| Single, minimum | 3405 / 3414 | 0.5586 → 0.4388 | 563 / 563 | 0.8907 → 0.6816 |
| Single, interval | 669 / 672 | 0.6107 → 0.5966 | 240 / 242 | 1.0534 → 0.9909 |
| Single, upper limit | 316 / 316 | 0.1854 → 0.2004 | 131 / 131 | 0.1694 → 0.1869 |
| Joint, measured section | 2082 / 2246 | 0.9497 → 0.9230 | 731 / 731 | 1.7478 → 1.7584 |
| Joint, section minimum | 2898 / 3022 | 0.3801 → 0.3503 | 476 / 476 | 0.7601 → 0.7232 |
| Joint, section interval | 337 / 348 | 0.9625 → 0.9256 | 150 / 150 | 1.5487 → 1.5659 |
| Joint, section upper limit | 247 / 258 | 0.1238 → 0.1183 | 112 / 112 | 0.1169 → 0.1251 |
| Named, measured | 4557 / 5385 | 0.8613 → 0.8473 | 762 / 800 | 0.7432 → 0.7441 |
| Named, minimum | 483 / 588 | 0.4957 → 0.4142 | 51 / 52 | 0.8555 → 0.7618 |
| Named, interval | 208 / 272 | 0.5904 → 0.6174 | 49 / 50 | 0.7216 → 0.7253 |
| Named, upper limit | 106 / 184 | 0.1080 → 0.1216 | 35 / 53 | 0.1435 → 0.1830 |

Spatial prediction improves for measured sections and phases. Measured distal joint error rises by 0.6%. Upper limits and some intervals get worse. Spatial predictions over five times measured thickness fall from 91 to 72 for joint sections but rise from 131 to 164 for the single field. Increasing the ceiling penalty threefold in a sensitivity run raised distal joint measured error to 1.794. Keep the unit penalty. These tests informed development and cannot independently validate the method.

Review covered all 324 maps at proximal, intermediate and full extents. For individual updates compare single-loop topology and inward turns of 20° and 45° and outward turns of 90° at 1%, 2% and 5% chords, including 0.1, 0.25 and 0.5 cm probes. The 2% check flags the downwind tips of Askja D at 16 cm (100°) and the Mount St Helens single field at 0.5, 1 and 2 cm (94°, 94° and 119°). Each spans two chords, each covering 2% of the perimeter. At 0.5 cm on St Helens that covers 48 km of arc. These smooth, narrow closures have no inward turns reaching 20° at that scale. Retain both fits. The Pinatubo and Spurr sums retain shoulders where distinct directions meet. Sparse round fields such as Novarupta H and the broad offshore Kikai excess remain weakly constrained. Smooth geometry alone cannot justify those extrapolations. The Hudson 1991 and Fuji 1707 sums exceed the upper soft volume range.

At [Ilopango](https://siyulai21.github.io/tephra-fallout-isopachs/#ilopango-tbj/G), select **Section totals and bounds**. Omitting SM1-P116 and SM1-P118 together gives Unit G a 309 km northward 1 cm reach. Including them gives 166 km. Southward reach changes from 289 to 325 km. Unit G falls from 4.74 and 9.99 cm in the omission fit to 1.01 and 2.21 cm. The resulting sums of 1.30 and 2.95 cm still exceed the reported 0.20–0.30 and 0.35 cm. The southern change and remaining overpredictions are limitations.

## Reproduce

Run `tephra-isopachs sections ilopango-tbj --output results/ilopango-sections` in a new directory. Read `fields.json` for the additive components and volume estimates, `sections.csv` for bounds and fitted contributions and the numbered NPZ files for log10 cm on the common grid. The Python entry point is `joint_sps.evidence.reconstruct`. Use the [publication commands](../../scripts/README.md) for the maps and folds. In the joint score CSV, `free` is the previous joint control, `survey` the updated single field and `joint` the updated sum.
