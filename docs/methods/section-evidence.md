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

**What the observation says.** For a true lower limit L, the survival cost is −ln Φ((μ − ln L)/σ). Here μ is predicted log cm and σ combines ln 2 and the reported log error in quadrature. Its derivative is negative and tends to zero above L. Use the other tail for an upper limit and a probability difference for an interval. Measurements enter as log residuals, with a smooth robust loss at 1.5σ in transport and joint calibration. A structural cap or floor from package containment costs nothing on its feasible side.

**What is assumed about preservation.** An incomplete section can measure part of a deposit accurately. Model a missing log ratio D ≥ 0 with a half-normal scale τ. Given the retained amount L, integrate the log-bed scatter over D. With d = μ − ln L and h² = σ² + τ², the [exposure density](../../src/empirical_isopach/models/footprints.py) is

\[
 p(d)=\int_0^\infty \phi_\sigma(d-u)\,2\phi_\tau(u)\,du
      =\frac{2}{h}\phi(d/h)\Phi\!\left(\frac{\tau d}{\sigma h}\right).
\]

Here φ and Φ are the standard normal density and CDF, and φ with a subscript denotes a zero-centred normal density with that scale. Each reading has its own integrated loss. A near-threshold prediction can rise locally. Very large extrapolations can incur a cost from the missing-fraction assumption. The data themselves give no finite ceiling.

**Single field.** Estimate geometry, steering, profile and radial thinning together in successive SPS fits to whole-section evidence. For a minimum use a weighted sum of costs, (1 − w) times the survival cost plus w times −ln p(d). Set τ = ln 2. For retained subtotals of partial sections with no explicit source minimum, take w = 1. A bounded interval in such a subtotal contributes its lower endpoint to the sequence floor. For reported minima take w = 8/(8 + n), where n counts distinct measured or interval positions in the training sections. The eight-position support scale makes the extra penalty weaker as evidence for the field accumulates. This is a regularized composite fit. The missing-fraction distribution and weights are assumptions. Actual recovery rates are unknown. No post-fit multiplier is applied to the deposit.

**Named templates.** Incomplete recovery of a bed uses τ = (ln 2)/2 and w = 1 in the template. This narrower prior distinguishes recovery within a bed from missing entire units. Each later joint amount and reach fit scores the original lower-bound event. If several fields represent a package, score their sum. Never infer a zero from a partial section. The conditional excess fit uses section events against named plus unassigned thickness, including sections without positive excess.

Thresholds still locate positive observations, initialize parameters, centre log coordinates and weight bearings for steering. They do not become exact thickness targets in the primary fit. The optional peak correction requires direct measurements. For a steered field with angular zoom z ≥ 1, the penalty on reversal of the native log-radius slope begins when steering cancels 0.85/z^(1/4) of that decline. This regularizes very narrow tips. It leaves the broad-plume penalty unchanged and does not set a minimum absolute thinning rate. A terminal band needs finite thin-side evidence at every tier. When that fails for a field with minima, the traditional threshold ranks may delimit a **one-sided scenario**. This conditional extrapolation reports zero verified thin-side support. Both angle and volume can be sensitive to the preservation prior. With neither a bracket nor a usable scenario, withhold the map. Only the signed source survey retains the point convention for historical replay.

**Joint field.** Fit a log amplitude and a smooth change in radial reach per field. Each component starts from its own footprint. The whole-section field contributes a soft volume range of half to twice its estimate on the sum, once. It supplies no phase direction. All components use the same bracketing and segmented law as the single field. A component can additionally use a single verified bracket and a model-based slope.

At a finite section ceiling U, form the sum B after replacing each disjoint resolved package's prediction by the larger of that value and its reported lower endpoint. For a pooled bed apply this once to the sum. Penalize half the squared positive part of log(B/U)/σ in addition to the observation loss. Only components with room to change contribute derivatives of this penalty. A zero or negative initial remainder never becomes an observation of zero. The constraints are soft because section and model errors can be large.

The directional basis has covariance cos⁶((θ−φ)/2) with three Fourier harmonics. Its direct influence vanishes on the opposite ray. Shared parameters, other readings and the area transform can still couple directions. Scale log reach by 0.55, by r/(r + median positive source radius) in the SPS chart, and by n/(n+8) for n distinct supporting positions and eight fitted parameters. Leave minimum-only shapes fixed. Bound the reach transform smoothly at log 4 and check radial ordering. Use a 0.25 log scale for the amount step and standard normal coefficient penalties.

Propose a step with local derivatives and test it on the rebuilt segmented fields. Try the full, half and quarter steps, then full and half amount-only steps. At each geometry step check the re-screened volume of each field. Project its log amplitude to the nearest point inside the factor 1.5 volume limit if the correction is at most 0.25 and total local amplitude change at most 0.75 in absolute log units. Halve an unsafe field step up to twice before retaining its prior field. Recheck the combined objective and volume limits. If aggregate squared finite-ceiling overrun increases, test a common downward adjustment of at most log 2. Require an improved objective, at most a factor 1.5 change in each component volume and acceptable geometry. Otherwise retain initialization. This controls a weighted total, with no guarantee at every section.

## Map and volume agreement

Each component and the single field keep their native core. Outside the join the [segmented exponential](steered-single-field.md) fixes area as a function of thickness. A joint component amplitude moves its join thickness and all thresholds together. Invert the same fitted area ranks and trace the equivalent native SPS level. Check the exported polygons after geographic rounding against the analytical area using the original equal-area projection. For a pooled view, subtotal or joint sum, add thicknesses pointwise and integrate by summing the constituent volumes. Never extrapolate the sum again.

In the earlier development comparison, across 254 displayed outer levels the median absolute relative area difference was 0.021% and the maximum was 0.038%. The test allows 0.1% for line discretization. Separate spatial quadrature checks every individual field volume to relative tolerance 0.01%.

## Development comparison

Compared with [44ef0aba](https://github.com/siyulai21/tephra-fallout-isopachs/tree/44ef0aba33b09bad4a7ebe8d7b120b6e35e326e1) on the same 83 phase registers. Refit four spatial blocks and a separate outer quarter with all visits at each test position removed before any field, prior or excess decisions. Use 161 × 240 folds and 289 × 480 full fits. Compare absolute natural log distance to the permissible thickness set on matching predictions. The earlier joint benchmark covers 48 eruptions. Report coverage by kind because a bound can have zero error even with a poor thickness prediction.

| Target | Spatial pairs / eligible | Earlier → revised | Outer pairs / eligible | Earlier → revised |
|---|---:|---:|---:|---:|
| Single, all | 8112 / 8158 | 0.6460 → 0.6077 | 2006 / 2041 | 1.0632 → 1.0542 |
| Single, measured | 3594 / 3628 | 0.9010 → 0.9027 | 1047 / 1080 | 1.4207 → 1.3942 |
| Single, minimum | 3454 / 3463 | 0.4400 → 0.3435 | 568 / 568 | 0.6712 → 0.6640 |
| Single, range | 740 / 743 | 0.5685 → 0.5815 | 259 / 261 | 0.9335 → 0.9792 |
| Single, upper | 324 / 324 | 0.1913 → 0.2110 | 132 / 132 | 0.1685 → 0.1831 |
| Joint, all | 5733 / 6031 | 0.6130 → 0.5890 | 1507 / 1507 | 1.0894 → 1.0796 |
| Joint, measured | 2143 / 2301 | 0.9636 → 0.9426 | 749 / 749 | 1.4704 → 1.4679 |
| Joint, minimum | 2954 / 3070 | 0.3670 → 0.3461 | 481 / 481 | 0.6894 → 0.6629 |
| Joint, range | 384 / 397 | 0.8719 → 0.7844 | 164 / 164 | 1.1818 → 1.1806 |
| Joint, upper | 252 / 263 | 0.1205 → 0.1300 | 113 / 113 | 0.1324 → 0.1333 |
| Named, all | 5423 / 6501 | 0.7956 → 0.7860 | 911 / 969 | 0.7173 → 0.7055 |
| Named, measured | 4581 / 5403 | 0.8617 → 0.8632 | 762 / 799 | 0.7454 → 0.7415 |
| Named, minimum | 484 / 593 | 0.4209 → 0.3153 | 52 / 53 | 0.7559 → 0.6023 |
| Named, range | 252 / 321 | 0.5962 → 0.5609 | 62 / 64 | 0.6423 → 0.6417 |
| Named, upper | 106 / 184 | 0.1208 → 0.1340 | 35 / 53 | 0.1830 → 0.1866 |

All six pooled comparisons improve. Absolute error increases for several kinds, particularly upper limits and single-field ranges. Cordon Caulle loses on both single-field tests. The aggregate also weights dense eruptions more. These are exploratory follow-ups on development data. A survival-only treatment for true minima left lower-only fits unstable. Tightening the recovery prior at sparse sections worsened distal predictions. Halving the exponent of the angular bandwidth adjustment from 1/2 to 1/4 retained more flexibility. The stronger version gave 1.0657 single-field distal error.

Count predictions more than a factor of five beyond the nearest permitted thickness. In spatial blocks, single / joint / named counts fall from 808 / 607 / 664 to 786 / 570 / 639. In the outer quarter they change from 386 / 316 / 91 to 415 / 308 / 83. Single-field underestimates of measured outer beds rise from 229 to 251. Most net new extreme errors across all outer section types are concentrated in Kikai–Akahoya, Oruanui and Cordón Caulle. With equal weight per eruption the mean single-field outer error still falls from 1.1779 to 1.1566.

At Mount St Helens the earlier point-count requirement excluded A3. Thirteen certain positions include eleven positive intervals. A3 plus unassigned fallout is a new partition. Its own coverage and errors are in the case materials. There is no historical joint comparator here. Keep the 13 tentative correlations out of the A3 template.

### Visual review

Inspect vent, intermediate and whole-deposit views of the 83 single fields, 174 joint components and their distinct sums. Score individuals on all displayed levels plus 0.1, 0.25 and 0.5 cm probes below the peak. Triplets count bend runs spanning 1%, 2% and 5% of the perimeter on either side of a vertex. Sums can have shoulders where dissimilar phases meet.

| Version | Individual levels | Inward ≥20° | Inward ≥45° | Outward ≥90° |
|---|---:|---:|---:|---:|
| Earlier | 1921 | 0 / 0 / 2 | 0 / 0 / 0 | 1 / 5 / 89 |
| Revised | 1955 | 0 / 0 / 3 | 0 / 0 / 0 | 2 / 4 / 104 |

Every tested individual level has a single vent-enclosing loop. The extra long-chord turns warrant inspection in narrow plumes. A denser exploratory sweep of sixteenth-octaves from 2^(−54/16) to below 1,024 cm and the peak gives a maximum 2% outward turn of 150.5° → 132.0° for Mount St Helens and 130.4° → 128.6° for Calbuco. Calbuco has more pointed levels (6 → 15 outward runs), despite the slightly lower maximum. Both still close tightly downwind. At Taupō the whole field turns southeast. The pooled lower pumice at Mazama and the Spurr and Pinatubo sums still have shoulders at intersections. Sparse round fields such as Novarupta H and the wide offshore Kikai residual remain uncertain.

The exported polygons were checked at 264 outer levels. The largest relative area error was 0.0394%. The largest relative volume difference across 257 component and single-field quadratures was 0.00045%.

### Sensitivity and outstanding errors

* At An-ei the single field rises from 0.391 to 1.953 km³. Several positive records at 382–805 km follow a gap beyond 49 km. The earlier fit was orders of magnitude too thin at several of those sites. The wider footprint still underpredicts distant measured beds. Its lateral reach is weakly constrained.
* El Chichón rises from 0.371 to 1.145 km³ in the single field. There are 119 minima in 123 sections. EC-POZ supplies a 0.1 cm outer measurement. Treat the nearly round thin footprint cautiously. Aniakchak T2, Taupō Y5main, Spurr and Cerro Negro 1995 require conditional extrapolation.
* At Ilopango, omitting SM1-P118 and SM1-P116 raises the modeled total from 3.21 and 1.43 cm to 12.63 and 5.68 cm. Both Unit G and the unassigned component respond. The full-data estimates still exceed 0.35 and 0.20–0.30 cm respectively and are worse there than the earlier fit. Budgets are soft.

## Earlier development comparison

The [previous results on 82 registers](https://github.com/siyulai21/tephra-fallout-isopachs/blob/44ef0aba33b09bad4a7ebe8d7b120b6e35e326e1/docs/methods/section-evidence.md) include the original scores, visual checks and Ilopango omission experiment. That estimator initialized at thresholds and allowed an amplitude adjustment for the whole single field. Tripling the joint ceiling penalty increased distal measured error from 1.7584 to 1.794.

## Sparse named beds in joint SPS · development option

Run `tephra-isopachs sections okmok-ii --known-beds --output results/okmok-known` in a new directory.
The [conditional reconstruction](../../src/empirical_isopach/joint_sps/known.py) starts with the published primary fit.
The switch leaves publication and the single field unchanged. Read `update.sparse` in `fields.json`
for scope, labels, deferred correlations, local bounds, the fitted contribution and the remaining
shortfall. Only the listed spatial components have volumes. A local reservation is a diagnostic
at a logged section. Do not integrate it, add it to another estimate or score it as prediction.

**Which readings count.** Determine mapped owners from training data. A pooled owner
covers all its constituents. Require certain attribution and evidence of disjointness in
a common log or an explicit [stratigraphic link](../../src/empirical_isopach/joint_sps/surveys.py).
These links use the distinct numbered or lettered units in the registered source rows
(Nicholson at Aniakchak, Naranjo et al. at Hudson, the Laacher See subdivisions, Young
at Mazama, Wulf et al. at Middle Pumice, Rawson et al. at Neltume and Sigurdsson & Carey
at Tambora). Existing nomenclature exclusions take precedence. In particular, summing historical
T2 with modern Ilopango units could count the same material twice. Those readings still inform
their sections. Inspect `unresolved` before interpreting any sum as complete.

Add disjoint endpoints in cm within each log. An upper limit provides no positive floor.
Allow a finite ceiling for a pool observed in full. In a complete stack that logs only
some constituents, subtract the lower endpoints of the other mapped packages from the
upper total. Leave room for uncorrelated fallout. A partial stack missing constituents
has no such ceiling. Keep different visits separate.

**With a fitted remainder R.** R can already contain an unmapped B. Reserve at least
its local lower endpoint b using max(R,b) in the complete-section budget. Score a direct
floor on R and retain survival scores for minima. If A+B and a distinct C are logged,
protect R ≥ C and A+R ≥ (A+B)+C together. The original cap on A still applies. Share
package and section weights at a location. Keep resolved maps fixed. Refit R only when
a floor is undershot. Require a decrease in squared positive log shortfalls, the usual
projected objective and geometry checks, and no increase in finite budget risk without
a common rescaling. The map can still miss a site. Report the shortfall explicitly.

**Without R.** The known contribution consumes room even with no map. Include the
observed floor as a fixed contribution to the ceiling when updating the resolved
packages. A separate *conditional* pool needs at least three non-collinear positive
positions and finite upper information. With less evidence keep the mapped subtotal
and site budgets. There is no implied zero and no inferred area from a lone exposure.

The sparse family uses the linear SPS distance with an orthogonal flank term.
In equal-area coordinates x, let q = (√(1+|v|²) |x| − v·x) / L. The vent is a focus.
The core is exp(p − q) cm. Its area at q is π L² q² √(1+|v|²). The mean unit vector
m of n distinct positive nonvent bearings gives a regularization centre
v₀ = m / √(1+1/n−|m|²). Use independent unit Gaussian penalties on the drift displacement
scaled by √(1+|v₀|²), on log semimajor e-fold length (centre half the median nonzero
positive radius, SD 0.7), and on p (centre median detected log endpoint plus two, SD 2).
Optimize the robust measurement and censored event loss, complete-section overflow
above that already incurred and the usual soft total volume prior. These assumptions
substitute for missing geometry. They cannot identify separate axes or separate volumes.

At the largest fitted q of the positive positions, continue with the segmented exponential
in √area. The final map and volume use the same numerically integrated join and Earth
limit. Refuse a join that reaches the Earth rim. Add the pool once. This component has
no independent thin-side support claim. Keep it distinct from a general excess field.

### Development check

On the 49 primary joint cases at `85db8d62`, rebuild all eligibility and fits within
each [position split](../../src/empirical_isopach/joint_sps/surveys.py). Use 289 × 480
nodes for full fits and 161 × 240 for training folds. Score [distance to the reported
interval](../../src/empirical_isopach/joint_sps/validation.py) on common predictions.
Each distal test overlaps the spatial experiment. These cases informed development.

| Paired targets | Count | Published mean absolute log error | Conditional |
| --- | ---: | ---: | ---: |
| Sections, spatial blocks | 5,989 | 0.5982 | 0.5877 |
| Sections, distal quarter | 1,579 | 1.1061 | 1.0898 |
| Resolved packages, spatial blocks | 5,431 | 0.7865 | 0.7865 |
| Resolved packages, distal quarter | 911 | 0.7070 | 0.7068 |

Both models lack a joint prediction for 326 of 6,315 spatial section targets. The gains
concentrate in Makushin Valley and Okmok II. Section upper-limit error increased by
less than 0.001 in each design. A trial moving all components harmed Kelud and Laacher
See. Circular pools scored better overall but overextended on the flanks. The retained
candidate added no individual loop failures or extra aggregate turn flags at 1, 2 or
5 percent of perimeter across displayed levels plus 0.1, 0.25 and 0.5 cm probes.

Two cases support a new conditional pool. At Okmok II the A1+A2 term adds 0.610 km³ to
0.264 km³. At OK-A01 the joint predicts 60.2 cm against 114–116 cm. At OK-A09 the pool
predicts 2.69 cm against a 0.4 cm ceiling. Sunset Crater adds 0.00887 km³ for B23, B34
and B45. Holding other maps fixed and deleting one pool location at a time gives additions
of 0.406–0.642 and 0.00353–0.00995 km³ respectively. These are sensitivity ranges.
The northern reach at Okmok and the eastern flank at Sunset Crater have little direct
support. Whole-eruption volumes remain uncertain.

## Reproduce

Run `tephra-isopachs sections ilopango-tbj --output results/ilopango-sections` in a new directory. Read `fields.json` for the additive components and volume estimates, `sections.csv` for bounds and fitted contributions and the numbered NPZ files for log10 cm on the common grid. The Python entry point is `joint_sps.evidence.reconstruct`. Use the [publication commands](../../scripts/README.md) for the maps and folds. In the joint score CSV, `free` is the pre-refinement joint fit, `survey` the updated single field and `joint` the updated sum.
