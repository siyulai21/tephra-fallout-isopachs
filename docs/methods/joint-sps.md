# Joint Steered Phase Shapes

[Explore Mazama](https://siyulai21.github.io/tephra-fallout-isopachs/#mazama/Joint) · [Component and summed volumes](../../comparisons/joint-volumes.csv) · [Matched errors and coverage](../../comparisons/joint-scores.csv) · [Implementation](../../src/empirical_isopach/joint_sps/)

The [section-conditioned fit](section-evidence.md) with [shared unassigned geometry](#unassigned-shape) and [sparse-bed accounting](known-beds.md) is the current publication method. The atlas opens **By phase** when available, except when a sum that omits known phases is smaller than the **Whole deposit** estimate. Choose **Whole deposit** to see the single field fitted to section totals and bounds. The older results and comparisons below describe development editions.

## Reading the map

One independently mappable package distinct from `cumulative_all` or undifferentiated ash qualifies. At [Laacher See](../../data/audits/Laacher-See/second-review/cores.md#edition-and-phase-coverage) only ULST qualifies.

The publication distinguishes a conditional pool of sparse phases, an excess field with
sparse beds, and an excess field with no identified sparse beds. A pool and an excess
never coexist. Beds with local evidence alone can be missing from the mapped subtotal.
Each change of register triggers new package selection. Select a layer or open the
component volume table to see the labels, limits and excluded correlations.

The [development edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/9253d56b49eb23d0159ab9cd3507843d1eddc693/docs/phases) underlies the counts and scores below. Its 222 layers comprise 133 named fields for 132 packages (two Mazama lower pumice lobes), one pooled pumice map, 22 unassigned fields, 22 subtotals and 44 joint maps. A lone package and its subtotal differ only in overlays. Count each component once.

**Layer evidence** includes partial-stack floors on sum maps. On **Unassigned**, the default markers show the initial positive differences. Section totals show all complete logs, including those without positive excess. A conditional pool shows one combined bound or measurement per log. Click to compare fits. **All reported beds** shows readings, attribution, completeness and sources. Crosses mark mixed observations. Compare at fixed extent. See [interpretations](../../eruptions/phase-interpretations.json) for possible sources of excess.

For example, [Tambora](https://siyulai21.github.io/tephra-fallout-isopachs/#tambora/Unassigned) has a large residual beyond the mapped early falls. Co-ignimbrite ash and missing eruptive units could contribute. Sampling, preservation, correlations and imperfect extrapolation can produce a similar signal. A discrepancy alone cannot identify a physical phase or its volume.

## Which deposits qualify?

- Prefer certainly attributed beds with direct support, then disjoint groups of beds (packages). A label such as A+B can constrain their sum or supply one inseparable map. It cannot do both as independent fields. Require at least eight distinct positive positions, two-dimensional spread and radial variation. Positive intervals and minima count as presence. Use both interval endpoints and [model recovery](section-evidence.md#conditional-fit) for incomplete beds. A phase still needs a usable contour band or a labelled conditional scenario.
- The [Ilopango field audit](../../data/audits/Ilopango-TBJ/field-logs/README.md) gives no general crosswalk between historical T2 and modern units. The atlas uses the modern classification. Historical logs still contribute section constraints. At Shikotsu the basal fall may belong to the pumice package. Map the pumice package without a second basal map.
- Mazama LPU is one observed package. The existing 67.5° directional partition initializes two latent lobes. Fit the shared SPS radial correction to the pooled bed and use their conditional shares for branch support and rank selection. Score the pooled sum once. If a training split cannot support both lobes, fit the pooled bed. Neither lobe has its own independent measurements.
- Each named package applies the [directional check](ring-support.md#named-phases-in-the-published-joint-fit) to its own training sites. For a split package, the penalty acts once on the summed field. The unassigned and sparse components receive no direct directional penalty. The single field informs the volume of the sum and can steer an independently supported unassigned component. Individually steered templates use the [same check for sharp turns](steered-single-field.md#sharp-turns-between-contour-checks) on their own calibrated surfaces. The unassigned layer can inherit changes through the whole-section reference. Fit a preliminary set of named multipliers. Use positive discrepancies at **complete**, attribution-open sections to fit an additional SPS shape if it independently meets spatial and contour requirements. Subtract in linear cm, requiring a positive lower endpoint. Exclude lower-only, upper-only and partial stacks from residual seeding. Never encode an omitted bed or a negative difference as a measured zero. Recompute residual support for each tail law and split.

## Unassigned shape

Use [one directional single field](ring-support.md) per training register for both the segmented volume reference and the following initialization. First require the positive residuals to support a mappable native field on their own. Sharing cannot create a missing phase or a second residual field.

1. Take complete sections containing at least one reading with uncertain attribution or without an exact representation by the named maps. Use only measurements and finite intervals for this weight. With observed thickness $L_i$ (the lower endpoint for an interval) and initially calibrated named sum $N_i$, set $w$ to the mean of $\max(0,1-N_i/L_i)$ over those sections. A supported zero or negative difference contributes zero to that mean. The original bounds and all eligible complete sections still enter subsequent optimization.
2. Let $u$ and $s$ be natural logs of native thickness in the positive-residual and single-field fits on their common grid. At positive residual sites compute one offset $b=\mathrm{mean}(u_i-s_i)$. Initialize the unassigned surface with $(1-w)u+w(s+b)$. A uniform change in single-field amplitude cancels. Sharing varies across eruptions. Use one amplitude alignment for the entire field to avoid introducing bends through separate adjustments at different radii.
3. Recompute the contour screen, integral and segmented continuation for the blend using the original residual evidence. Retain the independent residual shape if the reference is absent, the weight is zero or the blend loses its anchor. Pass the selected shape through complete-section refinement, joint calibration and sparse-bed accounting. All these decisions are repeated inside each training split.

The phase packet records `update.shape_sharing`, including the count of bounded open sections, mean residual fraction and applied weight. The [component table](../../comparisons/joint-volumes.csv) reports `single_shape_weight` on the unassigned row. This fraction weights **log geometry**. It cannot identify a phase, estimate its share of volume or establish a common origin. A strong weight can obscure an unobserved axis. Check withheld flank and distal observations separately.

## How complete sections constrain the footprint

The following geometry step and multiplier calibration **initialize** the current method. Counts and comparisons here describe that development edition. For the final pass see [conditional fitting](section-evidence.md#conditional-fit) and [current volumes](../../comparisons/joint-volumes.csv).

The initial joint fit uses **all complete sections** to refine the geometry of a supported unassigned field. Positive differences still determine whether that field can be fitted. Across 22 such eruptions, 1,747 complete logs supply positive differences for the initial map. The other 471 logs include 243 measurements, 29 intervals and 199 upper limits. They can constrain the reach even where subtraction would give a negative result.

If named beds predict 14 cm at a complete 10 cm section, adding ash worsens the error. Calibration may reduce named amounts. Retain 10 cm and report errors. Never infer a zero. Partial stacks cannot cap totals or steer this initial geometry step. Their valid floors can affect the final conditional update. Among 156 complete logs initially over their ceilings, shared geometry reduces unassigned ash at 91, leaves 40 unchanged and raises it at 25.

1. Start at the calibrated sum. Hold the named fields fixed during a single [geometry step](../../src/empirical_isopach/joint_sps/section_geometry.py). Evaluate the original events on the **sum** in log thickness. For a fully allocated stack, only a finite ceiling can push the excess down in this step. Such a log cannot demand a new component because the named fields fall short. Use the high end of an allocated interval. Keep both endpoints for unresolved intervals and the lower side alone for unresolved minima. Share weight across co-located complete visits and halve it when a package constraint shares the log.
2. Positive differences already shaped the starting field. For those logs centre each loss as \(L(\mu)-L(\mu_0)-L'(\mu_0)(\mu-\mu_0)\), where \(\mu_0\) is the starting log total. This resists departures without a second initial pull. The other complete logs contribute their ordinary losses. A temporary log amplitude absorbs common changes in scale.
3. Let \(r\) and \(\theta\) denote the component grid radius and bearing, and \(R\) its outer radius. Evaluate the old field at \(r'=r e^s/[1+(r/R)(e^s-1)]\), where \(s=b\tanh(h/b)\), \(b=\log 2\). Use the basis \((1,\sin\theta,\cos\theta,\sin 2\theta,\cos 2\theta)\) with coefficients \(\beta\) scaled by (0.20, 0.20, 0.20, 0.10, 0.10). Apply unit Gaussian penalties to the coefficients and temporary amplitude. This fixes the vent and outer rim, preserves radial order and allows broad changes in reach.
4. Discard the temporary amplitude, resample the native grid, recompute support and the segmented tail, then recalibrate **all** amounts on the original observations. Accept only a supported result that lowers the original objective after charging \(\|\beta\|^2/2\). Compare each fit with its own starting amplitudes and volume prior. The volume table records `updated` (14), `retained` (five proposals failed the cost check) or `stationary` (three with no new pressure). Losing the supported join would also retain the initial fit.

A preliminary direct refit let the same positive discrepancies steer geometry twice. At Taupō all complete logs already seeded the field, yet the joint volume rose from 42.59 to 57.93 km³. Centring leaves it at 42.59. This correction was developed after seeing that behaviour. The tests below measure development performance.

## One field per component, one integral per field

Let \(x=\sqrt{A}\) in km, where \(A\) counts every superlevel patch on the common equal-area Earth domain. At the terminal rank \((x_0,t_0)\) keep the full columns inside the contour. Outside, evaluate the native rank of the queried thickness and replace the thickness at that rank. This preserves the shape of each ranked footprint. Use the production support tiers and anchored rate \(k\) from the [segmented method](steered-single-field.md). Use the [same extension](steered-single-field.md#follow-the-evidence-beyond-the-initial-band) separately on the sections, each named field and the conditional excess, before fitting the final multipliers. Extend only from a qualifying 25% or 10% band, one quarter-octave at a time. Each additional level needs at least 5% of its perimeter within that field’s station hull, three distinct locations on each side, nested areas and a resolved contour away from the Earth rim. A reported minimum cannot establish a thinner bed. Stop at the first failure. Conditional branch shares and positive residuals are derived constraints. They do not establish new field observations.

The sparse tiers keep their original rules. Where the band is too short, an exploratory fallback can use the model slope. It requires a resolved bracket and uses a model secant up to one doubling inward, limited to half the remaining log relief. The join and inner areas must change by at most 5% on coarsening. Flag these as `model-slope`. Their tails have little direct evidence.

All section and component estimates use the same segmented exponential. Apply the support extension separately to each field. A single-field volume informs the joint sum only through a soft range.

For each component integrate the mapped core and \(2\times10^{-5}\int x t(x)\,dx\) outside the join in km³. The common 289 by 480 grid and 2,049 log ranks approximate the native area function. Multiplying a map by \(e^{a_j}\) multiplies its join thickness and integral by the same factor. At each site and for the whole Earth,

\[
 T_{\rm named}=\sum_{j\in N}e^{a_j}T_j,\quad
 T_{\rm joint}=T_{\rm named}+e^{a_u}U,\quad
 V_{\rm joint}=\sum_{j\in N} e^{a_j}V_j+e^{a_u}V_u .
\]

The excess term appears only where a residual field can be fitted for the eruption. Never add the single-field survey, fit a second tail to a sum or add equal-thickness contour areas. Independent four-by-four Gauss integration of transformed interpolants recovered every component volume within 0.00042%. This checks numerical conservation only.

## Joint calibration

Hold geometries fixed within each calibration. Refit all log multipliers together, including the excess, against the original package and reduced-section constraints. Initial differences supply no extra measurement likelihood. Complete sections constrain totals even with unknown attribution. Explicit alternatives use an equal mixture only when every interpretation is represented. Upper limits and intervals keep their endpoints. A partial stack provides a lower bound. If no residual can be fitted, an unresolved complete stack can cap the subtotal, while an unresolved partial stack cannot. Every amount calibration scores minima by survival, including the one preceding residual estimation. At fully allocated sections score the named sum and constrain the entire sum by the finite budget. An excess field cannot improve a named misfit by filling that gap. The final section fit adjusts component reach and amount.

Share one unit of weight across visits to a location. Where both views are used split the section weight equally between package readings and their derived sum. Use robust log discrepancies with scale log 2 combined with reported error, event probabilities for censored observations, and Gaussian penalties on the log multipliers with scales log 1.5 for named beds and 1 for excess. This is a composite objective conditional on the shapes. It supplies no posterior intervals or independent evidence for co-ignimbrite origin.

Use the segmented single-field volume \(X\) as a soft prior **once on the sum**. On \([X/2, 2X]\) its penalty is zero. Outside, use half the squared log distance to the nearest boundary divided by \(\log^2(1.25)\). The penalty acts on total volume, with gradients proportional to component volume shares. The data can pull the result outside the range. Report those cases explicitly. This range is a modeling choice. It has no confidence level.

- All published volume references come from the single field fitted to the same section register. The catalogue verifies the estimate and factor on regeneration.
- [Kikai–Akahoya](../../eruptions/kikai-akahoya/README.md) illustrates why scope matters. The source survey covers Unit A alone. Both current reconstructions include evidence from the distal Akahoya blanket.
- In development fits and every holdout, refit one SPS field to **training sections only**, including their bounds. Apply the common screen and the same tail law to that field. No full-catalogue volume enters the holdout. A missing reference disables the penalty. The section fit is recorded separately in `training_reference_km3`.

Compared with the [previous publication](https://github.com/siyulai21/tephra-fallout-isopachs/blob/55a87ae54dbfaaa4a94cbeec35e0421b6a03d554/comparisons/joint-volumes.csv), Mazama falls from 182.09 to 170.57 km³. Tambora rises from 110.43 to 119.05 km³. At Tambora the added constraints reduce inferred ash locally, yet the extrapolated unassigned volume rises from 75.21 to 87.67 km³ as the supported contour and thinning rate respond. The improvement in penalized fit is only 0.018. Treat that volume as especially sensitive to extrapolation.

### Final section update

Re-evaluate observed beds and section totals jointly, including undifferentiated complete logs with zero or negative initial excess. Apply a one-sided survival score to observed minima. Reserve the lower endpoints of directly resolved packages before evaluating a finite section ceiling. Update amounts and smooth directional reaches together, rebuild segmented maps and test objective, budget, volume and shape safeguards. A rejected step retains the initial fit. The production model allows **zero or one** unassigned field.

## Using the phase register

The [18 register attributes](../NEW_ERUPTION.md#phase-table-columns) locate vents, sites, logs (SectionID) and readings (EvidenceID). The phase download links rows to operators, fields, section roles and sources. Site and Reference carry no weights. Check Kind against ThicknessCompleteness before using bounds. SequenceScope, Phases and PhaseAttribution set membership. SectionCompleteness governs sums, bounds and residuals.

A pooled A+B+C reading can cap mapped A+B. An observed A can supply a floor for an inseparable A+B package. Use only the common represented subset for a ceiling and a represented superset covering every interpretation for a floor. The [operator and event rules](section-evidence.md#what-one-log-can-tell-us) explain the distinction between a structural constraint and a reported lower limit.

## Contour review

Inspect each named or unassigned lobe at proximal, intermediate and full extents. Use [turns and topology](contour-naturalness.md) to locate features and check against bearings, thickness and sampling. A shoulder where smooth lobes intersect can be natural. Review the sum for physical consistency and report its features separately. An intersection alone does not disqualify the individual lobes.

## Predictive limits

Refit geometry, support, segmented tails, the single-field reference and excess within each of four spatial folds and a separate overlapping distal split. Move all visits to a position together. Report matched counts and errors by evidence type. The [section study](section-evidence.md#development-comparison) gives the conditional fit comparison. Read the [live component scores](../../comparisons/joint-scores.csv) for the current edition. Scores on measured sections do not independently validate attribution or unassigned geometry.

## Reproduction

Use the [section workflow](section-evidence.md#reproduce) for the published estimates. The [earlier calibration study](https://github.com/siyulai21/tephra-fallout-isopachs/blob/31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037/docs/methods/joint-sps.md#using-the-phase-register) preserves the old register counts, contour flags, prediction tables, adverse results and replay instructions.

## Minimum sections as residual seeds (development only)

Publication uses `minimum_seeds="off"`. It still uses minimum sections as constraints during calibration. To reproduce the trial, call [`evidence.reconstruct`](../../src/empirical_isopach/joint_sps/evidence.py) with the same register and `primary(slug)` options, adding one of the following arguments.

- `minimum_seeds="direct"` allows a section with open attribution and positive lower residual to initialize unassigned fallout. Subtract the training-only named sum from the lower endpoint in linear cm. Preserve the remainder as a minimum conditional on those named fields. A measured partial stack and an explicit minimum retain their different SPS exposure and survival treatments. A resolved named subset, including alternatives covered entirely by mapped units, cannot generate another component this way. Upper limits and nonpositive differences supply no positive seed. Retain the original joint events and sparse reservations. Only bounded sections estimate the survey weight. A minimum cannot establish a finite thin-side bracket.
- `minimum_seeds="anchored"` also requires four distinct, bounded positive positions. Both trials retain the usual combined spatial support requirement of at least eight distinct locations, radial variation and two-dimensional spread.
- [`minimum_seeds="conditional"`](../../src/empirical_isopach/joint_sps/minimum.py) leaves existing excess, pools and named maps fixed. After sparse-bed accounting, test an addition only where both excess and pool are absent. Recompute positive residuals using the final named fields, require anchored support with a positive minimum and require a quarter, limited or extended perimeter band after shape sharing. Fit one nonnegative amount against the original training events including complementary ceilings. Keep only improvements over effectively zero addition. Cap its segmented volume at the positive difference between the same-fold whole-section estimate and the mapped sum. This is a conditional budget assumption. It cannot establish a geological upper limit or identify the source of missing ash.

### Paired development check at `dbc1027`

All 58 published joint fits were reproduced from their registered data. Each of four spatial blocks and a separate outer-quarter test refitted the complete procedure on the training register (161 × 240 grid). Score mean absolute natural-log distance to the allowed interval on matched observations. The direct and anchored comparisons were specified first. The conditional trial followed inspection of their failures. These estimates still require independent testing.

| Reconstruction | Block sections (7,267) | Distal sections (1,912) | Block packages (5,735) | Distal packages (720) |
|---|---:|---:|---:|---:|
| Published | 0.58695 | 1.01149 | 0.74148 | 0.74168 |
| Direct | 0.54053 | 0.97292 | 0.74009 | 0.74013 |
| Anchored | 0.57553 | 1.00206 | 0.73998 | 0.74017 |
| Conditional | 0.58372 | 1.01149 | 0.74148 | 0.74168 |

Direct seeding offered 800 extra minima across 43 registers. It changed 37 joint maps, including seven new residual fields. It worsened mean block section error in 13 eruptions. A new 32 cm indentation at Kikai and a 4 cm sharp turn at Hudson persisted at 577 × 960. At Sunset Crater one bounded site and 48 minima drove the volume from 0.49 to 1.87 km³. Requiring four anchors still allowed a southwest extension at Upper Scoriae 1 dominated by unsampled sectors. Restricting updates to existing fields also failed to improve every aggregate score.

Conditional additions changed 56 paired block predictions. Nineteen improved, two worsened and 35 stayed within bounds. Mean block error fell for Bishop Tuff, Cape Thera and Makushin Driftwood. No paired eruption mean increased. The eruption bootstrap interval for the block change includes zero. Eligibility varies by fold.

Full-register conditional additions passed the contour screen without new flagged levels on the added fields or their sums. Check the limits of those maps.

- Cape Thera reaches the 1.346 km³ budget. Tentatively assigned core LC21 still has 0.36 cm predicted against 42 cm reported.
- Makushin Driftwood adds 0.067 km³, reaching 0.369 km³. Held-out errors rose at D0250 and D0822.
- Nisyros Upper Pumice reaches 12.816 km³. About 71% of the extra volume lies beyond the join. This addition qualified only in the full fit.

Keep these as research scenarios. The current atlas, volume estimates, input registers and publisher defaults are unchanged.

### Directional regularization of missing excess (development only)

Use `minimum_seeds="regularized"` to test a narrower question. Can the positive lower bounds recover missing fallout while preserving every named phase and previously fitted unassigned map? Apply one rule to all registers. First run the publication fit including sparse-bed accounting. Where no excess exists, recompute positive residuals on **final named fields** with the direct policy. Require at least one eligible open minimum and ordinary spatial support. If a sparse pool exists, compare it with one shared remainder that must still carry the sparse floors. Never add the two. The whole-section field supplies a volume prior only.

Fit SPS to those residuals with directional support. To limit off-axis spread, use distinct nonvent positive locations $x_i$ in the vent-centred equal-area coordinates of the polar mesh. Put $n$ equal to their count, $S=\sum_i x_i x_i^T$, $Q=(S+I\,\mathrm{tr}(S)/(2n))/(n+1)$ and $m=\sum_i x_i/(n+1)$. This adds one isotropic contribution with the empirical mean squared range and zero displacement. Multiply the native thickness at $x$ by

$$
\exp\left[-\tfrac12\left(\sqrt{x^T Q^{-1} x}-x^T Q^{-1}m\right)\right].
$$

The bracket is positive away from the vent because $Q-mm^T$ is positive definite. The penalty is continuous and increases linearly in log thickness along each ray. It favours directions and lengths represented in the residual sites without encoding unsampled locations as zero thickness. Directional sampling bias remains possible. The half-strength is a development choice. Recompute the support screen and segmented continuation on this attenuated map. Sparse and short brackets are eligible and deserve explicit review.

Fit one log volume against the original training events, including complete-section ceilings and sparse reservations. Use a Gaussian penalty with scale $\log(1.25)$ on the log ratio of joint to same-fold whole-section volume, centred at zero. Cap the total at twice the reference under the default factor. Require lower unpenalized training loss on comparable events than for the incumbent. Where a sparse bed has no previous prediction, include its local constraint in estimation but compare the section terms only. Retain the incumbent when support, volume room, a resolved join or improvement is missing.

#### Paired comparison on the registers at `b11756d`

All 58 joint fits, including the three revised by #590, used the same splits and mesh settings as above. Refit the published controls and check against their registered volumes and validation summaries. Mean absolute natural-log distance to the allowed interval is lower for better predictions.

| Held-out target | Matched | Published | Direct | Regularized |
| --- | ---: | ---: | ---: | ---: |
| Spatial blocks, sections | 7,286 | 0.58528 | 0.53846 | 0.53733 |
| Distal quarter, sections | 1,920 | 1.01775 | 0.98277 | 0.97011 |
| Spatial blocks, packages | 5,725 | 0.74390 | 0.74247 | 0.74390 |
| Distal quarter, packages | 692 | 0.73886 | 0.73725 | 0.73886 |

Regularization improved 8 of 57 scorable block means and 5 of 56 distal means. None increased. Individual section losses rose at 14 block and 3 distal targets. Package predictions and availability were identical to publication. Block error fell 28.1% on minima and 1.5% on measured sections. Excluding Askja and Sunset Crater leaves gains of 2.48% and 1.86% on block and distal sections. In a further leave-one-compass-quadrant-out check after choosing the rule, section error fell from 0.83391 to 0.79150 over 6,381 pairs. Cordón Caulle worsened from 1.738 to 1.828 when averaged over quadrants. Holding out the southeast left only 29 readings to train on. This check reuses the development eruptions.

All 171 named maps and 31 existing excess maps stayed fixed. The 51 unchanged joint sums include Kikai and Hudson. On the seven additions, 65 resolved excess contours across the union of displayed levels and thin checks each enclosed the vent in one loop. No inward turns of 20° or more were detected at the three review scales. Eight Askja contours had outward tip turns exceeding 90° at the 5% scale only. They are smooth elongated ends on inspection, including at finer resolution, with uncertain distal reach. Cape Thera never reaches the direct trial’s 256 cm level. Upper Scoriae 1 shifts the 0.5 cm residual reach from 1,132 km southwest to 530 km east-southeast.

Keep the experiment separate from publication. Askja and Sunset Crater each have one bounded positive location alongside 42 and 48 minima respectively. Sunset replaces the conditional pool and hits the volume ceiling. Omitting each lone bounded position still yields an addition, with refitted joint totals of 1.016 and 1.267 km³ respectively. The other five additions disappear if all their bounded positive sites are omitted. Nisyros Upper Pumice only qualifies in the full register. Spatial prediction of lower bounds gives limited evidence for absolute volume, distal extent or phase attribution.

### Allow lower bounds to move existing excess maps

Use `minimum_seeds="adaptive"` in `evidence.reconstruct` for this development
fit. The previous `regularized` comparison asked only about missing maps.
It cannot test how a minimum changes an established field. Publication
continues to use `off` while these variants are evaluated.

1. Recompute the named templates and preliminary multipliers on the training
   register. For an attribution-open section with lower endpoint \(L\), use
   \(L-\sum_k T_k(x)\) in cm if positive. The difference is a **conditional
   lower bound** on the remainder. It can change after calibration. Fully
   accounted named subsets constrain their owners. Preserve the exposure
   model for partial stacks and the survival likelihood for explicit minima.
   Keep zero and negative discrepancies in the original event constraints.
2. Use the same set of residuals as `direct` for every eligible field,
   including those identifiable from bounded sections alone. Require
   ordinary spatial support and a resolved join. Only bounded sections
   estimate survey shape sharing. Lower bounds cannot supply a thin-side
   bracket. Joint calibration still uses the original section, package,
   complementary ceiling and sparse-bed constraints. A shared remainder
   includes the sparse beds once.
3. When the bounded positions provide spatial support, start with the
   unrestricted all-seed SPS. Review the **calibrated excess**, separately
   from the sum, at 0.1 cm and quarter octaves from 0.125 cm to its peak.
   Invert the segmented volume law to trace each native contour. Count
   failures of single-loop vent enclosure and, separately at 1%, 2% and
   5% of perimeter, inward turns of at least 20° and 45° and outward turns
   of at least 90°. A flag triggers a second fit. Use it only if at least
   one count falls and none rises, summed over levels within each category.
   Smooth, elongated ends can flag. Inspect the actual maps as well.
4. The second fit (`minimum_seeds="mixed"` when used unconditionally)
   applies SPS directional support to all positive sites. If a bounded-only
   SPS can be fitted independently, align its mean log thickness at the
   seed positions. Blend the native log fields, giving the all-seed
   field weight \(m/(m+2b)\), where \(m\) and \(b\) count distinct minimum
   and bounded positions respectively. Half weight per one-sided position
   is an exploratory shape prior. It does not change the likelihood weights.
   Recompute support and survey sharing on all seeds, project the tail and
   recalibrate. Neither fit consults a saved map or held-out targets.
5. Without independent bounded support, use the all-seed directional
   attenuation described above from the outset. Its prior uses the unique
   positive positions. Recheck the segmented join. If the fitted total
   exceeds twice the training section reference and the named sum leaves
   positive room, reduce only the shared remainder to that room. This
   assumption limits volume without identifying the distal thickness.
   If the named sum alone exceeds the limit the remainder cannot repair it.

The two alternatives can have different peaks. Report missing ranks,
individual contour changes and locations of flagged turns alongside the
aggregate comparison. The training diagnostic guided development.
Independent validation of the inferred fallout remains open.
