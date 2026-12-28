# Joint Steered Phase Shapes

[Explore Mazama](https://siyulai21.github.io/tephra-fallout-isopachs/#mazama/Joint) · [Component and summed volumes](../../comparisons/joint-volumes.csv) · [Matched errors and coverage](../../comparisons/joint-scores.csv) · [Implementation](../../src/empirical_isopach/joint_sps/)

The [section-conditioned fit](section-evidence.md) is the current publication method. **Joint phases** opens first on multiphase maps. Choose **Single field** for a reconstruction of all section totals and bounds. The older results and comparisons below describe development editions.

## Reading the map

One independently mappable package distinct from `cumulative_all` or undifferentiated ash qualifies. At [Laacher See](../../data/audits/Laacher-See/second-review/cores.md#edition-and-phase-coverage) only ULST qualifies. Of 47 joint maps, 20 have one independently mappable package, including 19 added under the one-package rule. The 22 maps showing only the named sum include 13 of those 20 and nine with multiple packages.

The [development edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/9253d56b49eb23d0159ab9cd3507843d1eddc693/docs/phases) underlies the counts and scores below. Its 222 layers comprise 133 named fields for 132 packages (two Mazama lower pumice lobes), one pooled pumice map, 22 unassigned fields, 22 subtotals and 44 joint maps. A lone package and its subtotal differ only in overlays. Count each component once.

**Layer evidence** includes partial-stack floors on sum maps. On **Unassigned**, colour shows original thickness or bounds. Rings mark complete logs without initial positive excess. Click to compare fits. **All reported beds** shows readings, attribution, completeness and sources. Crosses mark mixed observations. Compare at fixed extent. See [interpretations](../../eruptions/phase-interpretations.json) for possible sources of excess.

For example, [Tambora](https://siyulai21.github.io/tephra-fallout-isopachs/#tambora/Unassigned) has a large residual beyond the mapped early falls. Co-ignimbrite ash and missing eruptive units could contribute. Sampling, preservation, correlations and imperfect extrapolation can produce a similar signal. A discrepancy alone cannot identify a physical phase or its volume.

## Which deposits qualify?

- Prefer certainly attributed beds with direct support, then disjoint groups of beds (packages). A label such as A+B can constrain their sum or supply one inseparable map. It cannot do both as independent fields. Require at least eight distinct positive or interval stations, six point rows at four or more positions with two-dimensional spread, and radial variation. Initialize at reported thresholds. Restore minima as one-sided events in the final update.
- The [Ilopango field audit](../../data/audits/Ilopango-TBJ/field-logs/README.md) gives no general crosswalk between historical T2 and modern units. The atlas uses the modern classification. Historical logs still contribute section constraints. At Shikotsu the basal fall may belong to the pumice package. Map the pumice package without a second basal map.
- Mazama LPU is one observed package. The existing 67.5° directional partition initializes two latent lobes. Fit the shared SPS radial correction to the pooled bed and use their conditional shares only for branch support and rank selection. Score the pooled sum once. If a training split cannot support both lobes, fit the pooled bed. Neither lobe has its own independent measurements.
- Each named shape uses its own training data. The single field can inform the volume of the sum. Its geometry never steers the components. Fit a preliminary set of named multipliers. Use positive discrepancies at **complete**, attribution-open sections to fit an additional SPS shape if it independently meets spatial and contour requirements. Subtract in linear cm, requiring a positive lower endpoint. Exclude lower-only, upper-only and partial stacks from residual seeding. Never encode an omitted bed or a negative difference as a measured zero. Recompute residual support for each tail law and split.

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

Hold geometries fixed within each calibration. Refit all log multipliers together, including the excess, against the original package and reduced-section constraints. Initial differences supply no extra measurement likelihood. Complete sections constrain totals even with unknown attribution. Explicit alternatives use an equal mixture only when every interpretation is represented. Upper limits and intervals keep their endpoints. A partial stack provides a lower bound. If no residual can be fitted, an unresolved complete stack can cap the subtotal, while an unresolved partial stack cannot. Initial calibration uses the reported threshold. The final section fit uses the probability of exceeding each minimum and adjusts component reach and amount.

Share one unit of weight across visits to a location. Where both views are used split the section weight equally between package readings and their derived sum. Use robust log discrepancies with scale log 2 combined with reported error, event probabilities for censored observations, and Gaussian penalties on the log multipliers with scales log 1.5 for named beds and 1 for excess. This is a composite objective conditional on the shapes. It supplies no posterior intervals or independent evidence for co-ignimbrite origin.

Use the segmented single-field volume \(X\) as a soft prior **once on the sum**. On \([X/2, 2X]\) its penalty is zero. Outside, use half the squared log distance to the nearest boundary divided by \(\log^2(1.25)\). The penalty acts on total volume, with gradients proportional to component volume shares. The data can pull the result outside the range. Report those cases explicitly. This range is a modeling choice. It has no confidence level.

- All published volume references come from the single field fitted to the same section register. The catalogue verifies the estimate and factor on regeneration.
- [Kikai–Akahoya](../../eruptions/kikai-akahoya/README.md) illustrates why scope matters. The source survey covers Unit A alone. Both current reconstructions include evidence from the distal Akahoya blanket.
- In development fits and every holdout, refit one SPS field to **training sections only**, including their bounds. Apply the common screen and the same tail law to that field. No full-catalogue volume enters the holdout. A missing reference disables the penalty. The section fit is recorded separately in `training_reference_km3`.

Compared with the [previous publication](https://github.com/siyulai21/tephra-fallout-isopachs/blob/55a87ae54dbfaaa4a94cbeec35e0421b6a03d554/comparisons/joint-volumes.csv), Mazama falls from 182.09 to 170.57 km³. Tambora rises from 110.43 to 119.05 km³. At Tambora the added constraints reduce inferred ash locally, yet the extrapolated unassigned volume rises from 75.21 to 87.67 km³ as the supported contour and thinning rate respond. The improvement in penalized fit is only 0.018. Treat that volume as especially sensitive to extrapolation.

### Final section update

Re-evaluate observed beds and section totals jointly, including undifferentiated complete logs with zero or negative initial excess. Apply a one-sided survival score to observed minima. Reserve the lower endpoints of directly resolved packages before evaluating a finite section ceiling. Update amounts and smooth directional reaches together, rebuild segmented maps and test objective, budget, volume and shape safeguards. A rejected step retains the initial fit. The production model allows **zero or one** unassigned field. [Multiple unassigned lobes](unassigned-lobes.md) remain experimental.

## Using the phase register

The [18 register attributes](../NEW_ERUPTION.md#phase-table-columns) locate vents, sites, logs (SectionID) and readings (EvidenceID). The phase download links rows to operators, fields, section roles and sources. Site and Reference carry no weights. Check Kind against ThicknessCompleteness before using bounds. SequenceScope, Phases and PhaseAttribution set membership. SectionCompleteness governs sums, bounds and residuals.

Among the 8,673 readings, 5,515 supply direct package constraints, 28 supply explicit mixtures, 108 provide ceilings and 36 provide floors. The remaining 2,986 have no package operator. They retain any defensible section role. A measured A+B+C can cap a represented A+B even without a C map. Measured A can supply a floor for inseparable A+B. Use only a guaranteed intersection for a ceiling or a mapped superset covering every interpretation for a floor. Prefer the ceiling if both apply. Use the high interval endpoint for a ceiling and the low endpoint for a floor. A minimum supplies no ceiling and an upper limit supplies no floor.

## Contour review

Review the full deposit, regional extent and vent together for every layer. The [naturalness checks](contour-naturalness.md) cover 658 displayed levels across 155 additive fields, plus 465 checks at 0.1, 0.25 and 0.5 cm. Every component loop contains the vent. At the 2% perimeter scale no individual field turns inward by 20° or more. The elongated tip of Askja D turns outward by 97.9° at 16 cm under both methods and remains above 95° on two finer grids. Kelud’s 1 cm B subtotal fails the directional check against whole sections. It passes against B measurements. The joint 1 cm contour reaches N100 and U26 in the west, clearing the flag. It still includes three thin northern sites. At N81 the estimate falls from 2.15 to 1.99 cm against 0.1–0.2 cm measured. B alone gives 1.50 cm there. Changing the unassigned footprint cannot correct that overprediction.

The [Millennium eruption](../../eruptions/b-tm/README.md) unassigned field retains one outward flag at the eastern tip of the 4 cm contour. The turn is 90.4° on the published mesh. At 433 by 720 and 577 by 960 nodes it measures 89.0° and 89.2°. Total volume changes by less than 0.12%. Keep the warning. Wider 5% chords also flag elongated tips. Among the 497 displayed and 201 additional checks on combined fields, inspect Askja D, the Millennium tip, Pinatubo at 1 cm and below and Spurr at 0.1 and 0.25 cm. Summing lobes with different axes can create shoulders. Smoothness alone cannot establish the right footprint.

## Predictive limits

Refit shapes, support, excess and calibration within four spatial folds and a separate overlapping outer-quarter split by distinct radius. Hold locations together. Compare mean absolute natural-log errors on matched measurements. Controls use training-section SPS or native package SPS before tail replacement and calibration.

| Measured target | Holdout | Scored / eligible | Previous joint | Updated joint | Native control |
|---|---|---:|---:|---:|---:|
| Section | Spatial blocks | 1,936 / 2,067 | 1.00513 | 1.00407 | 0.80575 |
| Section | Outer quarter | 672 / 672 | 1.81798 | 1.81194 | 1.04838 |
| Package | Spatial blocks | 4,376 / 5,118 | 0.85613 | 0.85595 | 0.78883 |
| Package | Outer quarter | 761 / 828 | 0.71854 | 0.71824 | 0.61677 |

The [previous model](https://github.com/siyulai21/tephra-fallout-isopachs/tree/55a87ae54dbfaaa4a94cbeec35e0421b6a03d554/src/empirical_isopach/joint_sps) fitted amounts from complete sections and excess geometry from positive differences alone. Both runs cover 44 eruptions. Without Mazama, spatial section error rises 0.0011. For 25 multiple-package cases it changes from 1.06409 to 1.06362 spatially and 1.86709 to 1.86428 distally. Evidence of general improvement is weak.

For bounds the CSV gives log distance to the permitted set, zero inside it. Spatial section error improves for intervals (1.30305 to 1.29036) and worsens for upper limits (0.11036 to 0.11915) and minima (0.38288 to 0.38325). Scores exclude unmatched rows and report coverage separately.

Fuji and Hudson reach 8.82 and 2.67 times their single-field estimates. More than 80% of each sum is extrapolated. The named subtotals for Corbetti, Upper Scoriae 1 and 2, Cape Thera and Middle Pumice fall below half their references. Use the single field for their broader targets. These checks cannot validate an unseen tail, phase attribution or a joint volume interval.

## Reproduction

Use [the current section workflow](section-evidence.md#reproduce) for the published estimates. The earlier comparison below documents the development baseline.

Run `python -m scripts.publish_phases mazama` at the repository root for the preferred phase interpretation, component integrals, spatial checks and fold scores. Omit the slug for the full catalogue. Follow the [publication commands](../../scripts/README.md#phase-layers-and-relief) to rebuild summaries and the interactive map. The research command `python -m empirical_isopach.joint_sps mazama --output results/joint-sps --validate --maps` also exports the grids. Each polar grid stores log10 cm at common radii in km and clockwise bearings from north. Use `Joint.log_total` for arbitrary points.
