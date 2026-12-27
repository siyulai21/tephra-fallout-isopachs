# Joint Steered Phase Shapes

[Explore Mazama](https://siyulai21.github.io/tephra-fallout-isopachs/#mazama/Joint) · [Component and summed volumes](../../comparisons/joint-volumes.csv) · [Matched errors and coverage](../../comparisons/joint-scores.csv) · [Implementation](../../src/empirical_isopach/joint_sps/)

Use **Single field** for the catalogue’s main estimate of the named target. Use **Joint phases** to explore which beds could contribute to it. Both use [Steered Phase Shapes](steered-single-field.md). Each phase gets its own geometry from its own evidence. Joint calibration adjusts the amounts. A sum can depart from the single field because the evidence, spatial constraints and extrapolations differ.

An [experimental comparison](named-reach.md) also tests whether intact sections can constrain the spatial reach of named packages.

## Reading the map

The catalogue offers 44 joint views. One independently mappable package distinct from `cumulative_all` or undifferentiated thickness is sufficient. At [Laacher See](../../data/audits/Laacher-See/second-review/cores.md#edition-and-phase-coverage), for example, only ULST is mappable by itself. Whole sections constrain the additional ash.

The 8,673 readings support 132 named packages. The 222 layers include 133 named fields (two lobes for Mazama lower pumice), their pooled lower pumice map, 22 unassigned fields, 22 named subtotals and 44 joint maps. For 22 eruptions the joint map shows only the named sum. A single package and its subtotal have the same field with different evidence overlays. Count each component once and keep the single field separate.

Choose **Layer evidence** to see the associated constraints. On a summed map, a marker can represent a whole section or a lower bound from a partial stack. On **Unassigned**, colour shows the original section thickness or bound. A ring identifies a complete log that contributed no initial positive discrepancy. Click a site to compare observed and fitted thicknesses. Choose **All reported beds** for original readings, limits, ranges, attribution, completeness and sources. A cross marks mixed observations. Keep the extent fixed to compare geometry. The [interpretations](../../eruptions/phase-interpretations.json) identify plausible sources of unresolved thickness in each case.

For example, [Tambora](https://siyulai21.github.io/tephra-fallout-isopachs/#tambora/Unassigned) has a large residual beyond the mapped early falls. Co-ignimbrite ash and missing eruptive units could contribute. Sampling, preservation, correlations and imperfect extrapolation can produce a similar signal. A discrepancy alone cannot identify a physical phase or its volume.

## Which deposits qualify?

- Prefer certainly attributed beds with direct support, then disjoint groups of beds (packages). A label such as A+B can constrain their sum or supply one inseparable map. It cannot do both as independent fields. Require at least eight distinct positive or interval stations, six point rows at four or more positions with two-dimensional spread, and radial variation. Reported minima enter the SPS fit at their thresholds.
- The [Ilopango field audit](../../data/audits/Ilopango-TBJ/field-logs/README.md) gives no general crosswalk between historical T2 and modern units. The atlas uses the modern classification. Historical logs still contribute section constraints. At Shikotsu the basal fall may belong to the pumice package. Map the pumice package without a second basal map.
- Mazama LPU is one observed package. The existing 67.5° directional partition initializes two latent lobes. Fit the shared SPS radial correction to the pooled bed and use their conditional shares only for branch support and rank selection. Score the pooled sum once. If a training split cannot support both lobes, fit the pooled bed. Neither lobe has its own independent measurements.
- Each named shape uses its own training data. The single field can inform the volume of the sum. Its geometry never steers the components. Fit a preliminary set of named multipliers. Use positive discrepancies at **complete**, attribution-open sections to fit an additional SPS shape if it independently meets spatial and contour requirements. Subtract in linear cm, requiring a positive lower endpoint. Exclude lower-only, upper-only and partial stacks from residual seeding. Never encode an omitted bed or a negative difference as a measured zero. Recompute residual support for each tail law and split.

## How complete sections constrain the footprint

The primary joint fit uses **all complete sections** to refine the geometry of a supported unassigned field. Positive differences still determine whether that field can be fitted. Across 22 such eruptions, 1,747 complete logs supply positive differences for the initial map. The other 471 logs include 243 measurements, 29 intervals and 199 upper limits. They can constrain the reach even where subtraction would give a negative result.

For example, suppose the named beds predict 14 cm at a complete 10 cm section. Any nonnegative addition increases the overprediction. That discrepancy favours a smaller unassigned contribution there. Recalibration can also lower the named amounts. Keep the 10 cm observation and report any remaining error. No measurement of zero or negative ash is created. Partial stacks can supply floors during calibration but cannot set an upper bound on the whole sequence or steer this adjustment. Among 156 complete logs where the preliminary named fit exceeds the upper endpoint, the new fit reduces unassigned ash at 91, keeps it unchanged at 40 and increases it at 25. The field shares information across locations.

1. Start at the calibrated sum. Hold the named fields fixed during a single [geometry step](../../src/empirical_isopach/joint_sps/section_geometry.py). Evaluate the original events on the **sum** in log thickness. For a fully allocated stack, only a finite ceiling can push the excess down in this step. Such a log cannot demand a new component because the named fields fall short. Use the high end of an allocated interval. Keep both endpoints for unresolved intervals and the lower side alone for unresolved minima. Share weight across co-located complete visits and halve it when a package constraint shares the log.
2. Positive differences already shaped the starting field. For those logs centre each loss as \(L(\mu)-L(\mu_0)-L'(\mu_0)(\mu-\mu_0)\), where \(\mu_0\) is the starting log total. This resists departures without a second initial pull. The other complete logs contribute their ordinary losses. A temporary log amplitude absorbs common changes in scale.
3. Let \(r\) and \(\theta\) denote the component grid radius and bearing, and \(R\) its outer radius. Evaluate the old field at \(r'=r e^s/[1+(r/R)(e^s-1)]\), where \(s=b\tanh(h/b)\), \(b=\log 2\). Use the basis \((1,\sin\theta,\cos\theta,\sin 2\theta,\cos 2\theta)\) with coefficients \(\beta\) scaled by (0.20, 0.20, 0.20, 0.10, 0.10). Apply unit Gaussian penalties to the coefficients and temporary amplitude. This fixes the vent and outer rim, preserves radial order and allows broad changes in reach.
4. Discard the temporary amplitude, resample the native grid, recompute support and the segmented tail, then recalibrate **all** amounts on the original observations. Accept only a supported result that lowers the original objective after charging \(\|\beta\|^2/2\). Compare each fit with its own starting amplitudes and volume prior. The volume table records `updated` (14), `retained` (five proposals failed the cost check) or `stationary` (three with no new pressure). Losing the supported join would also retain the initial fit.

A preliminary direct refit let the same positive discrepancies steer geometry twice. At Taupō all complete logs already seeded the field, yet the joint volume rose from 42.59 to 57.93 km³. Centring leaves it at 42.59. This correction was developed after seeing that behaviour. The tests below measure development performance.

## One field per component, one integral per field

Let \(x=\sqrt{A}\) in km, where \(A\) counts every superlevel patch on the common equal-area Earth domain. At the terminal rank \((x_0,t_0)\) keep the full columns inside the contour. Outside, evaluate the native rank of the queried thickness and replace the thickness at that rank. This preserves the shape of each ranked footprint. Use the production support tiers and anchored rate \(k\) from the [segmented method](steered-single-field.md). Use the [same extension](steered-single-field.md#follow-the-evidence-beyond-the-initial-band) separately on the sections, each named field and the conditional excess, before fitting the final multipliers. Extend only from a qualifying 25% or 10% band, one quarter-octave at a time. Each additional level needs at least 5% of its perimeter within that field’s station hull, three distinct locations on each side, nested areas and a resolved contour away from the Earth rim. A reported minimum cannot establish a thinner bed. Stop at the first failure. Conditional branch shares and positive residuals are derived constraints. They do not establish new field observations.

The sparse tiers keep their original rules. Where the band is too short, an exploratory fallback can use the model slope. It requires a resolved bracket and uses a model secant up to one doubling inward, limited to half the remaining log relief. The join and inner areas must change by at most 5% on coarsening. Flag these as `model-slope`. Their tails have little direct evidence.

All published primary estimates use the same segmented exponential. Use the same support extension for the internal section reference as for the published single field. The surveys may cover different deposits. Segment \(j\), counting from zero, has rate \(k/2^{j/2}\) and ends at \(t_0/4^{j+1}\), or at the Earth limit. At each continuous join the slope becomes less negative. The square of the segment length doubles while thickness quarters, so distant segment volumes asymptotically halve even on an infinite plane. This continuation has no fitted breakpoints. It was introduced after seeing distal underprediction. It has no claim to independent validation.

For each component integrate the mapped core and \(2\times10^{-5}\int x t(x)\,dx\) outside the join in km³. The common 289 by 480 grid and 2,049 log ranks approximate the native area function. Multiplying a map by \(e^{a_j}\) multiplies its join thickness and integral by the same factor. At each site and for the whole Earth,

\[
 T_{\rm named}=\sum_{j\in N}e^{a_j}T_j,\quad
 T_{\rm joint}=T_{\rm named}+e^{a_u}U,\quad
 V_{\rm joint}=\sum_{j\in N} e^{a_j}V_j+e^{a_u}V_u .
\]

The excess term appears only where a residual field can be fitted for the eruption. Never add the single-field survey, fit a second tail to a sum or add equal-thickness contour areas. Independent four-by-four Gauss integration of transformed interpolants recovered every component volume within 0.00042%. This checks numerical conservation only.

## Joint calibration

Hold geometries fixed within each calibration. Refit all log multipliers together, including the excess, against the original package and reduced-section constraints. Initial differences supply no extra measurement likelihood. Complete sections constrain totals even with unknown attribution. Explicit alternatives use an equal mixture only when every interpretation is represented. Upper limits and intervals keep their endpoints. A partial stack provides a lower bound. If no residual can be fitted, an unresolved complete stack can cap the subtotal, while an unresolved partial stack cannot. A resolved phase minimum still contributes at its reported threshold.

Share one unit of weight across visits to a location. Where both views are used split the section weight equally between package readings and their derived sum. Use robust log discrepancies with scale log 2 combined with reported error, event probabilities for censored observations, and Gaussian penalties on the log multipliers with scales log 1.5 for named beds and 1 for excess. This is a composite objective conditional on the shapes. It supplies no posterior intervals or independent evidence for co-ignimbrite origin.

Use the segmented single-field volume \(X\) as a soft prior **once on the sum**. On \([X/2, 2X]\) its penalty is zero. Outside, use half the squared log distance to the nearest boundary divided by \(\log^2(1.25)\). The penalty acts on total volume, with gradients proportional to component volume shares. The data can pull the result outside the range. Report those cases explicitly. This range is a modeling choice. It has no confidence level.

- For 43 publications use the segmented estimate in the primary single-field packet. The catalogue checks the actual value and factor on regeneration. The volume table gives \(X\) in `prior_km3` and its source in `prior_source`.
- [Kikai–Akahoya](../../eruptions/kikai-akahoya/README.md) has a primary survey of Unit A alone (5.11 km³). The joint reconstruction also includes the distal Akahoya blanket. Use a single SPS field fitted to the full section register (106.93 km³) to compare that wider sequence. Constraining the whole blanket to the Plinian unit would confuse two different targets.
- In development fits and every holdout, refit one SPS field to **training sections only**, including their bounds. Apply the common screen and the same tail law to that field. No full-catalogue volume enters the holdout. A missing reference disables the penalty. The section fit is recorded separately in `training_reference_km3`.

Compared with the [previous publication](https://github.com/siyulai21/tephra-fallout-isopachs/blob/55a87ae54dbfaaa4a94cbeec35e0421b6a03d554/comparisons/joint-volumes.csv), Mazama falls from 182.09 to 170.57 km³. Tambora rises from 110.43 to 119.05 km³. At Tambora the added constraints reduce inferred ash locally, yet the extrapolated unassigned volume rises from 75.21 to 87.67 km³ as the supported contour and thinning rate respond. The improvement in penalized fit is only 0.018. Treat that volume as especially sensitive to extrapolation.

## Using the phase register

The [register](../NEW_ERUPTION.md#phase-table-columns) supplies 18 attributes. Coordinates and the vent set the spatial design. EvidenceID and SectionID link individual readings to physical logs. The atlas download preserves each source row with its package operator, contributing fields and section role. Use its phase-file hash and row number to recover Site and Reference for source review. These strings carry no reliability weights. Kind must agree with ThicknessCompleteness before reading Thickness, Limit_cm or both range endpoints. SequenceScope, Phases and PhaseAttribution determine membership. SectionCompleteness independently controls which stacks can be summed, bounded or used for a residual.

Among the 8,673 readings, 5,515 supply direct package constraints, 28 supply explicit mixtures, 108 provide ceilings and 36 provide floors. The remaining 2,986 have no package operator. They retain any defensible section role. A measured A+B+C can cap a represented A+B even without a C map. Measured A can supply a floor for inseparable A+B. Use only a guaranteed intersection for a ceiling or a mapped superset covering every interpretation for a floor. Prefer the ceiling if both apply. Use the high interval endpoint for a ceiling and the low endpoint for a floor. A minimum supplies no ceiling and an upper limit supplies no floor.

## Contour review

Review the full deposit, regional extent and vent together for every layer. The [naturalness checks](contour-naturalness.md) cover 658 displayed levels across 155 additive fields, plus 465 checks at 0.1, 0.25 and 0.5 cm. Every component loop contains the vent. At the 2% perimeter scale no individual field turns inward by 20° or more. The elongated tip of Askja D turns outward by 97.9° at 16 cm under both methods and remains above 95° on two finer grids. Kelud’s 1 cm B subtotal fails the directional check against whole sections. It passes against B measurements. The joint 1 cm contour reaches N100 and U26 in the west, clearing the flag. It still includes three thin northern sites. At N81 the estimate falls from 2.15 to 1.99 cm against 0.1–0.2 cm measured. B alone gives 1.50 cm there. Changing the unassigned footprint cannot correct that overprediction.

The [Millennium eruption](../../eruptions/b-tm/README.md) unassigned field retains one outward flag at the eastern tip of the 4 cm contour. The turn is 90.4° on the published mesh. At 433 by 720 and 577 by 960 nodes it measures 89.0° and 89.2°. Total volume changes by less than 0.12%. Keep the warning. Wider 5% chords also flag elongated tips. Among the 497 displayed and 201 additional checks on combined fields, inspect Askja D, the Millennium tip, Pinatubo at 1 cm and below and Spurr at 0.1 and 0.25 cm. Summing lobes with different axes can create shoulders. Smoothness alone cannot establish the right footprint.

## Predictive limits

These are development checks using four spatial blocks and a separate outer quarter of distinct radii. All readings at one location move together. The outer design overlaps the block design. Repeat shape fitting, support selection, residual inference and calibration within each training fold. Compare mean absolute natural-log errors on the same measured rows. The section control is single-field SPS refitted to the training sections. The package control uses its native SPS geometry before tail replacement or calibration.

| Measured target | Holdout | Scored / eligible | Previous joint | Updated joint | Native control |
|---|---|---:|---:|---:|---:|
| Section | Spatial blocks | 1,936 / 2,067 | 1.00513 | 1.00407 | 0.80575 |
| Section | Outer quarter | 672 / 672 | 1.81798 | 1.81194 | 1.04838 |
| Package | Spatial blocks | 4,376 / 5,118 | 0.85613 | 0.85595 | 0.78883 |
| Package | Outer quarter | 761 / 828 | 0.71854 | 0.71824 | 0.61677 |

The [previous model](https://github.com/siyulai21/tephra-fallout-isopachs/tree/55a87ae54dbfaaa4a94cbeec35e0421b6a03d554/src/empirical_isopach/joint_sps) used complete sections for amounts but fitted excess geometry only from positive differences. Both methods were run on the same 44 cases, including 18 newly published under the one-package rule. Without Mazama, spatial section error increases by 0.0011. For the original 25 cases with multiple packages, measured section error changes from 1.06409 to 1.06362 spatially and 1.86709 to 1.86428 distally. These differences offer little evidence of a general gain.

For bounds the CSV gives log distance to the permitted set, zero inside it. Spatial section error improves for intervals (1.30305 to 1.29036) and worsens for upper limits (0.11036 to 0.11915) and minima (0.38288 to 0.38325). Scores exclude unmatched rows and report coverage separately.

Fuji and Hudson reach 8.82 and 2.67 times their single-field estimates. More than 80% of each sum is extrapolated. The named subtotals for Corbetti, Upper Scoriae 1 and 2, Cape Thera and Middle Pumice fall below half their references. Use the single field for their broader targets. These checks cannot validate an unseen tail, phase attribution or a joint volume interval.

## Reproduction

Run `python -m scripts.publish_phases mazama` at the repository root for the preferred phase interpretation, component integrals, spatial checks and fold scores. Omit the slug for the full catalogue. Follow the [publication commands](../../scripts/README.md#phase-layers-and-relief) to rebuild summaries and the interactive map. The research command `python -m empirical_isopach.joint_sps mazama --output results/joint-sps --validate --maps` also exports the grids. Each polar grid stores log10 cm at common radii in km and clockwise bearings from north. Use `Joint.log_total` for arbitrary points.
