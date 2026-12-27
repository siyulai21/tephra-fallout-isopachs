# Joint Steered Phase Shapes

[Explore Mazama](https://siyulai21.github.io/tephra-fallout-isopachs/#mazama/Joint) · [Component and summed volumes](../../comparisons/joint-volumes.csv) · [Matched errors and coverage](../../comparisons/joint-scores.csv) · [Implementation](../../src/empirical_isopach/joint_sps/)

Use **Single field** for the catalogue’s main estimate of the named target. Use **Joint phases** to explore which beds could contribute to it. Both use [Steered Phase Shapes](steered-single-field.md). Each phase gets its own geometry from its own evidence. Joint calibration adjusts the amounts. A sum can depart from the single field because the evidence, spatial constraints and extrapolations differ.

## Reading the map

The first release covers 26 eruptions, 115 named packages and 7,151 source readings. The 177 available layers include individual fields, pooled Mazama lower pumice, named subtotals and, for 17 eruptions, inferred excess and a sum including it. The other nine have a subtotal only. This leaves open how much additional ash is present. Never add a subtotal to a constituent or add the single field to the joint fit.

Choose **Layer evidence** to see the associated constraints. A marker on a summed map can represent a whole section or a lower bound from a partial stack. A hollow circle on an excess map shows a positive initial discrepancy. Choose **All reported beds** and select any site to recover the original measurements, limits, ranges, attribution, completeness and source. A cross marks mixed observations. Colour indicates a thickness bracket. Keep the extent fixed to compare geometry. The [interpretations](../../eruptions/phase-interpretations.json) identify plausible sources of unresolved thickness in each case.

For example, [Tambora](https://siyulai21.github.io/tephra-fallout-isopachs/#tambora/Unassigned) has a large residual beyond the mapped early falls. Co-ignimbrite ash and missing eruptive units could contribute. Sampling, preservation, correlations and imperfect extrapolation can produce a similar signal. A discrepancy alone cannot identify a physical phase or its volume.

## Which deposits qualify?

- Prefer certainly attributed beds with direct support, then disjoint groups of beds (packages). A label such as A+B can constrain their sum or supply one inseparable map. It cannot do both as independent fields. Require at least eight distinct positive or interval stations, six point rows at four or more positions with two-dimensional spread, and radial variation. Reported minima enter the SPS fit at their thresholds.
- The [Ilopango field audit](../../data/audits/Ilopango-TBJ/field-logs/README.md) gives no general crosswalk between historical T2 and modern units. The atlas uses the modern classification. Historical logs still contribute section constraints. At Shikotsu the basal fall may belong to the pumice package. Neither definition leaves two disjoint packages so neither appears as a joint publication.
- Mazama LPU is one observed package. The existing 67.5° directional partition initializes two latent lobes. Fit the shared SPS radial correction to the pooled bed and use their conditional shares only for branch support and rank selection. Score the pooled sum once. If a training split cannot support both lobes, fit the pooled bed. Neither lobe has its own independent measurements.
- Each named shape uses its own training data. The section SPS fit provides a volume reference only. Fit a preliminary set of named multipliers. Use positive discrepancies at **complete**, attribution-open sections to fit an additional SPS shape if it independently meets spatial and contour requirements. Subtract in linear cm, requiring a positive lower endpoint. Exclude lower-only, upper-only and partial stacks from residual seeding. Never encode an omitted bed or a negative difference as a measured zero. Recompute residual support for each tail law and split.

## One field per component, one integral per field

Let \(x=\sqrt{A}\) in km, where \(A\) counts every superlevel patch on the common equal-area Earth domain. At the terminal rank \((x_0,t_0)\) keep the full columns inside the contour. Outside, evaluate the native rank of the queried thickness and replace the thickness at that rank. This preserves the shape of each ranked footprint. Use the production support tiers and anchored rate \(k\) from the [segmented method](steered-single-field.md). The reference uses the standard screen. An exploratory fallback recovered 15 named maps without a long enough band. It requires a resolved bracket and uses a model secant up to one doubling inward, limited to half the remaining log relief. The join and inner areas must change by at most 5% on coarsening. Flag these as `model-slope`. Their tails have little direct evidence.

All published primary estimates use the same segmented exponential. The [single-field extension](steered-single-field.md#follow-the-evidence-beyond-the-initial-band) was evaluated on whole surveys. Keep the original band selection here for named components, residuals and the internal section reference. That reference can therefore differ from the single-field map in the atlas. Segment \(j\), counting from zero, has rate \(k/2^{j/2}\) and ends at \(t_0/4^{j+1}\), or at the Earth limit. At each continuous join the slope becomes less negative. The square of the segment length doubles while thickness quarters, so distant segment volumes asymptotically halve even on an infinite plane. This continuation has no fitted breakpoints. It was introduced after seeing distal underprediction. It has no claim to independent validation.

For each component integrate the mapped core and \(2\times10^{-5}\int x t(x)\,dx\) outside the join in km³. The common 289 by 480 grid and 2,049 log ranks approximate the native area function. Multiplying a map by \(e^{a_j}\) multiplies its join thickness and integral by the same factor. At each site and for the whole Earth,

\[
 T_{\rm named}=\sum_{j\in N}e^{a_j}T_j,\quad
 T_{\rm joint}=T_{\rm named}+e^{a_u}U,\quad
 V_{\rm joint}=\sum_{j\in N} e^{a_j}V_j+e^{a_u}V_u .
\]

The excess term appears only where a residual field can be fitted for the eruption. Never add the single-field survey, fit a second tail to a sum or add equal-thickness contour areas. Independent four-by-four Gauss integration of transformed interpolants recovered every component volume within 0.00042%. This checks numerical conservation only.

## Joint calibration

Hold independently fitted geometries fixed. Refit all log multipliers together, including the excess, against the original package and reduced-section constraints. The residuals select geometry once and supply no extra measurement likelihood. Complete sections constrain totals even with unknown attribution. Explicit alternatives use an equal mixture only when every interpretation is represented. Upper limits and intervals keep their endpoints. A partial stack provides a lower bound. If no residual can be fitted, an unresolved complete stack can cap the subtotal, while an unresolved partial stack cannot. A resolved phase minimum still contributes at its reported threshold.

Share one unit of weight across visits to a location. Where both views are used split the section weight equally between package readings and their derived sum. Use robust log discrepancies with scale log 2 combined with reported error, event probabilities for censored observations, and Gaussian penalties on the log multipliers with scales log 1.5 for named beds and 1 for excess. This is a composite objective conditional on the shapes. It supplies no posterior intervals or independent evidence for co-ignimbrite origin.

Compare free calibration against a soft volume prior. Refit single-field SPS on the reduced training sections with segmented volume \(X\). The reference can differ from the published survey because of input aggregation and resolution. Use zero penalty on \([X/3,3X]\), otherwise half the squared log distance to the nearest bound divided by \(\log^2(1.25)\). Missing references disable the penalty. Outside estimates are retained and flagged. The prior conveys no dispersal geometry and cannot force agreement.

## Using the phase register

The [register](../NEW_ERUPTION.md#phase-table-columns) supplies 18 attributes. Coordinates and the vent set the spatial design. EvidenceID and SectionID link individual readings to physical logs. The atlas download preserves each source row with its package operator, contributing fields and section role. Use its phase-file hash and row number to recover Site and Reference for source review. These strings carry no reliability weights. Kind must agree with ThicknessCompleteness before reading Thickness, Limit_cm or both range endpoints. SequenceScope, Phases and PhaseAttribution determine membership. SectionCompleteness independently controls which stacks can be summed, bounded or used for a residual.

Among the 7,151 readings, 4,784 supply direct package constraints, 28 supply explicit mixtures, 101 provide ceilings and 25 provide floors. The remaining 2,213 have no package operator. They retain any defensible section role. A measured A+B+C can cap a represented A+B even without a C map. Measured A can supply a floor for inseparable A+B. Use only a guaranteed intersection for a ceiling or a mapped superset covering every interpretation for a floor. Prefer the ceiling if both apply. Use the high interval endpoint for a ceiling and the low endpoint for a floor. A minimum supplies no ceiling and an upper limit supplies no floor.

## Contour review

The [naturalness checks](contour-naturalness.md) resolve 550 displayed levels across the 133 additive components, plus 399 checks at 0.1, 0.25 and 0.5 cm. At the 2% chord scale, no component crosses the 45° inward or 90° outward bend thresholds. Summation can produce shoulders where lobes meet. The displayed joint totals for Laacher See and Pinatubo have seven inward and one outward flag between them. The thin-level test also flags Spurr. Inspect the components and sampling gaps at several scales before interpreting a bulge. Smoothness alone cannot establish the right footprint.

## Predictive limits

These are development checks using four spatial blocks and a separate outer quarter of distinct radii. All readings at one location move together. The outer design overlaps the block design. Repeat shape fitting, support selection, residual inference and calibration within each training fold. Compare mean absolute natural-log errors on the same measured rows. The section control is single-field SPS refitted to the training sections. The package control uses its native SPS geometry before tail replacement or calibration.

| Measured target | Holdout | Scored / eligible | Joint SPS | Control |
|---|---|---:|---:|---:|
| Section | Spatial blocks | 1,256 / 1,317 | 1.071 | 0.874 |
| Section | Outer quarter | 470 / 470 | 2.032 | 1.005 |
| Package | Spatial blocks | 3,725 / 4,371 | 0.886 | 0.808 |
| Package | Outer quarter | 603 / 668 | 0.789 | 0.648 |

The joint fits have greater error, especially at distal sections. Some folds lack a supported map for the withheld package. The paired scores exclude those rows and report coverage separately. For bounds, the CSV gives log distance to the permitted set, with zero inside it. The joint volumes for Fuji 1707 and Laacher See exceed three times their training reference despite the penalty. Interpret both with particular caution. None of these checks validates an unseen tail, independent phase attribution or a joint volume interval.

## Reproduction

Run `python -m scripts.publish_phases mazama` at the repository root for the preferred phase interpretation, component integrals, spatial checks and fold scores. Omit the slug for the full catalogue. Follow the [publication commands](../../scripts/README.md#phase-layers-and-relief) to rebuild summaries and the interactive map. The research command `python -m empirical_isopach.joint_sps mazama --output results/joint-sps --validate --maps` also exports the grids. Each polar grid stores log10 cm at common radii in km and clockwise bearings from north. Use `Joint.log_total` for arbitrary points.
