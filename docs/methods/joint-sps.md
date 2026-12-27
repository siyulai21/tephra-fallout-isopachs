# Joint Steered Phase Shapes

**Development result.** Segmented exponential tails improved prediction over a single terminal slope. Both lost to native [single-field SPS](steered-single-field.md) on complete sections. Keep the publication model. The new method estimates how much mapped packages and conditional excess could contribute at each location. No physical phase identity follows from a residual.

[Results by case and law](../../comparisons/joint-sps.csv) · [Implementation](../../src/empirical_isopach/joint_sps/) · [Geometry criteria](contour-naturalness.md)

## Reproduce the comparison

With the package installed, run the following in a fresh destination. Replace `all` with a registry slug for one case. Omit `--maps` to skip array export. Omit `--validate` to skip refits.

```sh
python -m empirical_isopach.joint_sps all --output results/joint-sps --validate --maps
```

The tables report scenarios, input hashes, exclusions, each component's native integral, continued and calibrated volumes, held-out log predictions and violations, paired scores and shape tests. The optional polar grids store log10 cm, radii in km, axis scale and clockwise azimuth columns starting at north. Use `Joint.log_total` for arbitrary points. The grids sample that function at common nodes. Interpolating their logarithms after addition introduces a small integration error.

## Which deposits qualify?

The development snapshot at `a9e46673` screened all 66 registered phase tables. Twenty-six eruptions had two or more spatially supported labels. Twenty-five admitted a disjoint main comparison, with 112 named packages. One or more components may still be missing from the sequence. Nine of the 25 yielded only a named subtotal. Pollena, Spurr and La Soufrière had no eligible complete positive residuals. Six others supplied one to four positive locations. Neither condition proves a physical zero.

- Prefer directly supported, certainly attributed beds, then disjoint packages of beds. A label such as A+B can constrain their sum or supply one inseparable map. It cannot do both as independent fields. Require at least eight distinct positive or interval stations, six point rows at four or more positions with two-dimensional spread, and radial variation. Reported minima enter the SPS fit at their thresholds.
- The [Ilopango field audit](../../data/audits/Ilopango-TBJ/field-logs/README.md) gives no general crosswalk between historical T2 and modern units. Use the modern classification for the main comparison and historical nomenclature as a separate sensitivity. In both fits the other scheme still contributes section constraints. At Shikotsu the basal fall may belong to the pumice package. Run two alternatives, each with one named map plus excess. Four further single-package plus excess cases are supplemental. These six scenarios and historical Ilopango are excluded from pooled results.
- Mazama LPU is one observed package. The existing 67.5° directional partition initializes two latent lobes. Fit the shared SPS radial correction to the pooled bed and use their conditional shares only for branch support and rank selection. Score the pooled sum once. If a training split cannot support both lobes, fit the pooled bed. Neither lobe has its own independent measurements.
- Each named shape uses its own training data. The section SPS fit provides a volume reference only. Fit a preliminary set of named multipliers. Use positive discrepancies at **complete**, attribution-open sections to fit an additional SPS shape if it independently meets spatial and contour requirements. Subtract in linear cm, requiring a positive lower endpoint. Exclude lower-only, upper-only and partial stacks from residual seeding. Never encode an omitted bed or a negative difference as a measured zero. Recompute residual support for each tail law and split.

## One field per component, one integral per field

Let \(x=\sqrt{A}\) in km, where \(A\) counts every superlevel patch on the common equal-area Earth domain. At the terminal rank \((x_0,t_0)\) keep the full columns inside the contour. Outside, evaluate the native rank of the queried thickness and replace the thickness at that rank. This preserves the shape of each ranked footprint. Use the production support tiers and anchored rate \(k\) from the [terminal method](steered-single-field.md). The reference uses the standard screen. An exploratory fallback recovered 15 named maps without a long enough band. It requires a resolved bracket and uses a model secant up to one doubling inward, limited to half the remaining log relief. The join and inner areas must change by at most 5% on coarsening. Flag these as `model-slope`. Their tails have little direct evidence.

The single terminal option uses \(t=t_0\exp[-k(x-x_0)]\). The segmented alternative starts at the same rate. Segment \(j\), counting from zero, has rate \(k/2^{j/2}\) and ends at \(t_0/4^{j+1}\), or at the Earth limit. At each continuous join the slope becomes less negative. The square of the segment length doubles while thickness quarters, so distant segment volumes asymptotically halve even on an infinite plane. This prescribed sensitivity has no fitted breakpoints. It was introduced after seeing distal underprediction. It has no claim to independent validation.

For each component integrate the mapped core and \(2\times10^{-5}\int x t(x)\,dx\) outside the join in km³. The common 289 by 480 grid and 2,049 log ranks approximate the native area function. Multiplying a map by \(e^{a_j}\) multiplies its join thickness and integral by the same factor. At each site and for the whole Earth,

\[
 T_{\rm named}=\sum_{j\in N}e^{a_j}T_j,\quad
 T_{\rm joint}=T_{\rm named}+e^{a_u}U,\quad
 V_{\rm joint}=\sum_{j\in N} e^{a_j}V_j+e^{a_u}V_u .
\]

The excess term appears only where a residual field can be fitted for the eruption. Never add the single-field survey, fit a second tail to a sum or add equal-thickness contour areas. Independent four-by-four Gauss integration of transformed interpolants recovered every component volume within 0.00042%. Resampled component grids agreed within 0.04%. This checks numerical conservation only.

## Joint calibration

Hold independently fitted geometries fixed. Refit all log multipliers together, including the excess, against the original package and reduced-section constraints. The residuals select geometry once and supply no extra measurement likelihood. Complete sections constrain totals even with unknown attribution. Explicit alternatives use an equal mixture only when every interpretation is represented. Upper limits and intervals keep their endpoints. A partial stack provides a lower bound. If no residual can be fitted, an unresolved complete stack can cap the subtotal, while an unresolved partial stack cannot. A resolved phase minimum still contributes at its reported threshold.

Share one unit of weight across visits to a location. Where both views are used split the section weight equally between package readings and their derived sum. Use robust log discrepancies with scale log 2 combined with reported error, event probabilities for censored observations, and Gaussian penalties on the log multipliers with scales log 1.5 for named beds and 1 for excess. This is a composite objective conditional on the shapes. It supplies no posterior intervals or independent evidence for co-ignimbrite origin.

Compare free calibration against a soft volume prior. Refit single-field SPS on the reduced training sections with terminal volume \(X\). The reference can differ from the published survey because of input aggregation and resolution. Use zero penalty on \([X/3,3X]\), otherwise half the squared log distance to the nearest bound divided by \(\log^2(1.25)\). Missing references disable the penalty. Outside estimates are retained and flagged. The prior conveys no dispersal geometry and cannot force agreement.

## Using the phase register

The [register](../NEW_ERUPTION.md#phase-table-columns) supplies 18 attributes. Coordinates and the vent set the spatial design. EvidenceID and SectionID link individual readings to physical logs. The output `evidence.csv` records each row’s path through the fit. Use its phase-file hash and row number to recover Site and Reference for source review. These strings carry no reliability weights. Kind must agree with ThicknessCompleteness before reading Thickness, Limit_cm or both range endpoints. SequenceScope, Phases and PhaseAttribution determine membership. SectionCompleteness independently controls which stacks can be summed, bounded or used for a residual.

Across 6,823 readings in the 25 main cases, 4,718 directly constrained packages and 28 supplied explicit mixtures. A follow-up used 87 ceilings and 25 floors from incomplete membership. For instance, a measured A+B+C caps the represented A+B even without a C map. Measured A supplies a floor for inseparable A+B. For alternatives, use only a guaranteed intersection for a cap or a mapped superset covering every interpretation for a floor. Prefer the cap if both apply. Use the high interval endpoint for a cap, the low endpoint for a floor, and no cap from a minimum or floor from an upper limit. Each reading gets at most one package operator.

The other 1,965 readings retain section-level roles where informative. A partial section may affect only the single-field reference if the missing component has no map. A partial section with no finite lower bound supplies no whole-section constraint. Before the Pelée addition, the added package bounds increased block section error slightly from 1.127 to 1.131. Their value is the stratigraphic information they preserve. They do not validate the tail law.

## Development evidence

Four recursive spatial blocks keep co-located records together. Separately withhold the outer quarter by unique radius. Repeat the whole procedure including eligibility, reference and residual fitting on a 161 by 240 mesh. The designs overlap and have no separation buffer. Scores below are row-weighted mean absolute natural-log errors on matched measured rows. Bounds and ranges use distance to their admissible set separately. The native package control uses unscaled SPS shapes. The section control uses native single-field SPS trained on the same reduced sections.

| Held-out target | Matched / eligible | Native control | Terminal joint | Segmented joint |
|---|---:|---:|---:|---:|
| Spatial blocks, section | 1,067 / 1,128 | 0.910 | 1.865 | 1.130 |
| Spatial blocks, package | 3,658 / 4,301 | 0.818 | 1.135 | 0.893 |
| Outer quarter, section | 436 / 436 | 1.012 | 4.822 | 2.113 |
| Outer quarter, package | 603 / 668 | 0.648 | 0.996 | 0.790 |

A missing prediction is a coverage failure. Five of 125 training sets retained only one named package and five retained none. Restricting to the 115 fits with at least two packages gave segmented section errors of 1.023 on 989 block rows and 1.568 on 400 distal rows. Single-field SPS scored 0.893 and 1.002 there. Loss of a mapped owner explains only part of the deficit. The fitted residual can absorb unmodeled beds, spatial bias, reworking and survey selection. Eleven segmented fits assigned most of their integral to it. Tambora allocated 110.4 of 112.9 km³ to excess, with 75% of the excess volume beyond its anchor.

**Visual review.** Inspect full extent, regional and vent frames, including the individual components, their sum and the survey. Test 0.1 and 0.25 cm and doubling levels from 0.5 cm for diagnostics. All 1,101 segmented component contours were single loops enclosing the vent. No component had a 20° inward or 90° outward event on the 2% perimeter test. Nineteen outward events appeared at 5%. The terminal comparison had one 2% outward event on the Millennium excess at 4 cm. Smoothness does not establish support. The segmented sums showed 23 inward events across Laacher See, Pinatubo and Spurr. Spurr combines distinct northern and eastern lobes. The Pinatubo pinch where westward excess meets a compact subtotal needs review.

**Hold publication.** Fuji reached 9.63 times the reference under segmentation and 6.92 times with the single slope. C and H alone contributed 0.79 km³, each with over 96% beyond a single-bracket join. Excess contributed only 0.068 km³. Laacher See reached 3.57 times the reference with an expansive MLST package. Revisit support for the named tails as well as residual geometry before promoting either law.
