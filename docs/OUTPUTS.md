# Eruption maps and volumes

The **[primary single-field model](methods/steered-single-field.md)** is `steered-phase-shapes`. The second candidate is `angular-reach+regional-flanks`. The [current section workflow](methods/section-evidence.md) uses the phase register. Separate signed survey files preserve the original targets. The [gap-thinning catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6d05b152351c63cff0a05683373be0679166427b/eruptions/README.md) retains the previous grids, forecasts and reviews. The [earlier transport-trend catalogue](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a71ab54b599844c1388d1bc14d871aee49bb6807/eruptions/README.md) links its own case files. For the earlier volume tables and survey extents, see the [Wrapped reconstructions](methods/model-retirement.md#reproduce-or-retrieve-an-older-result).

The eruption catalogue, case pages and figures use the registered full eruption name and age. Each case and figure identifies the mapped fallout unit or phases. The case page links the age reference, observations, field audit, geographic predictions and volume calculations. [Eruption catalogue](../eruptions/README.md)

In the [volume and validation table](../comparisons/principal-volumes.csv) and each case CSV, `mapped_fallout` gives the target of the **source survey**. A whole-Earth integral of one layer still represents just that layer. `source_audit_pending` is true when the registry has no accepted audit for the fitting table. A false value says that an audit is registered. Check its evidence for incomplete sections, uncertain correlations and alternative readings.

## Read the map and its volume

The signed source survey records proximal, intermediate and full-deposit windows in `deposit.json`. All three share the same doubling levels in centimetres. The outermost level is the thickest power of two enclosing at least 90% of modeled observation records, with a 0.5 cm minimum. When coverage falls short at 0.5 cm, the map gives the count at that floor. The innermost level is the thickest doubling level whose connected median footprint contains both the vent coordinate and at least one modeled observation.

Check the [visual and geological assessment](../eruptions/README.md) alongside geographic prediction. A high fraction of sites inside the outer line measures survey enclosure. It says little about which direction the thick beds follow. Each case now reports the widest station-free angular sector and its share of the segmented survey volume. The volume tables include `gap_start_deg`, `gap_width_deg`, `gap_km3` and `gap_volume_fraction`. Bearings run clockwise from north. Compare the share with the angle divided by 360° under circular symmetry. The rest of the map can also contain severe extrapolation, including between groups along a sampled bearing.

For the **whole sequence** read `principal_volume_km3`, `section_join_cm` and `section_tail_km3`. The latter is included in the first. Use `section_sha256` to identify the register. The optional `joint_km3` is the separate sum of mapped components. The atlas list, volume sort and vent captions use the volume of the opening layer (`opening_view`). Read `joint_scope`, `sparse_beds` and `unresolved_correlations` to see which beds share one field, which lack a spatial estimate and which names could overlap.

The **signed survey** estimate is `survey_volume_km3`. For SPS, [extend the initial band](methods/steered-single-field.md#follow-the-evidence-beyond-the-initial-band) only through consecutive resolved ranks with at least 5% perimeter coverage and three distinct stations on each side. A reported minimum alone cannot establish the thin side of an added rank. The survey volume includes `mapped_core_km3` within the supported contour at `terminal_cm` plus `tail_km3` from the anchored segmented exponential. The `one_octave_km3` diagnostic uses a single slope over a shorter fitting window. It changes both window and continuation. The display floor and inner vent rule do not constrain the volume anchor. See [support tiers and equations](methods/steered-single-field.md#anchored-segmented-exponential).

In [joint SPS](methods/joint-sps.md), add thicknesses at shared locations and sum their segmented integrals. In the [joint table](../comparisons/joint-volumes.csv), `layer_label` identifies the map. Sum only rows with `additive=True`. A [conditional pool](methods/known-beds.md) has a model-based join without an independently supported thin side. If an excess map already carries sparse beds, those beds contribute through that field alone. Local constraints without a map have no volume estimate.

The [interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/) shows one volume per selection. On a pool, **Layer evidence** shows the combined bounds from sparse beds at each log. On an excess map, squares show the inferred positive differences used to initialize the footprint. Choose **Section totals and bounds** for all the complete sections constraining excess, including those with no initial positive difference. **All reported beds** shows individual readings. Select a marker to inspect its source log, the fitted contributions and any recorded local shortfall.

Survey diagnostics in the primary table record steering, the narrow crest and reliance on reported minima for map support. The flags describe fitted features. Sparse training folds that require radial prediction remain in the score and count separately under `*_radial_folds`. Regional Reach retains its own diagnostics for gap and flank thinning when run as a comparator.

The [directional integral](../src/empirical_isopach/visualization/deposit_integrals.py) splits the periodic grid at the bounding bearings and uses Gauss–Legendre quadrature in radius and angle for the segmented surface. For an untransformed grid the angular integral is analytic. It includes all radial distances and thin tails. A vent location supplies no bearing. Exact ties use the lowest start azimuth. With no off-vent locations the directional estimate is unavailable.

**Read every level.** On the full grid, compare the longest radius with the directions of the thickest beds and the relief in all three frames. A tied maximum has no single bearing. A dash in the missed counts means no qualifying measurements or minima. The other two columns count thinner measurements enclosed by the line and incompatible upper limits or intervals. A range crossing the threshold supports either side. These are in-sample comparisons, separate from held-out prediction. The [review criteria](ADDING_METHOD.md#visual-and-geological-review-of-isopachs) give both judgments equal authority.

Read the numbers on the isopachs as centimetres. Each panel tries every visible contour component. A number follows the line where the digits and their halo fit between observation symbols, the vent, other contours, other labels and the panel border. A crowded contour can be easier to read in the next closer view.

`deposit.json` records both contour limits, the observation count at the outer level, the observations in the innermost vent-connected footprint, all three frames and their visible levels, DEM resolution and the median-map volume. Each view also records the thickness, map coordinates and angle of every printed label in `contour_labels`. For SPS the outer lines reproduce the segmented areas while following native SPS geometry. The `segmented_map` entry records the spatial integral and the largest relative area discrepancy at the extrapolated doubling levels. Areas include all patches and exclude holes. Read `support.json` for the direction, conflicts, topology and [turns](ADDING_METHOD.md#quantifying-contour-shape) of every displayed level and the three thin levels. See `volume-methods/contour-selection.csv` for station bracketing and screens. [Contour support](methods/supported-isopachs.md)

Sparse surveys can put even the nearest observations far from the vent. When the proposed close-up would span the full map or more, the atlas uses 40% of the longer full-map dimension for the vent view. El Reventador illustrates this adjustment. It changes the framing only.

Upper limits use downward triangles on both the isopach and observation maps. An ochre outline identifies an interpreted upper limit on the isopach maps. Ranges use squares and the vent uses a star. On the signed survey isopachs, circles show measurements and minima fitted at threshold.

Marker fills on the isopach maps follow the displayed contour breaks. For contours at 2, 4 and 8 cm, the key reads <2, 2–<4, 4–<8 and ≥8 cm. A value exactly at a break enters the thicker band. Bounds use the stated limit and ranges use their lower endpoint. All three scales and the interactive atlas share the same key for an eruption.

The interactive atlas uses upward triangles for reported minima and diamonds for ranges. Site popups retain the ≥ qualifier and show the fitting event separately. [Observation and fitting policy](methods/reported-minimum-fitting.md)

The diagnostic `median_map_km3` integrates the original SPS median over Earth before tail replacement, including thinner fallout beyond the plotted footprint. The pointwise quartile integrals use the same domain. The two preferred models supply marginal distributions. Integrating local quartiles describes the spread in thickness across the mapped region. **No joint volume interval is available.** Only the archived wrapped model provides coherent spatial draws. All values are bulk volume.

### Numerical checks for the two preferred models

The [SPS grid](../src/empirical_isopach/publication/surface.py) starts with 193 radii and 720 bearings in a WGS84 equal-area chart. Refine to 385 radii, then 1,440 bearings if the largest station interpolation error exceeds 0.002 log₁₀ cm. Large grids use single precision and the station comparison is repeated. `sites.csv` retains the direct fit and native grid interpolation. The `mapped_sps_cm` column includes the segmented continuation wherever it applies. Regional Reach starts with 240 or 720 bearings. These checks cannot bound error offshore.

Integrate the log-bilinear median grid over Earth. Independently integrate the latent quartile and median fields using two scrambled Sobol sequences, uniform in bearing and log(1 + radius / scale), with the polar area Jacobian. SPS uses a tenth of the median station radius clipped to 0.01–50 km. Double from 1,024 to at most 16,384 points per scramble until both integrals and quartile-to-median ratios agree within 1% between scrambles and against the half sample. Regional Reach uses 50 km and 4,096–32,768 points with the integral stopping rule. Average the paired ratios, multiply by the grid median integral and check again. The [receipt](../src/empirical_isopach/publication/maps.py) retains the trials.

Flag the median if it disagrees with the independent mean by ≥1.5%, the coarser grid by ≥2% or lower quadrature order by ≥0.1%, or if the independent median changes by ≥1%. Flag unordered quartiles or ratios changing by ≥1%. These checks test numerical reproducibility. They leave the field assumptions and extrapolation open to criticism.

## Thickness–√area extrapolations

`volume-methods/thickness-area.png` shows the median profile, selected ranks, anchored segmented exponential and three other continuations. In the SPS `volume-methods.csv`, `principal` selects only the anchored segmented estimate. `selected_band` groups that estimate, the direct integral and the three alternative laws on the same screen. `contour-selection.csv` retains all candidates. [Terminal screen](methods/steered-single-field.md#anchored-segmented-exponential) · [Historical screens and comparison laws](methods/wrapped-volume.md)

## Trace the fit back to the observations

| File | Contents |
|---|---|
| `report.json` | Input identity, training row IDs, active branch, interpolation check and held-out scores |
| `support.json` | Counts by contour, three chord scales, gap volume and station conflicts |
| `median-grid.npz` | Native polar grid. Combine with `deposit.json` and [the area transform](../src/empirical_isopach/publication/segmented.py) to reproduce the displayed surface |
| `thickness-area.csv` | Map areas by thickness. `native_threshold_cm` traces that footprint on the grid. `native_area_km2` is the original area at the labeled thickness |
| `partitions.json`, `folds.csv` | Training and withheld IDs, separate losses and measured coverage |
| `sites.csv`, `archive-probes.json` | Site fits and location-specific archive predictions |
| `artifacts.json` | Signed hashes for the native outputs |

Lower negative log scores indicate better prediction. The catalogue averages eligible folds within each survey and then surveys. Coverage evaluates measured beds. Reported minima have separate held-out exceedance scores for these point-fitted surveys. The [primary section fits](methods/section-evidence.md) use one-sided events after initialization and report held-out log distance to the allowed set. Ranges and upper limits retain event probabilities. [Validation](VALIDATION.md)
