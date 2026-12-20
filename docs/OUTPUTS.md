# Eruption maps and volumes

The eruption catalogue, case pages and figures use the registered full eruption name and age. Each case and figure identifies the mapped fallout unit or phases. The case page links the age reference, observations, field audit, geographic predictions and volume calculations. [Eruption catalogue](../eruptions/README.md)

In the [volume and validation table](../comparisons/principal-volumes.csv) and each case CSV, `mapped_fallout` gives the unit or phases targeted by the fit. A whole-Earth integral of one layer still represents just that layer. `source_audit_pending` is true when the registry has no accepted audit for the fitting table. A false value says that an audit is registered. Check its evidence for incomplete sections, uncertain correlations and alternative readings. The [phase inventory](../comparisons/phase-fields/sources/README.md) illustrates these distinctions at a specific revision.

## Read the map and its volume

`deposit.png` shows solid median isopachs of equal line weight at proximal, intermediate and full-deposit scales on shaded DEM relief. Each view uses the same doubling levels in centimetres. The outermost level is the thickest power of two enclosing at least 90% of modeled observation records, with a 1 cm minimum. When coverage falls short at 1 cm, the caption gives the count at that floor. The innermost level is the thickest doubling level whose connected median footprint contains both the vent coordinate and at least one modeled observation.

Check the [visual and geological assessment](../eruptions/README.md) alongside geographic prediction. A high fraction of sites inside the outer line measures survey enclosure. It says little about which direction the thick beds follow. Each case now reports the widest station-free angular sector and its modeled bulk volume beside the map. The volume tables include `gap_start_deg`, `gap_width_deg`, `gap_km3` and `gap_volume_fraction`. Bearings run clockwise from north. Compare the share with the angle divided by 360° under circular symmetry. The rest of the map can also contain severe extrapolation, including between groups along a sampled bearing.

The [directional integral](../src/empirical_isopach/visualization/deposit_integrals.py) splits the periodic grid at the bounding bearings and integrates thickness exactly in angle within each log-linear cell, using Gauss–Legendre quadrature in radius. It includes all radial distances and thin tails. A vent location supplies no bearing. Exact ties use the lowest start azimuth. With no off-vent locations the directional estimate is unavailable.

**Read every level.** On the full grid, compare the longest radius with the directions of the thickest beds and the relief in all three frames. A tied maximum has no single bearing. A dash in the missed counts means no qualifying measurements or minima. The other two columns count thinner measurements enclosed by the line and incompatible upper limits or intervals. A range crossing the threshold supports either side. These are in-sample comparisons, separate from held-out prediction. The [review criteria](ADDING_METHOD.md#visual-and-geological-review-of-isopachs) give both judgments equal authority.

Read the numbers on the isopachs as centimetres. Each panel tries every visible contour component. A number follows the line where the digits and their halo fit between observation symbols, the vent, other contours, other labels and the panel border. A crowded contour can be easier to read in the next closer view.

`deposit.json` records both contour limits, the observation count at the outer level, the observations in the innermost vent-connected footprint, all three frames and their visible levels, DEM resolution and the median-map volume. Each view also records the thickness, map coordinates and angle of every printed label in `contour_labels`. The contours continue through unsurveyed areas according to the fitted model. Use `support.json.gz` to inspect station bracketing, support gaps and alternative screens. [Contour support](methods/supported-isopachs.md)

Sparse surveys can put even the nearest observations far from the vent. When the proposed close-up would span the full map or more, the atlas uses 40% of the longer full-map dimension for the vent view. El Reventador illustrates this adjustment. It changes the framing only.

Upper limits use downward triangles on both the isopach and observation maps. An ochre outline identifies an interpreted upper limit on the isopach maps. Ranges use squares and the vent uses a star. Circles show measured thicknesses and the numerical values of fitted minima on isopach maps.

Marker fills on the isopach maps follow the displayed contour breaks. For contours at 2, 4 and 8 cm, the key reads <2, 2–<4, 4–<8 and ≥8 cm. A value exactly at a break enters the thicker band. Bounds use the stated limit and ranges use their lower endpoint. All three scales and the interactive atlas share the same key for an eruption.

The observation atlas shows reported minima with upward triangles and retains their ≥ qualifiers in the site tables. [Observation and fitting policy](methods/reported-minimum-fitting.md)

The median volume integrates the median primary thickness over Earth, including thinner fallout beyond the plotted footprint. The pointwise quartile integrals use the same domain. The conditional 95% whole-deposit interval follows coherent draws from the fitted field. All values are bulk volume. [Whole-deposit calculation](methods/wrapped-volume.md)

## Thickness–√area extrapolations

`volume-methods/thickness-area.png` shows the all-site median field, the accepted contour ranks and the three continuations. `volume-methods/volume-methods.csv` reports the four estimates, fitting screen and distal contributions. `contour-selection.csv` includes rejected ranks and their numeric and support checks. The volume screen uses the full modeled survey and its own contour ranks. [Selection rules and equations](methods/wrapped-volume.md)

## Trace the fit back to the observations

| File | Contents |
|---|---|
| `report.json` | Input identity, training row IDs, fit diagnostics, draw checks and grouped scores |
| `posterior.npz` | Portable all-site wrapped field |
| `median-grid.npz` | Polar grid for map reproduction and area integration |
| `partitions.json`, `heldout.csv.gz` | Training and held-out row IDs and predictive events |
| `measured-sites.csv.gz`, `archive-probes.json` | Site fits and location-specific archive predictions |
| `artifacts.json` | Signed hashes for the native outputs |

Lower geographic negative log scores indicate better held-out prediction. The result packet averages 95% preserved-bed coverage across geographic blocks containing point events. These include reported minima fitted as points. The catalogue uses records scored as measurements, including only the 12 measured depths at Tambora. It scores minima separately. See the [counts and both weightings](../comparisons/coverage.md). A numerical warning identifies an unresolved fit, quadrature, or draw check. [Validation](VALIDATION.md)
