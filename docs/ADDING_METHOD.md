# Revise the reconstruction

Document the proposed geometry or observation change, affected inputs and why the available field evidence supports it. Compare the incumbent and candidate fields on the same audited rows, geographic partitions, observation policy and physical integration domain. Fit and tune each holdout with training data. Record new scientific assumptions and keep an immutable reference to the preceding calculation. [Validation and reproduction](VALIDATION.md)

## Visual and geological review of isopachs

Give geological plausibility and quantitative prediction **equal weight** in choosing a reconstruction. Record each judgment separately. Require both to be satisfactory for adoption. A material failure or unresolved conflict on either side keeps a fit experimental, even if it wins on the other. Publish negative comparisons with the warning beside the map and volume.

Apply these checks to existing and new methods for every eruption. Judge each isopach on its own and as part of the complete set.

1. **Trace every level at every scale.** Put the incumbent and candidate on the same frames with the same stations, units and levels. Start with the printed plate. Use the grid to follow crowded, cropped, unlabeled and detached lines. Record what leaves each frame and check beyond the outer line. A change in automatic display limits can hide a lost lobe. Read the proximal contours again within the full-deposit picture.
2. **Read the deposit geologically.** At the proximal scale check vent geometry, the first few kilometres, thickness maxima, nesting and holes. In the intermediate view trace changes in direction, bends, necks and bridges between station groups. At full extent check lobes, distal closure, thin beds and reach into unsampled or independently identified upwind sectors. Look for artefacts from terrain, coastlines, sampling and interpolation. Multiple phases can produce genuine turns or separate maxima.
   - Inspect curvature, spacing, eccentricity, orientation and topology. Follow transitions between lobes and check for oscillations, sharp indentations, narrow protrusions and unsupported isolated patches.
   - Use [turns on the largest loop](methods/censored-gp.md#why-both-models-fail-visual-review) in `review` output to locate bends. Check nearby observations, refine the grid and compare smaller loops by eye. A turn angle alone cannot establish geological support.
   - Look for artificial concentric bullseyes at the vent, displaced maxima or secondary peaks without supporting observations, and abrupt transitions from proximal to distal contours.
   - Challenge excessively diffuse fans, upwind spread and extension into unsampled directions. Check whether rigid or rounded outlines miss measured thickness structure or changes in dispersal direction.
3. **Challenge the interpretation.** Compare both flanks and opposing bearings at like distances. Overlay actual values, qualifiers and documented non-detections. Separate a survey gap from a searched absence. Check any wind inference against independent, phase-matched evidence. Query the field at conflicting sites and withhold influential stations or sectors. Avoid hand clipping, imposed axes and invented zeroes.
4. **Report the two judgments together.** Identify the level, scale, observations, strongest contrary evidence and remaining test. Pair this with held-out geographic and directional scores, coverage, one-sided minima, known-deposit recovery and changes in direct and thickness–√area volumes. A median line can miss individual noisy beds. Look for coherent spatial errors and consequential unsupported volume. Treat cases used to design the change as development evidence.

[Catalogue review](../eruptions/README.md) · [Vesuvius example](../eruptions/vesuvius-1631/README.md#direction-and-field-support) · [Publication policy](maintenance/README.md)

## When does a gap suggest upwind?

Upwind is opposite the transport direction for a given phase, height range and time. A cumulative deposit can have several such directions. Thin beds are harder to find and preserve, so the observation pattern can carry information. Its meaning depends on how sites entered the survey.

- Compare opposite bearings in the **same distance bands**. Use thickness gradients, grain size, secure correlations, contemporaneous winds or phase-specific accounts. A dip in site counts alone cannot separate thin fallout from lack of opportunity to observe it.
- Reconstruct the sampling frame from traverses, examined sections and cores, intact horizons, preservation, access and reporting practice. Distinguish a site with no target entry from an inspected section with no bed. Only a defensible detection limit supports a quantitative upper bound. Coastal truncation can end terrestrial sampling even when the plume continues offshore.
- For a future model, separate the chance of a visit, survival and detection of a bed given fallout, and inclusion in the report. A gap weighs against a thick lobe when many independent, suitable sites were searched with high sensitivity. Where sampling effort or preservation is unknown, compare alternative detection assumptions and retain uncertainty. Avoid counting the same field evidence twice through site density and measured thickness.
- Test with a known downwind sector hidden, a transect truncated at a coast, a genuinely searched thin flank, and phases with turning winds. Check recovery of the concealed lobe, false upwind extensions, coverage and visual plausibility before adopting a directional penalty. Keep external checks independent of whichever records inform the fit.

Distinguish **angular coverage** from **radial reach**. Plot each off-vent bearing against distance. A shoreline can stop sampling beyond a certain radius even where nearer sections span the compass. A geographic holdout can create an empty sector where the actual survey has none. Recompute coverage from training sites in each fold and inspect the full survey separately. The [sparse-flank experiment](../src/empirical_isopach/models/sparse-flank.md) tests both cases.

The [comparison tool](../src/empirical_isopach/models/README.md#run-a-comparison) reports the observation classes and land fraction separately. [Vesuvius and Tajogaite](../comparisons/README.md#what-a-missing-sector-means) illustrate the distinction.
