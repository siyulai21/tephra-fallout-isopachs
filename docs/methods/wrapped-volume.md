# Source regions and whole-deposit volume

One audited observation edition supplies the regional field, the source partition and all four volume calculations. The maps show the median primary-fall thickness. The volume measures bulk deposited material. Conversion to dense-rock equivalent would require an independent deposit-density model. [Current plots and isopachs](../../eruptions/README.md)

## When to separate near-source deposits

First establish the eruption and fallout phases being reconstructed. Retain accepted primary-fall evidence and its audited lower, upper or interval treatment. A pyroclastic density-current bed has different emplacement physics and belongs in the facies audit. Distance from the vent alone cannot establish primary fallout.

1. Seek mapped vents, active ring traces or fissure segments assigned to the target phase. Use the enclosed envelope for a documented closed ring. An open arc needs an independently documented corridor width. Preserve the coordinates, target phase, mapping source, vent and geometry identity. The envelope describes where localized thickness can vary. It does not impose an annular thickness maximum.
2. When the active source is unresolved, an event-matched collapse outline supplies a spatial proxy. Compute its area, centroid and second moments in the source-centred WGS84 equal-area chart. Where only two source diameters are documented, use the mapped orientation if available. Unknown orientation gives an equal-area disk. Without an event-matched extent, fit the regional field to every quantitative site.
3. For centroid $c$, area covariance $C$ and projected station position $s$, use $q=\frac12\sqrt{(s-c)^\mathsf{T}C^{-1}(s-c)}$. For a uniform ellipse, $q=1$ is its rim. Classify $q<2$ as source-local, with a smooth localized excess tapering to zero at that boundary. One additional equivalent source radius allows the immediate rim and near-source apron to participate. The factor two is a common modelling convention. Across all nine cases, changing the cutoff from zero to three radii gave exterior geographic scores between 1.324 and 1.327. Assignment uses positions and geology before considering thickness. [Matched exterior-station sensitivity](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7708ecae30f743a011a2cf5d2050f4c16df753eb/comparisons/wrapped-angular-covariance/global-volumes/source-cutoff-validation.csv)
4. Exterior observations determine the regional thinning and dispersal. Condition a nonnegative local excess on the source-area sections, including local preservation scatter and the possibility of zero excess. A mapped region with no local quantitative sections uses the regional field. Every accepted point, bound and interval remains in the appropriate likelihood. Holdout fits preserve that membership and learn from the training rows alone.

The source catalogue uses independently mapped event envelopes for Aso-4, Millennium, Pinatubo, Tambora and Toba. Ilopango, Mazama and Minoan use published event dimensions with unresolved azimuth. The Aira collapse predates the Sakurajima–Satsuma P14 deposit, so P14 uses the regional model through the source. The homogenized ellipse sacrifices concavities, separate vents and multiple distinct peaks. An independently mapped active fissure can change membership and geometry. Treat a collapse-controlled fit as conditional on that approximation. [Geometry, primary references and checksums](../../src/empirical_isopach/assets/wrapped-source-areas.json) · [Event-linked caldera database](https://doi.org/10.5281/zenodo.10636011)

At Mazama the early Plinian fall and later ring-vent phases had different source geometries. Six sections, including Young A118 on the western rim, condition the local excess. Bolan Lake stays in the regional field. At Toba the mapped collapse envelope contains one quantitative source-area section, Haranggaol. Structural evidence for venting along fractures does not establish activity around the full ring during every phase. [Mazama field evidence](https://pubs.usgs.gov/publication/70015700) · [Toba field and structural evidence](https://www.soest.hawaii.edu/earthsciences/academics/theses/Caress_ME_1985_Thesis.pdf) · [Row assignments and alternative partition sizes](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7708ecae30f743a011a2cf5d2050f4c16df753eb/comparisons/wrapped-angular-covariance/global-volumes/source-partitions.csv)

## Selecting contours before fitting a tail

Use the **regional median field** to construct candidate contours at quarter-octaves, $2^{k/4}$ cm, between the exterior observations' reported endpoints. Use the complete superlevel area $A(t)$, including detached patches and subtracting holes. No sector is filled from a single outer crossing. A thicker circle on the map can include source excess, so its combined area is also published for inspection.

- Require at least three distinct exterior locations on each side of a rank. Each site must place both the mapped thickness and its reported value or full admissible interval on that side. An upper bound supplies evidence on the thinner side only when its limit is below the contour. Replicates at one coordinate count once. Lower-only values follow the repository's reported-minimum rule.
- Require at least half the total contour perimeter inside the exterior-site convex hull in the equal-area chart. A survey hull can span large gaps between transects. Its perimeter fraction measures geographic extrapolation. The native contour-support report supplies local crossing probabilities. Retain contour-specific row IDs and the perimeter fraction. Exclude levels reaching the model's antipodal rim or changing area by more than 5% on the coarser mesh.
- Use the longest consecutive run of at least five eligible ranks with strictly decreasing positive areas. This spans at least a factor of two in thickness. Ties use the thicker outer anchor. Run the same selection with 90% perimeter enclosure, and again with station brackets alone. If the half-perimeter screen has no band, report the bracket-only result explicitly as weaker. If neither has a band, publish the direct integral and mark the three curve estimates unavailable. These cutoffs are conventions fixed across eruptions and families.

The earlier development experiment required 90% enclosure of contours of the combined field and primarily used point brackets. Its frozen maps, held-site tests and posterior-draw experiments remain accessible with their original editions. The current protocol removes the localized component before selecting levels and records the effects of alternative screens. [Original thinning experiments](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7708ecae30f743a011a2cf5d2050f4c16df753eb/comparisons/wrapped-angular-covariance/thickness-area/README.md)

## Counting the near-source deposit once

Let $T_m(s)$ be the mapped total median and $T_r(s)$ the regional median. Integrate the original total and regional grids on the same physical Earth. The localized contribution is $V_s=10^{-5}\int [T_m(s)-T_r(s)]\,dA$, with thickness in cm and area in km². This keeps the original map statistic even when regional and source draws are dependent. The difference is zero outside the source process. Across the nine deposits, halving the spatial mesh resolution changes the direct map volume by at most 0.36% and a retained regional contour area by at most 1.55%. The largest absolute change in local excess is 0.012 km³ at Toba. The independent full-field quadrature agrees with the direct map within 0.13%. The near-source excess is zero when the regional field supplies the entire deposit. Report the finer and coarser values and publish the selected local rows.

For the direct estimate integrate $T_m$ across Earth, including all unplotted thicknesses. For a curve estimate, let $t_*$ be the thinnest selected regional contour, $x_*=\sqrt{A(t_*)}$ and $X=\sqrt{A_{Earth}}$. Integrate the **complete regional columns** where $T_r\geq t_*$. Fit the thinning shape $f(x)$ using all selected regional ranks and scale its distal continuation to $f(x_*)=t_*$. Then

$$
V= V_s + 10^{-5}\int_{T_r\ge t_*}T_r(s)\,dA
       +10^{-5}\int_{x_*}^{X}2x f(x)\,dx.
$$

Only the regional exterior beyond the anchor is replaced. Each estimate uses the same mapped core and the same source excess. A second, whole-profile sensitivity starts the fit at the **thickest selected** contour, retains the measured-field core inside it, and integrates the reanchored law across the fitted and distal parts. This avoids evaluating a singular power law at zero area. Both versions and the fitted coefficients are in the case tables.

| Thinning law | Estimation and extrapolation |
|---|---|
| Multi-segment exponential | Fit continuous, nonincreasing straight segments in log thickness against $x$, with at least two ranks per segment. Examine every identifiable segment count. Choose among counts estimable in the training prefixes by forecasting consecutive outward ranks from 55%, 70% and 85% of the sequence. Average absolute log errors and use the simplest tied count. The last fitted slope continues beyond the anchor. The count describes curvature across correlated area ranks and cannot identify how many eruptive phases occurred. |
| Power law | Fit the log–log slope and intercept. The finite-Earth integral uses the logarithmic limit at exponent two. An exponent at or below two implies unbounded distal mass on an infinite plane. The table flags that dependence on the physical upper integration limit. |
| Weibull | Fit the tephra Weibull profile $T(x)\propto x^{n-2}\exp[-(x/\lambda)^n]$ in log thickness. Allow $n>2$ when its maximum is inside the first retained area, and include limiting profiles. Flat or unidentified scale parameters are flagged. The analytic integral uses its continuous limiting forms. |

The selected contours are correlated outputs of a single spatial fit. Rank prediction measures the extrapolation of the fitted shape. Validation at withheld geographic sites tests a different question. Published whole-field posterior draws describe the wrapped model's conditional uncertainty. Variation across the three classical laws and survey screens measures structural sensitivity. A central 95% probability cannot be attached to the range across the four point estimates. [Tephra thinning laws and Weibull formulation](https://doi.org/10.1130/G32769.1)

## Reproduce a case

```sh
tephra-isopachs fit ytt --output results/toba
tephra-isopachs volumes ytt --fit results/toba --output results/toba/volume-methods
tephra-isopachs fit observations.csv \
  --source-geometry target-fissure.geojson --output results/custom
```

Supply a WGS84 GeoJSON Feature with properties `event`, `target_phase`, `source`, `vent_lonlat` and `basis`. The GeoJSON coordinates and registered vent use longitude then latitude in degrees. An `active-ring` uses a closed LineString, an `active-fissure` uses an open LineString with `corridor_half_width_km` and `width_source`, and an `event-envelope` uses a Polygon. An `event-dimensions` Point supplies `diameters_km` and optionally `major_azimuth_deg` clockwise from north. Use null geometry for `unresolved`. The native fit signs the geometry, input and source file hash. The volumes command checks the native receipt and posterior before integrating.

The all-bearing fit uses the audited role of a vent envelope and the availability of measured local sections in each training set. The estimated excess enters each thinning-law volume once. [Source selection and all-bearing continuation](wrapped-angular-covariance.md#all-bearing-continuation-and-source-partition)
