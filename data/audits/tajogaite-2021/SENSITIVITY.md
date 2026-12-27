# What the La Palma thickness field supports

[Field audit](README.md) · [Earth and land partitions](common-footprint.json) · [Station checks](wrapped-profiles.csv) · [Field-zero checks](wrapped-zeros.csv) · [Seven survey changes](wrapped-sensitivity.csv)

**On the common island footprint**, the wrapped primary median integrates to **11.87 million m³**, against **28.07 million m³** in the deposited Shatto inverse-distance raster. **Across the Earth**, the wrapped primary median integrates to **140.55 million m³**. About 87% comes from beyond the outermost fitted radius. The small integration errors below do not establish that the high distal contribution is physically correct. The combined evidence suggests both insufficient near-source thickness in the latent field and a poorly identified continuation beyond the island.

All volumes below are bulk thickness times horizontal area. They do not include a separately measured cone volume or convert bulk volume to dense rock equivalent. The [input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/tajogaite-2021-field-surveys-fitting.csv) has 262 measured totals and 20 early minima fitted as points. The **primary** median describes the reconstructed fallout field. The **bed** median predicts a local reading with additional site effects. A good bed prediction can coexist with a biased estimate of primary deposition. The three distinct volume calculations should remain separate.

## 1. Lithological and spatial evidence

[Stratigraphic section audit](FIGURES.md) · [Lower units](ROMERO.md) · [Corazoncillo check](CORAZONCILLO.md) · [Diagnostic code](../../../benchmarks/tajogaite_profiles.py)

Group true measured totals by WGS84 geodesic distance from the adopted vent. Use the full precision before assigning a band, including the lower boundary and excluding the upper. S318 is at 2,999.976 m. The displayed placement rounds to 3,000.0 m. Correcting this grouping moves one site into the 1–3 km bin without changing the model. At each point compute model median divided by reading, then take the median of the individual ratios within the group. A value of 0.40 means the model supplies about two fifths of the reading at the middle site by ratio.

| Comparison | Radius km | n | Median measurement cm | Median primary/read | Median bed/read | Primary below reading |
|---|---:|---:|---:|---:|---:|---:|
| All-site fit | 0–1 | 14 | 75.5 | 0.404 | 0.914 | 14 |
| All-site fit | 1–3 | 99 | 20 | 0.556 | 0.917 | 92 |
| All-site fit | 3–10 | 126 | 3 | 0.821 | 0.974 | 76 |
| All-site fit | ≥10 | 23 | 1 | 0.953 | 0.967 | 12 |
| Geographic holdout | 0–1 | 14 | 75.5 | 0.358 | 0.816 | 14 |
| Geographic holdout | 1–3 | 99 | 20 | 0.672 | 1.058 | 84 |
| Geographic holdout | 3–10 | 126 | 3 | 0.734 | 0.782 | 83 |
| Geographic holdout | ≥10 | 23 | 1 | 0.362 | 0.348 | 17 |
| Quadrant holdout | 0–1 | 14 | 75.5 | 0.608 | 1.138 | 12 |
| Distal holdout | ≥10 | 23 | 1 | 0.226 | 0.225 | 20 |

The all-site fit shares the target data. The geographic holdouts use separate fits after removing buffered regions. The quadrant design removes broad bearings and the distal design withholds the outer quarter. These rows are correlated and cover different support. All-site primary medians are low at **all 14** sites within 1 km and **92 of 99** from 1–3 km. This pattern persists under geographic withholding. At the innermost 14 sites, all 14 measured values fall inside the central 95% bed intervals under geographic withholding, 8 inside the central 50%. The local predictive distributions allow large departures from the mapped median.

Check the opposite evidence as well. The 23 more distal positive measurements are frequently underpredicted under withholding. At the same time, the 151 separate field-zero positions have all-site primary medians between 0.407 and 2.167 cm. Of these, 120 reach 0.5 cm, 12 reach 1 cm and 139 lie at least 10 km from the origin. The survey has no station-specific detection limit. A later zero after compaction, removal or poor preservation does not prove zero fallout. Neither extrapolating the positive locations alone nor treating all reported zeros as exact absence would resolve this discrepancy. The calculations condition on the sites sampled and their reporting thresholds.

The [late building study](CORAZONCILLO.md) gives plotted totals around 59–74 cm at three nearby unfitted sites, exceeding the wrapped pointwise 97.5th percentiles of the primary field but well below the published IDW estimates. Roof and lava interactions complicate interpretation. The [forest crosswalk](FOREST.md) separately warns against counting repeated plot measurements as independent tests. These comparisons motivate tests of spatial averaging, unresolved local variability, preservation and correlation between primary and local effects.

A [separate comparison on the archived splits](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/idw-control/README.md) follows a frozen recipe for the earlier 29-case catalogue. La Palma was evaluated separately. On true measured beds, equal-fold geographic mean absolute log error is 0.590 for the wrapped bed median, 1.191 for an inverse-square control in centimetres and 1.011 for the corresponding geometric mean. Using the primary median gives 0.704. Inside 1 km the corresponding errors are 0.522, 0.610, 0.597 and 1.133. This supports the wrapped bed predictor in that local comparison **while reinforcing the primary-field concern**. The benchmark controls are retrained on the same buffered folds. They differ from the original Shatto surface.

## 2. Integrate exactly the same set of pixels

[Calculation](../../../benchmarks/tajogaite_partition.py) · [Source geometry, edge rules and units](RASTER.md) · [All numerical results](common-footprint.json) · [Coverage and new land](POSITION.md)

Use the original 2 m EPSG:32628 grid. The common subset consists of **176,639,072 valid pixel centres inside the IGN 2026 shoreline**, 706.556288 projected km². Sum the native Shatto values and evaluate the primary median map at precisely the same centres. The table uses estimated ground areas on the ellipsoid and volumes in **million m³**. The projected areas and volume sums before the small areal-scale correction are also stored. All IGN entries refer to the raster rectangle. Missing source depths remain unfilled.

| Domain | Ground km² | Shatto IDW | Published wrapped grid | Denser wrapped check |
|---|---:|---:|---:|---:|
| Valid Shatto mask | 706.142 | 28.0748 | 11.8744 | 11.8724 |
| Within IGN, including missing raster cells | 706.975 | — | 11.8880 | 11.8860 |
| Within IGN but missing IDW | 1.214 | — | 0.0172 | 0.0172 |
| Common subset | 705.762 | 28.0704 | 11.8708 | 11.8688 |
| Common on final lava | 11.915 | 7.0830 | 0.9858 | 0.9857 |
| Common off final lava | 693.847 | 20.9874 | 10.8850 | 10.8831 |
| Common within 500 projected metres | 0.784 | 2.5289 | 0.2573 | 0.2573 |
| Common outside both final lava and 500 m | 693.336 | 19.5898 | 10.7178 | 10.7159 |

The disk and flow overlap. The 500 m cut is a proximity diagnostic. The deposit cone and its changing footprint are irregular. A final lava outline cannot distinguish fallout subsequently buried from ash deposited later on the flow. The IDW raster includes all recorded zeros and 66 inferred surface differences. The wrapped fit uses the screened positive field sections and early components. The disagreement therefore combines data selection, assumptions about processes and model structure. Matching the footprint isolates the effect of domain but does not isolate those other effects.

For the signed wrapped grid, transform each centre to vent-origin WGS84 Lambert azimuthal equal-area coordinates, apply the model axis correction, then use periodic bilinear interpolation in log₁₀ centimetres. Convert to centimetres before summing. Compare to the reference map sampler at a subset of centres in each block. Projected area per pixel is 4 m². Ground area approximates this divided by PROJ areal scale for its column halfway down each ≤512 m strip. Use GDAL centre tests for both polygon masks. Verify native pixel counts and IDW sums against independently prepared [raster statistics](../../sources/tajogaite-2021/idw-footprint.json).

The published grid has 193 radii and 240 azimuths over the Earth. The independent local grid samples the **same posterior** again at 139 radii to 40 km with 289 bearings shifted by half a step. Its innermost positive radius is 90% of the original and its positive radii are logarithmically spaced. Its common-support integral differs by about 2,003 m³ or 0.017%. This is a numerical check. Similarity of two discretisations of one field does not test the assumed field itself.

## 3. Compare contour areas and the published volume estimates

[Bonadonna et al. (2022)](https://doi.org/10.1029/2022JB025302), Fig. 6a, Table 1 and Fig. A1a · [Thinning data](https://doi.org/10.5281/zenodo.7241538) · [Workbook extract](figures/bonadonna-thinning.zip) · [Reader](../../../benchmarks/tajogaite_contours.py)

Square each published `Sqrt(A) (km)` in rows 3–9 of the `Deposit thinning` sheet for total-deposit area. The numbers below are cumulative km² at or above the indicated level. The published contour set and full wrapped map can extend offshore. The last two columns count only common island support. No island clip is reconstructed for the Bonadonna contours.

| Thickness cm | Bonadonna km² | Full wrapped km² | Common wrapped km² | Common Shatto km² |
|---:|---:|---:|---:|---:|
| 1 | 189.851 | 508.324 | 288.862 | 227.350 |
| 5 | 57.382 | 41.469 | 41.469 | 85.222 |
| 10 | 21.817 | 17.661 | 17.661 | 46.990 |
| 20 | 10.258 | 5.790 | 5.790 | 18.803 |
| 50 | 5.128 | 0 | 0 | 8.152 |
| 100 | 2.533 | 0 | 0 | 4.980 |
| 200 | 0.887 | 0 | 0 | 2.664 |

For the 5 and 20 cm contours the common-pixel wrapped area exceeds the continuous whole-map integral by 13 and 2 m² respectively before rounding. Discrete centre classification and stripwise area approximation differ slightly from analytic polar-cell integration.

Median-map peaks of **34.5075** and **34.5076 cm** on the two meshes leave no 50 cm contour. Of 262 measured totals, 38 exceed that peak, 30 reach 50 cm and eight reach 100 cm. Conversely the Bonadonna 200 cm contour exceeds the reported trench maximum of 190 cm and relies on near-vent interpretation. The large differences at both ends cannot be assessed by a single total-volume ratio.

The published total-blanket estimates in million m³ are **17.5 ± 0.9** for the two- and three-segment exponentials, **22.8 ± 1.7** for power law and **25.0 ± 7.0** for Weibull, reported as medians and 90% confidence intervals. Bonadonna et al. favour the power law partly because the component estimates sum to about 22 million m³. Table 1 places the outer power-law integration limits at **60–150 km in square root of area**, associated with 0.1 and 0.01 cm. This coordinate cannot be equated to a vent radius. [Weiser](https://doi.org/10.15495/epub_ubt_00007189) gives about 23 million m³ for the terrestrial interpolation. The [archived GIS grid](RASTER.md) instead sums to 28.107 million m³ in projected area. These estimates differ in extrapolation, inclusion of surface changes and support.

## 4. Where the whole-Earth volume comes from

[Verified map and quadrature](common-footprint.json) · [Primary model results](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/tajogaite-2021/results/wrapped-angular-covariance/README.md) · [Integration method](../../../src/empirical_isopach/models/wrapped_angular/integrate.py)

Integrate positive median depth over the full ellipsoid using the signed model's two quadrature rules. This yields **0.140546 km³**. Integrating the published map gives **0.140591 km³**. The 0.032% difference is small relative to the scientific discrepancies. The map values below divide the volume by model radius `ρ`, in kilometres on the axis-adjusted equal-area plane. This coordinate approaches geodesic distance locally. Globally it is a chord on the authalic sphere, with maximum twice the authalic radius. The outermost fitted position has `ρ = 20.999845 km`. The ring through that distance includes much unsampled sea and several directions lacking support far closer to the vent.

| Radial interval km | Median-map million m³ | Percent of whole map still beyond upper edge |
|---|---:|---:|
| 0–0.5 | 0.258 | 99.82 |
| 0.5–1 | 0.657 | 99.35 |
| 1–3 | 3.064 | 97.17 |
| 3–10 | 6.177 | 92.78 |
| 10–20.999845 | 8.815 | 86.51 |
| 20.999845–30 | 7.994 | 80.82 |
| 30–40 | 9.496 | 74.07 |
| 40–100 | 50.461 | 38.17 |
| 100–300 | 46.915 | 4.80 |
| 300–1,000 | 6.636 | 0.084 |
| 1,000–12,742.014 | 0.119 | 0 |

Only 18.970 million m³ lies within the outermost fitted radius. The estimated portion over common island support is 8.44% of the whole map. The **pointwise** 25th, 50th and 75th percentile maps integrate to 0.0403, 0.1405 and 0.7632 km³. The quantiles of an **integrated spatially coherent draw** answer a different question. Their conditional 2.5th, 50th and 97.5th percentiles are about 0.0278, 0.522 and 279 km³. The very long upper tail deserves explicit notice. Its estimate changes from about 597 to 181, 280 and 279 km³ as the number of draws per population increases through 256, 1,024, 4,096 and 16,384. The final numerical check passes. Such a wide interval largely reflects extrapolation under model assumptions and should not be used as a geologically established plausible range for this eruption. This case needs an independently constrained distal decay and explicit tests of detection before any inference of total erupted volume from that tail.

## 5. Survey changes under a fixed fitting policy

[Design, row changes and hashes](sensitivity-design.json) · [Results at 18 probes and five rays](wrapped-sensitivity.csv) · [Runner](../../../benchmarks/tajogaite_sensitivity.py)

Each alternative changes one aspect of the field ledger. Keep the same effective origin, region model, continuation-selection rule and fit settings. The runner verifies the effective training geometry rather than inferring the protocol from the requested mode. All eight use `wrapped-angular-local-direction-v6`. All pass the regional and integration checks. Maximum relative integration refinement is below 2.4 × 10⁻⁶. These checks do not compare likelihoods across datasets of different sizes.

| Input | n | Whole median field, million m³ | Change | LP27 cm | LP35 cm | S263 cm |
|---|---:|---:|---:|---:|---:|---:|
| Principal | 282 | 140.546 | — | 28.26 | 23.89 | 32.61 |
| Omit all 20 early minima | 262 | 143.985 | +2.45% | 31.01 | 27.97 | 36.02 |
| Omit nine Bonadonna totals | 273 | 131.844 | −6.19% | 26.99 | 22.72 | 30.97 |
| Omit LP35 alone | 281 | 138.772 | −1.26% | 27.74 | 23.39 | 31.95 |
| Use 147 cm at LP35 | 282 | 140.190 | −0.25% | 28.15 | 23.79 | 32.47 |
| Omit LP31, LP42 and LP55 | 279 | 138.515 | −1.44% | 28.29 | 23.87 | 32.60 |
| Reinstate disputed S254 at 163 cm | 283 | 142.418 | +1.33% | 28.74 | 24.21 | 33.18 |
| Omit four built-position overlaps | 278 | 145.499 | +3.52% | 28.04 | 23.81 | 32.44 |

The three displayed probes measure 190, 182 and 136 cm in the principal ledger. All predictions shown are primary-field medians at fixed coordinates. Omitting the early minima thickens the southwestern field appreciably at these sites but does not resolve the mismatch. On the 247.58° geodesic ray toward LP35, the last sampled 1 cm point shifts from 15.75 km to 18 km. The other four principal 1 cm distances are 12 km toward LP31, 14.75 km toward LP42, 8.25 km toward LP55 and 9.25 km toward S016. Each of the five rays is sampled at 250 m intervals. The last 0.1 cm point on **all five rays in every fit** is the 75 km search limit. This is right-censoring of the distance check. It does not show where the field crosses below 0.1 cm.

The fitting policy treats the 20 early minima as points. Omitting them tests sensitivity to that information. It does not reproduce a proper lower-censored likelihood. The alternatives address specific survey questions. They do not quantify the larger structural uncertainty in separating primary thickness, bed preservation and unsampled distal fallout.

## Replay

The first command checks scenario inputs, protocols and saved diagnostics without fitting. The second rechecks station results using the signed packet. The third verifies only the observed workbook and its units if a downloaded copy is available. Omit `--workbook` to inspect the retained extract.

~~~sh
cache=results/tajogaite-sources
packet=eruptions/tajogaite-2021/results/wrapped-angular-covariance
python -m benchmarks.tajogaite_sensitivity --verify
python -m benchmarks.tajogaite_profiles --folder "$packet" --verify
python -m benchmarks.tajogaite_contours --workbook "$cache/bon22data.xlsx"
~~~

For a full rerun, use the project Python to reconstruct the alternative fits and local refinement. The alternative runner writes each completed scenario atomically. Use `--resume` with an existing partial study only when the fitting code and environment are unchanged. Run the final command with GDAL, SciPy, NumPy and pyproj, using the original [raster cache](../../sources/tajogaite-2021/README.md). It iterates over the complete raster with no sampling shortcut.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.tajogaite_sensitivity --principal "$packet" --output "$cache/scenarios.csv"
python -m benchmarks.tajogaite_partition --sample --folder "$packet" --refinement "$cache/refined.npz"
python -m benchmarks.tajogaite_partition --folder "$packet" --refinement "$cache/refined.npz" --cache "$cache" --verify
~~~
