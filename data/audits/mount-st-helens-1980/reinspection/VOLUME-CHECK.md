# Two very different volumes, two failures of the reconstructed field

[All sites](field-sites.csv) · [External transect](field-ritzville.csv) · [Map integrals and hashes](field-comparison.json) · [Source decisions](README.md) · [Matched sensitivities](SENSITIVITY.md) · [Numerical replay](../../../../benchmarks/helens_volume_check.py)

**Keep the field evidence. Neither map supports a reliable estimate of the initial bulk fallout volume.** The 180-site map concentrates most of its volume inside 10 km, where it had no measurements. The 206-site map eliminates that peak but predicts less than 9 cm everywhere on the grid. It misses thick deposits on the surveyed axis and the strong downwind increase and crosswind gradient around Ritzville. These shortcomings matter for the interpretation of the model even though the two maps use a common statistical protocol.

## Where the volume went

The numbers below integrate the **pointwise median primary thickness** on the archived and revised grids. They describe the fitted regional field before adding the model's local preservation term. Distances here are radii in the vent-centered equal-area chart.

| Region | 180 sites, km³ | 206 sites, km³ | Share of total decline |
| --- | ---: | ---: | ---: |
| Within 3 km | 2.435 | 0.00157 | 75% |
| Within 10 km | 2.886 | 0.00758 | 89% |
| Within 30 km | 2.965 | 0.03960 | 91% |
| Whole grid | 3.804 | 0.579 | 100% |

The rows are cumulative. Only about 9% of the difference originates beyond 30 km. The first map peaks at **333 m** at the vent. At the closest section in [Fig. 359](../../../sources/mount-st-helens-1980/reinspection/pp1250-p609.png), 2.59 km from the vent, its predicted thickness is still **39 m**. The illustrated local bed there is about **18 cm**. Intense local variation, erosion, tree cover, and redistribution near the source complicate any comparison with a primary field. They do not supply positive evidence for a widespread tens-of-metres airborne blanket. The broad floor imposed by the old map even outside the crater requires physical justification.

The two report files give conditional 95% whole-volume intervals of **1.21–20.99 km³** and **0.444–0.943 km³** from integrated joint draws. These are conditional on each model and survey. Neither includes a full allowance for model error, uncertain station identity, mixed compaction states or how missing phases are treated. The integral of the median grid, the median of coherent volume draws, integrals of pointwise quantiles and direct quadrature of the continuous fitted surface are distinct statistics. Small differences from sensitivity runs can also reflect integration of the posterior directly versus integration on a stored grid. The two engine hashes differ. Use paired runs of one engine to attribute a change to the data alone.

The [matched sensitivity comparison](SENSITIVITY.md) holds the computational protocol fixed. The earlier 180, the same 180 plus six illustrated beds, and the full 206 integrate to 3.8202, 0.6543 and 0.5798 km³. The six beds account for 97.7% of the reduction along this sequence. The 20 partial minima have a much larger effect on *shape* than this summary suggests. The median at CAREY1 drops from 19.79 to 2.60 cm when they enter the fit.

## Direct challenge at the six illustrated beds

The position and interpretation checks are in the [section ledger](columns.csv), [endpoint test](profile-ends.csv), [map registration](GEOMETRY.md) and [overlap tests](site-overlaps.csv). A1 and A3 here are **column labels in Fig. 359**. The *stratigraphic units* A1 and A2 represent direct transport by the blast and stay out of all six thicknesses.

| Column | Range, km | Drawn bed, cm | Earlier primary, cm | Revised primary, cm | Revised fitted bed, cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 2.59 | 17.7–18.0 | 3,926 | 4.83 | 4.78 |
| A3 | 13.98 | 18.5–18.9 | 18.32 | 2.77 | 4.33 |
| B5 | 29.86 | 1.9–2.1 | 2.85 | 2.13 | 2.77 |
| C1 | 41.89 | 1.2–1.4 | 1.52 | 1.45 | 1.99 |
| C2 | 41.52 | 1.6–1.9 | 2.39 | 1.76 | 2.55 |
| C7 | 41.39 | 3.8–4.0 | 3.52 | 2.80 | 4.15 |

These are in-sample comparisons for the revised fit. The brackets quantify reading a drawing. They can greatly understate the uncertainty of reconstructing a complete bed at that position. Near the vent the survey was progressive, spanned changing surfaces, and relied on correlation among different local exposures. The two axial sections give nearly constant thickness over 11 km. The first map happens to fit one of them well. The second map misses **both** even including the fitted preservation term. Treating a single illustrated exposure as decisive about an entire near-source region would be unsafe.

The counterargument to using these additions as constraints on a smooth regional surface is strong. There is little independent support for assigning each bracket to an exact point and to the complete initial thickness. Only one added section lies inside 10 km. The upper unit at some sites is thin, discontinuous or ambiguous. The drawings come from the same study as many of the old sites. They cannot establish an independent regional total. However, removing the closest section would again leave the core unconstrained. The new bed readings can discriminate against the earlier extrapolation even where they cannot distinguish among plausible alternatives.

### Existing measurements also challenge the revised field

These descriptive subsets use geodesic range and initial true bearing from the source. They were selected after inspection. They do not constitute cross-validation. The first 180 rows of [field-sites.csv](field-sites.csv) contain point values in cm. For each row compare `measurement_cm` with each modeled median directly.

| Inclusive range and bearing | Number | Measured median | Earlier primary | Revised primary | Revised bed | Revised primary below observation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10–25 km, 048–068° | 9 | 14.0 | 10.80 | 3.01 | 6.22 | 9/9 |
| 10–25 km, all bearings | 22 | 7.25 | 9.59 | 2.78 | 5.05 | 20/22 |
| 200–350 km, 058–078° | 32 | 1.625 | 0.72 | 0.47 | 1.35 | 30/32 |

The near-vent band spans ±10° about the [reported 058° axis](../../../sources/mount-st-helens-1980/reinspection/pp1250-p581.png). All nine observed beds are 8–20 cm. Even the revised fitted beds span only 3.15–6.51 cm there. Farther east, DZ21_9 has 3.7 cm against a revised 0.63 cm primary median and 2.56 cm fitted bed. JD11 has 7 cm against 0.46 and 3.35 cm respectively. The preservation term accounts for some of the discrepancy. It could be absorbing genuine regional deposition, particularly where unlike eruption phases overlap. Proximity to other sites makes the signs correlated. These counts cannot be treated as independent trials.

## What the published volumes mean

The older volume estimates and this reconstruction draw on overlapping surveys. They are useful physical comparisons but cannot provide independent validation of a fitting method. The target here is airborne fallout from the **18 May event**, including deposition continuing into 19 May. It includes fall from the initial blast cloud, subsequent column and lofted ash from flows. The downwind survey combines dark and light layers. It does not resolve their exact sources everywhere. The available map description does not specify a complete partition of near-crater material among those phases. Keep the direct surge, debris avalanche, ground flows and later eruptions separate.

- **1980 preliminary estimate.** [Sarna-Wojcicki and colleagues, OFR 80-1078, PDF pp. 7–8](../../../sources/mount-st-helens-1980/USGS-OFR-80-1078.pdf#page=7) summed increments from isomass contours with inferred connections. The minimum mass of 3.67 × 10¹¹ kg implies 0.734 km³ at the assumed 500 kg/m³, or 0.141 km³ of rock at 2,600 kg/m³.
- **1981 survey synthesis.** [PP 1250, pp. 588](../../../sources/mount-st-helens-1980/reinspection/pp1250-p588.jpeg)–[589](../../../sources/mount-st-helens-1980/reinspection/pp1250-p589.jpeg) describes planimeter areas and a **1.33** correction for stepped contour integration. The superscript 2 is a footnote. Multiplying the preliminary mass by 1.33 gives 4.88 × 10¹¹ kg, matching [Table 66](../../../sources/mount-st-helens-1980/reinspection/pp1250-p592.png) to rounding. The text range is 4.9–5.5 × 10¹¹ kg. The authors regard mass as a minimum because fine ash can travel beyond their map. They consider unmeasured mass beyond the 0.001 g/cm² line small. The range is not a confidence interval.
- **Bulk volume.** The later **1.10 km³** comes from the [thickness contours](../../../sources/mount-st-helens-1980/reinspection/pp1250-p583.png) inside **0.5 mm**. The authors call it a minimum initial volume because some compaction remained. It cannot be recovered by simply scaling the preliminary mass-to-volume conversion. Multiplying 0.734 by 1.33 gives 0.976 km³. The two calculations use different inputs.
- **Density and rock equivalent.** The authors' average 0.45 g/cm³ comes from dividing the estimated mass by the estimated volume. It is an upper estimate if volume is low. It cannot independently validate the volume. Their approximate **0.20–0.25 km³** in-place equivalent uses assumed rock and magma densities of 2.0–2.6 g/cm³ and includes lithics. It does not isolate juvenile magma. A volume of the failed volcanic edifice cannot substitute for any of these quantities.
- **Area and loading.** The 57,372 km² in Table 66 refers to the **0.1 g/cm²** mass loading contour, equivalent to **1 kg/m²**. The [Fig. 338](../../../sources/mount-st-helens-1980/reinspection/pp1250-p585.png) dry loads used samples dried at 60°C for 12 hours. Treating a mass threshold as a thickness threshold requires a local bulk density.
- **Public summaries.** The [USGS account updated June 1997](https://pubs.usgs.gov/gip/msh/ash.html) gives about 540 million tons, about 0.3 mi³ of ash and 0.05 mi³ of solid rock. Assuming US short tons gives 4.90 × 10¹¹ kg. [USGS FS 036-00, p. 2](https://doi.org/10.3133/fs03600) gives 0.26 mi³ uncompacted, about 1.08 km³. Roughly 22,000 square miles appears in these accounts with different descriptions of the ash footprint. The regional comparisons in [MF 1435](https://doi.org/10.3133/mf1435) use roughly 1–2 km³. These summaries are too coarse to constitute additional independent estimates. [Source versions](../../../sources/mount-st-helens-1980/reinspection/survey-sources.csv) record the copies checked.

### Published estimates using other procedures

The [IAVCEI input table](../../../sources/mount-st-helens-1980/reinspection/loading/README.md) accompanies the digital station file. It lists **1.4 km³** total bulk and an uncompacted density of **450 kg/m³**. The table assigns six references to the event, without identifying a calculation or a map extent for this number. If the density is a volume-weighted mean of exactly that deposit, their product is 6.30 × 10¹¹ kg, above the 1981 survey range. Neither the multiplication nor a preferred source for that value is secure. Even the station loadings [resist reconstruction](loading/README.md) from a single rounded density by traverse.

[Carey, Gardner and Sigurdsson (1995)](https://doi.org/10.1016/0377-0273%2894%2900059-P), §8, p. 196, summarize estimates of **1.1–1.2 km³** extrapolated to 160,000 km². Their proximal thickness–area trend alone gives only **0.07 km³**, about 6% of their whole-fall example. Table 1 on p. 187 gives **0.3 km³** in dense-rock equivalent for the May 18 bed. Their assumed densities of 600 and 2,300 kg/m³ would convert this rounded figure back to about **1.15 km³** bulk. Comparisons with magma volumes for the entire eruption require a separate accounting for non-fall products and lithic content.

[Engwell et al. (2015)](https://doi.org/10.1007/s00445-015-0942-y), Table 3, p. 12, give **0.43 km³** from direct integration of a cubic B-spline surface to a minimum isopach of 0.1 mm. Fitting two exponential segments to contours from the spline gives **0.7 km³**. Using published contours gives **1.2 km³**. The authors describe a 235-entry IAVCEI survey with zeros constraining the extent. Their narrative count of 47 zero values and the [surviving survey](../README.md) differ. Our 180-site and 206-site fields exclude the controls. Matching a contour level cannot match the geographic support or the selection of evidence.

## Match the contour threshold before comparing

For each map take the entire local thickness wherever the median grid reaches the threshold. Include disjoint portions and the contribution below the threshold at those locations. The table uses the finer of two quadrature rules. These are **matched thresholds**, with different geographical footprints. The measured contour and the fitted contour need not coincide.

| Threshold | Earlier area, km² | Revised area, km² | Earlier volume, km³ | Revised volume, km³ |
| --- | ---: | ---: | ---: | ---: |
| 0.1 mm | 844,766 | 506,834 | 3.724 | 0.551 |
| 0.5 mm | 260,855 | 197,220 | 3.595 | 0.479 |
| 2.5 mm | 54,827 | 47,402 | 3.379 | 0.317 |
| 20 cm | 274.3 | 0 | 2.897 | 0 |

[PP 1250, pp. 595](../../../sources/mount-st-helens-1980/reinspection/pp1250-p595.jpeg)–[596, Table 67](../../../sources/mount-st-helens-1980/reinspection/pp1250-p596.png) gives **16.2 km²** of airborne fallout at least 20 cm thick. Its **276 km²** alternative adds direct blast units A1 and A2. That second area resembles the older map's result but is the wrong physical comparison. The table's 0.003 km³ and 0.06 km³ are floors obtained by multiplying area by 20 cm. They are not integrals of variable thickness. Neither model reproduces the air-fall area.

If either whole-grid volume represented the deposits carrying 4.88–5.50 × 10¹¹ kg, the implied average densities would be **128–145** and **843–950 kg/m³** respectively. This calculation diagnoses tension under an explicit common-mass assumption. The footprints and compaction states differ. The dry-to-wet change at Randle, the Ritzville corrections and the uncertain low density at Missoula [illustrate the problem](README.md#what-changed-in-the-earlier-evidence). Compaction could reduce some of the discrepancy of the revised total with the USGS estimate. It does not explain a wrong shape at both the core and distal maximum.

## A separate field campaign near Ritzville

[Gough and colleagues](../../../sources/mount-st-helens-1980/reinspection/pp1250-p761.png) investigated agricultural soils and wheat about four weeks after the eruption. [Fig. 447](../../../sources/mount-st-helens-1980/reinspection/pp1250-p762.png) reports six field depths, cross-checked against [Table 108](../../../sources/mount-st-helens-1980/reinspection/pp1250-p776.png). A, C, D and F include pairs about 50 m apart. Preserve one depth per field and keep **F below 0.1 mm** even where the text calls it zero. The campaign included [16–20 June sampling](../../../sources/mount-st-helens-1980/reinspection/pp1250-p763.png) after about [50 mm of rain](../../../sources/mount-st-helens-1980/reinspection/pp1250-p765.png). July collection of mature heads adds no second ash-thickness observation. The principal [25 May and 12 June lobes](../../../sources/mount-st-helens-1980/reinspection/pp1250-p590.png) passed elsewhere. Trace admixture, remobilization and local weathering remain possible.

| Field | Soil-site observation, mm | Earlier primary, mm | Revised primary, mm |
| --- | ---: | ---: | ---: |
| A | 40 | 8.70 | 4.65 |
| B | 30 | 8.50 | 4.69 |
| C | 20 | 7.18 | 4.70 |
| D | 11 | 5.11 | 4.41 |
| E | 7 | 3.84 | 4.05 |
| F | <0.1 | 0.85 | 1.63 |

The observed A-to-F contrast exceeds **400-fold** if F is positive. The modeled ratios are only **10.3** and **2.85**. A uniform correction for rain or density cannot reconcile the gradient. Every observed value or bound lies outside the corresponding 95% pointwise **primary field** interval. These intervals do not include the full predictive distribution for a weathered soil surface. This is a shape diagnostic at surveyed fields, with no formal coverage claim.

Keep the transect outside fitting. Its selection followed ash depth, the observations are spatially dependent, and B and C could overlap JD10 and JD9 within the positional screen. F lies about 38 km from the nearest included point. The [registered map](figures/ritzville.png) and [site and uncertainty table](ritzville-external.csv) show the placements. The fitted bar is 39.84 km against 40 km. The mapped A–F distance is 87.77 km against the narrative's 75 km. The sign of each discrepancy holds when the endpoints are shortened to 75 km with either end fixed, and when probing the local map at half and full screen radii every 5°. These checks cannot exclude arbitrary misplacement. See [registration diagnostics](ritzville-registration.csv) and [the complete predictions](field-ritzville.csv).

## Reproduce the physical checks

Use the repository version that published the **206-site** packet. The script also accepts standalone directories containing the specified packets. It checks source hashes and compares posterior evaluation at input sites with the signed site medians. No refit is needed.

```bash
archive=$(mktemp -d)
packet=eruptions/mount-st-helens-1980/results/wrapped-angular-covariance
git archive 0b01123b6012d84069d6b41f193b294de0761e90 "$packet" | tar -x -C "$archive"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.helens_volume_check \
  --archived "$archive/$packet" --new "$packet" \
  --output data/audits/mount-st-helens-1980/reinspection --verify
```

The stored grid interpolates log thickness bilinearly. At each angular quadrature node clip each radial cell at its own crossing, integrate with equal-area element *r dr dθ*, then convert cm × km² to km³ with a factor of 10⁻⁵. The order-four area calculation must agree with the map builder. Order eight changes each reported area by under 1 km² and volume by under 0.000001 km³. This checks numerical integration conditional on the grid. It cannot bound errors from the fitted field or spatial discretization.
