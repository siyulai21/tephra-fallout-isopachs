# Chumildén before inclusion

## What was known at the time of this plan

The 328-site Chaitén fit was complete before we found a quantitative report of ash at Chumildén. We then inspected **five** predictions of latent thickness near the settlement. Their medians were approximately 0.0008–0.0009 cm and their 97.5th percentiles about 0.009 cm. We have seen a large discrepancy. The geographic and predictive checks below were specified after that first look and before computing their results. They are exploratory. Selection of a striking case precludes a prospective test or a claim about overall calibration.

The primary source is [SERNAGEOMIN, Technical Report 18, 2 June 2008, §1.2, PDF pp. 66–67](https://www.ign.gob.ar/descargas/cnuggi/chaiten.pdf#page=66). The field team estimates **about 2 mm** of fine ash had fallen. Gusts were redistributing ash in the populated area. Investigate the geographic support of this deposition estimate, what the already fitted model would have predicted there, and how this evidence changes the reconstruction. The report gives no exact plot, apparatus, measurement protocol, thickness uncertainty, net erosion or dates of accumulation. It may cover only some of the falls by the visit. Wind could add material or remove it. Avoid calling this a complete accumulation or a strict minimum. The comparison to the surveyed composite is conditional on reasonably local fallout and adequate retention.

## Freeze the comparison

Use the 328 observations with fitting SHA-256 `ac6e93ea0f659bc2581f74319f64a8321573d68b1dd7751a81de01843861d15b`, all-site wrapped-angular-local-direction-v6, accelerated, engine `4e300b4163de971313831be811a5fd9cfca8abf7d96df1abc9ec26512f74e571`. Preserve the production field and its inventory, with `posterior.npz` SHA-256 `d7b75407cb140f2c7a0bb7e93a9f65f21d4c7e4439b8cfc9ddcc559b890e3780`. Refit this survey to restore the covariance and noise of a new local observation. Compare the reconstructed latent mixture against the signed field before examining the added bed process. Report any discrepancy or replay failure.

## Vary position independently of predictions

* Use GeoNames 3884914 (−72.81169, −42.5216 in longitude, latitude) for the named settlement. Compare fixed alternatives including the 2017 and 2023 coordinates of school RBD 8303, the INE 2024 locality label, the cove, cape, light and triangulation point. A name or station serves as a location check. None identifies the ash plot.
* Use Chile INE 2024 census entity 1040100802808 and the entire parent locality 104012008. The latter also covers Cheñiche and unnamed land. These modern polygons stress uncertainty in the locality description. They do not reconstruct 2008 village boundaries.
* Use an independent wider land screen within 5 km of the settlement using the project's high-resolution shoreline. Check whether named coordinates are on that land mask. Retain offshore place names as geography checks only.
* Project to the same equal-area plane as the model. Use nested grids at 500 and 250 m anchored on the settlement and add boundary samples for the two census areas. Compare extrema and counts. Refine if the 250 m screen and coarse screen lead to different qualitative conclusions. Distinguish sampled extrema from certified bounds and gridded averages from a location probability distribution.

## Report the field and the observation process separately

For each point or support report predictions before adding the site. Record the median, 2.5th and 97.5th percentiles for both the latent field and a new bed with the fitted spatial and independent terms. Compare pointwise exceedance of 2 mm and test thresholds 0.5, 1 and 4 mm. These are diagnostic factors around the estimate. Report the largest pointwise tail and upper prediction in each region. The largest local tail over positions differs from the probability of finding one high bed after searching an unknown number of exposures.

For coherent latent fields also evaluate regional maxima per draw, keeping the two sets of realizations separate for replication checks. Avoid interpreting zero counted exceedances as impossibility. Do not take maxima of independent observation noise across arbitrarily many positions. Locate nearby accepted data, and compare the anomaly descriptively with the frozen surveys' geographic and angular block predictions at actual point observations. Preserve the caveats on opportunistic survey coverage, block dependence and interpretation of estimated thickness.

## Assess influence separately

Prepare a 329-site version appending Chumildén at the settlement as one approximate observation of 0.2 cm. Compare to omission, placement at the broader locality label, and plausible changes to reading or likelihood. Keep extent, volume and predictive evaluation distinct. Any rerun based on the added point is conditional on inclusion and cannot validate it. Reconsider the interpretation on new evidence about position, amount, phases or reworking, regardless of the size or direction of the model residual.

Keep the 15 May deposit on the ship *Aquiles* out of the quantitative land comparison. The original wording in Technical Report 10, §1(c), PDF p. 34, restricts the reported thickness to parts of the vessel. Talcán Island has an occurrence report only.
