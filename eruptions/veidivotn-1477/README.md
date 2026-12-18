# Veiðivötn, 1477 CE

**Eruption age** 1477 CE · **Mapped fallout** Basaltic primary fallout across units. [Dating reference](https://doi.org/10.1007/s00445-026-01966-w)

The median map gives **7.57 km³ of bulk basaltic fall**. This reconstruction is provisional. It spreads thin ash more widely than the published contours but assigns much less volume to thick fallout. About 45% of the integral lies beyond the farthest field site. Removing just two discontinuous beds increases the area inside 10 cm by 72%. The separate silicic fall, lava and reworked material lie outside this estimate.

## Principal thickness dataset

| Accepted sites | Measurements | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 43 | 21 | 5 | 2 | 15 |

Payet–Clerc et al. (2026) describe up to 32 layers near the fissure. Their Table S.1 reports the basaltic deposit by section. We use 35 of those sections, four southern soil profiles, three Askja logs and one northern excavation. Five incomplete sections enter at their reported minima. The survey extends 5.48–278.50 km from the authors’ effective source on the 28 km explosive segment. The [field audit](../../data/audits/veidivotn-1477/README.md) explains why an ambiguous minimum at section 6 stays outside the fit.

[Observation atlas and site index](observations/README.md) · [Reported CSV](../../data/inputs/veidivotn-1477-payet-clerc-2026-reported.csv) · [Fitting CSV](../../data/inputs/veidivotn-1477-payet-clerc-2026-fitting.csv) · [Table and map checks](../../data/audits/veidivotn-1477/READINGS.md)

## Volumes and geographic prediction

The pointwise quartile maps integrate to 4.36 and 14.3 km³. Coherent volume draws give a conditional 95% interval of **3.67–56.5 km³**. This range assumes a particular source and interpretation of the beds. Erosion, missing layers and the choice of a single point along the fissure can all affect the field.

The mean geographic negative log score is 2.126. Equal-block 95% coverage is 83.3% for points including minima. On the 21 measurements alone the score is 1.852 and coverage is 84.4%. The intervals miss sections 5 and 10 in separate blocks. With its block held out, section 5 has a predicted bed median of 9.05 cm against a measured 550 cm. The five minima score 1.632 as exceedances.

[Volume and validation table](results/principal-volumes.csv) · [Fit diagnostics](results/wrapped-angular-covariance/report.json) · [Held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Sensitivity and evidence](../../data/audits/veidivotn-1477/RESULTS.md)

## Isopachs at three scales

![Basaltic fall from Veiðivötn across Iceland at three scales](results/wrapped-angular-covariance/deposit.png)

The 1 cm contour encloses 41 of 43 records. Only one fitted site shares the 256 cm footprint with the source. The median field cannot reproduce the contrast between 8–12 cm at 29-08-06 and 0.6–1.5 cm at C117, just 2.87 km apart. [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Additional sites and published contour comparison](../../data/audits/veidivotn-1477/comparison.png)

## Thickness–√area extrapolations

![Thickness and area of the basaltic fall with fitted thinning curves](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 7.57 |
| Multi-segment exponential | 4.36 |
| Power law | 46.7 |
| Weibull, scale unidentified | 46.7 |

Sixteen contour ranks from 45.25 to 3.36 cm pass the survey-majority rule. The power-law tail diverges on an infinite plane. Even with an Earth cutoff it contributes 43.9 km³ beyond the last fitted rank. The Weibull fit approaches that same power law with no identified length scale. Treat these as a single extrapolation failure. The [published bulk estimate](https://doi.org/10.1007/s00445-026-01966-w) of 10.8 ± 0.5 km³ uses overlapping evidence and different isopachs. [Selected contours](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Extrapolation diagnostics](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)
