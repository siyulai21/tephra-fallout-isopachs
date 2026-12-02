# Laacher See (ca. 13 ka), primary airfall · Bayesian nested whole-area sensitivity

The median-thickness field integrates to **53.9 km³** over Earth. Its conditional 95% interval is **23.4–109.4 km³**. [Map integral and numerical check](median-field.json)

Continuing the fitted slopes freely beyond every sampled isopach rank gives a conditional 95% interval of 28.0–1,002.0 km³. The whole-area fit transfers the remaining-to-interior mass ratios of four independently mapped falls at the same relative thinning. Every accepted training site has exactly the same predicted thickness in these continuations.

The refined profile learns the amount deposited beyond its own thinning break. Its median distal share is 51.4% (conditional 95% 14.9%–84.2%). The thinning break belongs to the deposit and can lie on either side of the outermost measured site.

The 136 accepted rows include 86 exact thicknesses, 0 lower bounds, 3 upper bounds and 47 two-sided intervals.

![Median isopachs and uncertain total area](isopachs.png)

Dashed contours show model predictions. Shading in the area panel gives pointwise conditional 95% limits wherever the lower area is positive. [Whole-Earth map](world.png) · [Complete contour support decisions](support.json)

## Validation

Accepted CSV row 7 (Lac d’Annecy) sets the last sampled isopach rank in 98.5% of complete draws and 98.3% among the largest 5% by volume. Ties split the credit. This identifies where the shape assumes that measured thinning ends. It does not measure the effect of deleting a site. [Attribution to every measured or bounded site](edge-sites.csv)

The independent populations’ upper 95% endpoints ranged from 94.3 to 117.5 km³. The unmodified thinning profile retained a warning and the continued global volume passed. [Population estimates and refinement history](full.json)

The matched geographic score is 1.926. 0/4 training-fold fits passed the population check. The full-fit population check retained a warning. Direct spatial integration passed.

At withheld exact sites, 75/86 measurements fell inside their 95% predictive intervals. The median fraction of a draw’s volume inside the retained exact-site triangles is 10.1%. The median fraction beyond the farthest exact site is 42.4%. Geographic classes describe sampling coverage.

No complete contour band passed the shared support screen. The global estimate remains conditional on unsampled sectors, the unmeasured core and the distal thinning law.

## What contributes to volume

A thickness slab counts the stated slice everywhere the deposit reaches it. The highest slice can occur near or far from the source. Each draw conserves volume across all slices. Each interval describes uncertainty in its own slice.

| Thickness slice (cm) | Conditional 95% volume interval (km³) |
|---|---:|
| 0–0.01 | 0.27–13.88 |
| 0.01–0.1 | 1.60–32.59 |
| 0.1–1 | 5.05–42.60 |
| 1–10 | 7.11–13.26 |
| 10–100 | 6.86–24.88 |
| 100–1000 | 0.09–4.30 |
| >1000 | 0.00–0.00 |

## Prior sensitivity

| Assumption | Conditional 95% volume interval (km³) | Effective draws |
|---|---:|---:|
| baseline | 23.4–109.4 | 49,152 |
| weak profile transfer | 20.8–108.0 | 4,128 |
| broader peak prior | 23.3–109.4 | 49,085 |
| power tail prior 80pct | 22.7–99.5 | 37,370 |
| exponential tail prior 80pct | 26.8–119.2 | 34,976 |
| detached prior 50pct | 21.9–99.8 | 28,463 |
| more distal ash prior | 23.1–116.0 | 44,097 |
| less distal ash prior | 23.6–108.6 | 44,787 |
| distal prior without Santa Maria 1902 | 24.0–98.5 | 35,298 |
| distal prior without Quizapu 1932 | 23.4–112.7 | 47,904 |
| distal prior without Novarupta 1912 | 23.4–113.3 | 47,700 |
| distal prior without Hudson 1991 | 23.3–115.3 | 46,528 |

## Compatibility with fitted bounds

Of 50 documented thickness bounds, 2 had a posterior-predictive probability below 5% under the fitted model. Each bound entered the likelihood once. This check includes field scatter and known measurement error.

| Site or source row | Bound (cm) | Median field (cm) | Probability of observed bound |
|---|---|---:|---:|
| Row 52 | 1.5–2.5 | 29.7 | 1.49% |
| Row 116 | 3.8–4.2 | 3.73 | 4.71% |

The numerical report gives the latent and observation probabilities at every fitted bound. A poorly predicted bound identifies a limitation of the fitted thinning geometry or error model.

## Additional distal thinning

Beyond the largest equivalent isopach radius of any training site in a draw, a smooth extra thinning term tests progressive loss of transported ash. The three fixed scenarios reach an additional e-fold of attenuation after one, two or four more sampled radii. All three integrate to the antipode. The same rule is applied to the training sites in each geographic fold.

| Additional range | Conditional 95% volume interval (km³) | Geographic score ↓ |
|---|---:|---:|
| 1 × sampled radius | 23.3–97.5 | 2.011 |
| 2 × sampled radius | 23.3–102.9 | 1.972 |
| 4 × sampled radius | 23.4–106.6 | 1.942 |

The accepted sites give each scenario the same fitted likelihood. The difference in global volume measures sensitivity to the unobserved continuation. [Quadrature and withheld-site checks](distal-taper.json)

The intervals condition on the recorded sampling locations and the specified shape family. Preservation, reworking and the far-field transfer of analogue slopes can introduce additional uncertainty.

[Numerical report and archive probes](report.json) · [Withheld thickness predictions](heldout.csv) · [Geographic training IDs](geographic.json) · [Full posterior](full.npz) · [Per-draw thickness budgets](volume-budget.npz)

[Matched test of the volume assigned to unsupported bearings](bearing-study/README.md)
