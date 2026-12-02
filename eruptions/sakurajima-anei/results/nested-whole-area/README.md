# Sakurajima An-ei (1779–1782), P2 airfall · Bayesian nested whole-area sensitivity

The median-thickness field integrates to **15.3 km³** over Earth. Its conditional 95% interval is **5.8–296.2 km³**. [Map integral and numerical check](median-field.json)

Continuing the fitted slopes freely beyond every sampled isopach rank gives a conditional 95% interval of 8.9–4,260.1 km³. The whole-area fit transfers the remaining-to-interior mass ratios of four independently mapped falls at the same relative thinning. Every accepted training site has exactly the same predicted thickness in these continuations.

The refined profile learns the amount deposited beyond its own thinning break. Its median distal share is 98.8% (conditional 95% 85.0%–99.8%). The thinning break belongs to the deposit and can lie on either side of the outermost measured site.

The 74 accepted rows include 72 exact thicknesses, 0 lower bounds, 0 upper bounds and 2 two-sided intervals.

![Median isopachs and uncertain total area](isopachs.png)

Dashed contours show model predictions. Shading in the area panel gives pointwise conditional 95% limits wherever the lower area is positive. [Whole-Earth map](world.png) · [Complete contour support decisions](support.json)

## Validation

Accepted CSV row 75 (Tatsunokuchi (Takamori)) sets the last sampled isopach rank in 99.9% of complete draws and 99.6% among the largest 5% by volume. Ties split the credit. This identifies where the shape assumes that measured thinning ends. It does not measure the effect of deleting a site. [Attribution to every measured or bounded site](edge-sites.csv)

The independent populations’ upper 95% endpoints ranged from 245.4 to 379.9 km³. The unmodified thinning profile retained a warning and the continued global volume passed. [Population estimates and refinement history](full.json)

The matched geographic score is 2.277. 1/4 training-fold fits passed the population check. The full-fit population check retained a warning. Direct spatial integration passed.

At withheld exact sites, 60/72 measurements fell inside their 95% predictive intervals. The median fraction of a draw’s volume inside the retained exact-site triangles is 0.0%. The median fraction beyond the farthest exact site is 22.9%. Geographic classes describe sampling coverage.

No complete contour band passed the shared support screen. The global estimate remains conditional on unsampled sectors, the unmeasured core and the distal thinning law.

## What contributes to volume

A thickness slab counts the stated slice everywhere the deposit reaches it. The highest slice can occur near or far from the source. Each draw conserves volume across all slices. Each interval describes uncertainty in its own slice.

| Thickness slice (cm) | Conditional 95% volume interval (km³) |
|---|---:|
| 0–0.01 | 0.13–23.40 |
| 0.01–0.1 | 0.85–68.16 |
| 0.1–1 | 3.70–156.06 |
| 1–10 | 0.14–48.62 |
| 10–100 | 0.06–3.95 |
| 100–1000 | 0.00–0.16 |
| >1000 | 0.00–0.00 |

## Prior sensitivity

| Assumption | Conditional 95% volume interval (km³) | Effective draws |
|---|---:|---:|
| baseline | 5.8–296.2 | 49,152 |
| weak profile transfer | 6.5–403.0 | 42,373 |
| broader peak prior | 5.8–290.8 | 48,921 |
| power tail prior 80pct | 5.5–269.3 | 33,432 |
| exponential tail prior 80pct | 5.9–313.7 | 39,253 |
| detached prior 50pct | 5.9–244.8 | 27,696 |
| more distal ash prior | 5.6–284.5 | 48,344 |
| less distal ash prior | 5.9–309.6 | 48,285 |
| distal prior without Santa Maria 1902 | 5.7–258.4 | 31,098 |
| distal prior without Quizapu 1932 | 6.1–328.1 | 44,534 |
| distal prior without Novarupta 1912 | 6.1–328.1 | 44,447 |
| distal prior without Hudson 1991 | 6.1–328.2 | 44,384 |

## Compatibility with fitted bounds

Of 2 documented thickness bounds, 1 had a posterior-predictive probability below 5% under the fitted model. Each bound entered the likelihood once. This check includes field scatter and known measurement error.

| Site or source row | Bound (cm) | Median field (cm) | Probability of observed bound |
|---|---|---:|---:|
| Row 69 | 120–150 | 20.1 | 1.24% |

The numerical report gives the latent and observation probabilities at every fitted bound. A poorly predicted bound identifies a limitation of the fitted thinning geometry or error model.

## Additional distal thinning

Beyond the largest equivalent isopach radius of any training site in a draw, a smooth extra thinning term tests progressive loss of transported ash. The three fixed scenarios reach an additional e-fold of attenuation after one, two or four more sampled radii. All three integrate to the antipode. The same rule is applied to the training sites in each geographic fold.

| Additional range | Conditional 95% volume interval (km³) | Geographic score ↓ |
|---|---:|---:|
| 1 × sampled radius | 5.7–172.4 | 5.858 |
| 2 × sampled radius | 5.7–200.8 | 3.030 |
| 4 × sampled radius | 5.7–236.8 | 2.617 |

The accepted sites give each scenario the same fitted likelihood. The difference in global volume measures sensitivity to the unobserved continuation. [Quadrature and withheld-site checks](distal-taper.json)

The intervals condition on the recorded sampling locations and the specified shape family. Preservation, reworking and the far-field transfer of analogue slopes can introduce additional uncertainty.

[Numerical report and archive probes](report.json) · [Withheld thickness predictions](heldout.csv) · [Geographic training IDs](geographic.json) · [Full posterior](full.npz) · [Per-draw thickness budgets](volume-budget.npz)

[Matched test of the volume assigned to unsupported bearings](bearing-study/README.md)
