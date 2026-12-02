# Sakurajima Bunmei (1471–1476), P3 airfall · Bayesian nested whole-area sensitivity

The median-thickness field integrates to **0.773 km³** over Earth. Its conditional 95% interval is **0.6–2.8 km³**. [Map integral and numerical check](median-field.json)

Continuing the fitted slopes freely beyond every sampled isopach rank gives a conditional 95% interval of 0.7–3.3 km³. The whole-area fit transfers the remaining-to-interior mass ratios of four independently mapped falls at the same relative thinning. Every accepted training site has exactly the same predicted thickness in these continuations.

The refined profile learns the amount deposited beyond its own thinning break. Its median distal share is 75.1% (conditional 95% 55.8%–91.6%). The thinning break belongs to the deposit and can lie on either side of the outermost measured site.

The 113 accepted rows include 105 exact thicknesses, 0 lower bounds, 3 upper bounds and 5 two-sided intervals.

![Median isopachs and uncertain total area](isopachs.png)

Dashed contours show model predictions. Shading in the area panel gives pointwise conditional 95% limits wherever the lower area is positive. [Whole-Earth map](world.png) · [Complete contour support decisions](support.json)

## Validation

Accepted CSV row 34 (松元遺跡) sets the last sampled isopach rank in 71.0% of complete draws and 16.3% among the largest 5% by volume. Ties split the credit. This identifies where the shape assumes that measured thinning ends. It does not measure the effect of deleting a site. [Attribution to every measured or bounded site](edge-sites.csv)

The independent populations’ upper 95% endpoints ranged from 1.8 to 3.5 km³. The unmodified thinning profile passed and the continued global volume passed. [Population estimates and refinement history](full.json)

The matched geographic score is 1.756. 1/4 training-fold fits passed the population check. The full-fit population check passed. Direct spatial integration passed.

At withheld exact sites, 90/105 measurements fell inside their 95% predictive intervals. The median fraction of a draw’s volume inside the retained exact-site triangles is 3.1%. The median fraction beyond the farthest exact site is 7.8%. Geographic classes describe sampling coverage.

No complete contour band passed the shared support screen. The global estimate remains conditional on unsampled sectors, the unmeasured core and the distal thinning law.

## What contributes to volume

A thickness slab counts the stated slice everywhere the deposit reaches it. The highest slice can occur near or far from the source. Each draw conserves volume across all slices. Each interval describes uncertainty in its own slice.

| Thickness slice (cm) | Conditional 95% volume interval (km³) |
|---|---:|
| 0–0.01 | 0.00–0.22 |
| 0.01–0.1 | 0.01–0.31 |
| 0.1–1 | 0.07–0.67 |
| 1–10 | 0.23–1.25 |
| 10–100 | 0.17–0.58 |
| 100–1000 | 0.06–0.30 |
| >1000 | 0.00–0.05 |

## Prior sensitivity

| Assumption | Conditional 95% volume interval (km³) | Effective draws |
|---|---:|---:|
| baseline | 0.6–2.8 | 24,576 |
| weak profile transfer | 0.6–2.9 | 10,713 |
| broader peak prior | 0.6–2.8 | 24,322 |
| power tail prior 80pct | 0.7–2.6 | 18,147 |
| exponential tail prior 80pct | 0.6–3.0 | 17,995 |
| detached prior 50pct | 0.7–2.8 | 14,023 |
| more distal ash prior | 0.6–3.1 | 22,747 |
| less distal ash prior | 0.6–2.8 | 24,258 |
| distal prior without Santa Maria 1902 | 0.6–2.4 | 20,071 |
| distal prior without Quizapu 1932 | 0.6–2.9 | 24,543 |
| distal prior without Novarupta 1912 | 0.6–2.9 | 24,528 |
| distal prior without Hudson 1991 | 0.6–2.9 | 24,374 |

## Compatibility with fitted bounds

Of 8 documented thickness bounds, 0 had a posterior-predictive probability below 5% under the fitted model. Each bound entered the likelihood once. This check includes field scatter and known measurement error.

The numerical report gives the latent and observation probabilities at every fitted bound. A poorly predicted bound identifies a limitation of the fitted thinning geometry or error model.

## Additional distal thinning

Beyond the largest equivalent isopach radius of any training site in a draw, a smooth extra thinning term tests progressive loss of transported ash. The three fixed scenarios reach an additional e-fold of attenuation after one, two or four more sampled radii. All three integrate to the antipode. The same rule is applied to the training sites in each geographic fold.

| Additional range | Conditional 95% volume interval (km³) | Geographic score ↓ |
|---|---:|---:|
| 1 × sampled radius | 0.6–2.4 | 1.763 |
| 2 × sampled radius | 0.6–2.5 | 1.756 |
| 4 × sampled radius | 0.6–2.6 | 1.756 |

The accepted sites give each scenario the same fitted likelihood. The difference in global volume measures sensitivity to the unobserved continuation. [Quadrature and withheld-site checks](distal-taper.json)

The intervals condition on the recorded sampling locations and the specified shape family. Preservation, reworking and the far-field transfer of analogue slopes can introduce additional uncertainty.

[Numerical report and archive probes](report.json) · [Withheld thickness predictions](heldout.csv) · [Geographic training IDs](geographic.json) · [Full posterior](full.npz) · [Per-draw thickness budgets](volume-budget.npz)

[Matched test of the volume assigned to unsupported bearings](bearing-study/README.md)
