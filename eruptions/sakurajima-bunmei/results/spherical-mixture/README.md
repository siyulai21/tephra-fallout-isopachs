# Sakurajima Bunmei (1471–1476), P3 airfall · Spherical mixture

The principal bulk volume is **0.589 km³**, the whole-Earth integral of the median-thickness map. The conditional thickness-band range is **0.418–1.51 km³**. Its endpoints integrate the pointwise 25th and 75th percentiles of latent thickness over Earth. **Numerical warning on the fitted deposit distribution.**

![Sakurajima Bunmei (1471–1476), P3 airfall, Spherical mixture. Full deposit, near the vent and thickness versus square root of cumulative area](deposit.png)

Circles show point thicknesses, including reported lower limits fitted at their stated values. Bounded sites take the colour of their stated limit. The curve counts every patch at or above each thickness. The 4 cm footprint includes 109 of 113 modeled locations. The thickest displayed line is 512 cm and encloses 5 fitted locations. The volume includes fallout beyond the displayed contours. [Median thickness grid](median-grid.npz) · [Thickness and cumulative area](thickness-area.csv) · [Map integral, resolution and source hashes](deposit.json)

The principal map uses the geographic continuation evaluated on all registered eruptions. [Geographic holdouts, structural alternatives and numerical checks](extent/report.json) · [Complete contour decisions](extent/support.json.gz) · [Predictions at withheld observations](extent/heldout.csv.gz)

[Conditional intervals under all eight fixed prior fits](extent/prior-sensitivity.json)

## Earlier continuation and its diagnostics

The following figures and statistics describe the fitted parent and its broader continuation. The principal estimate and its interval appear above.

## What the unobserved directions contribute

| Continuation assumption | Conditional 95% volume interval (km³) |
|---|---:|
| Broad parent continuation | 0.6–1,161.6 |
| Unknown fan, 90° half-thickness angle | 0.5–692.8 |
| Unknown fan, 47° half-thickness angle | 0.5–446.0 |
| Enhanced narrow hidden fan, separate sensitivity | 0.6–987.3 |

The three principal assumptions allow local thickness up to the parent prediction in the same draw. The enhanced-fan sensitivity allows extra ash along a hidden axis. Changing the angular spread of measured reach also changes the inferred mass.

| Angle at which measured reach halves | Conditional 95% volume interval (km³) | Numerical checks |
|---|---:|---|
| 11.25° | 0.4–600.4 | Warning |
| 45° | 0.6–885.6 | Warning |

The median fraction inside the screened measurement footprint is **2.7%**. The median fraction beyond the farthest exact site is **33.8%**. Other mass lies in the intervening gaps and the unmeasured proximal cap. These are sampling classes.

## Prediction and uncertainty

The equal-region held-out log score is **1.804**, compared with 1.765 for the original geometry. Lower scores indicate better predictions. The 95% predictive interval covered **83.8%** of exact held-out thicknesses. Every buffered training fold builds its own bearing support. Censored sites contribute their reported limit events to the score.

Across 14 held-out readings with gap exposure of at least 0.5, mean negative log score was 2.600 for the principal field and 2.283 for its parent. This subset weights individual sites equally.

The shared contour audit identified no qualifying standard-policy band. [Complete decisions and geographic deletions](complete-contour-audit.json)

| Spherical prior | Conditional 95% volume interval (km³) | Numerical checks |
|---|---:|---|
| baseline | 0.5–711.6 | volume draw split warning |
| diffuse tail | 0.5–789.8 | volume draw split warning |
| wide geography | 0.6–2,515.4 | parent sampler warning |
| volume prior shift | 0.5–2,575.3 | Passed |
| one fan | 1.4–87.8 | Passed |
| five fans | 0.5–1,998.5 | volume draw split warning |
| gaussian errors | 0.5–529.9 | Passed |
| diffuse mixture weights | 0.5–4.6 | Passed |

The resolved 1, 10 and 100 cm contour areas passed the split-draw test at 96 parent draws per chain. Sparsely represented or empty contour unions remain unresolved.

All four geographic training fits passed their sampling checks.
The tail and overall scale can remain weakly identified even when numerical checks pass. The reference-amplitude prior induces a prior on retained volume. Reworking, incomplete sampling and source attribution can add uncertainty beyond these conditional intervals.

[Prior sensitivity and mass partition](volume.png) · [Derived-volume chains](sampling.png) · [Numerical report](report.json) · [Held-out sites](heldout_predictions.csv) · [Whole-deposit draws](volume_draws.csv.gz) · [Joint sector and support-class volumes](bearing/baseline.npz) · [Original spherical fit and all attempts](bearing/parent-report.json)

[Thickness and predictive intervals at inspected archives](archive-evidence/README.md)
