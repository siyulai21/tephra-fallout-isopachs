# Laacher See (ca. 13 ka), primary airfall · Spherical mixture

The principal bulk volume is **27.8 km³**, the whole-Earth integral of the median-thickness map. The conditional thickness-band range is **18.7–42.1 km³**. Its endpoints integrate the pointwise 25th and 75th percentiles of latent thickness over Earth.

![Laacher See (ca. 13 ka), primary airfall, Spherical mixture. Full deposit, near the vent and thickness versus square root of cumulative area](deposit.png)

Circles show point thicknesses, including reported lower limits fitted at their stated values. Bounded sites take the colour of their stated limit. The curve counts every patch at or above each thickness. The 1 cm footprint includes 66 of 136 modeled locations. The thickest displayed line is 256 cm and encloses 7 fitted locations. The volume includes fallout beyond the displayed contours. [Median thickness grid](median-grid.npz) · [Thickness and cumulative area](thickness-area.csv) · [Map integral, resolution and source hashes](deposit.json)

The principal map uses the geographic continuation evaluated on all registered eruptions. [Geographic holdouts, structural alternatives and numerical checks](extent/report.json) · [Complete contour decisions](extent/support.json.gz) · [Predictions at withheld observations](extent/heldout.csv.gz)

[Conditional intervals under all eight fixed prior fits](extent/prior-sensitivity.json)

## Earlier continuation and its diagnostics

The following figures and statistics describe the fitted parent and its broader continuation. The principal estimate and its interval appear above.

## What the unobserved directions contribute

| Continuation assumption | Conditional 95% volume interval (km³) |
|---|---:|
| Broad parent continuation | 24.4–1,215.7 |
| Unknown fan, 90° half-thickness angle | 22.0–776.6 |
| Unknown fan, 47° half-thickness angle | 20.9–596.7 |
| Enhanced narrow hidden fan, separate sensitivity | 23.7–1,063.7 |

The three principal assumptions allow local thickness up to the parent prediction in the same draw. The enhanced-fan sensitivity allows extra ash along a hidden axis. Changing the angular spread of measured reach also changes the inferred mass.

| Angle at which measured reach halves | Conditional 95% volume interval (km³) | Numerical checks |
|---|---:|---|
| 11.25° | 20.1–693.4 | Passed |
| 45° | 23.6–1,011.7 | Passed |

The median fraction inside the screened measurement footprint is **11.3%**. The median fraction beyond the farthest exact site is **9.9%**. Other mass lies in the intervening gaps and the unmeasured proximal cap. These are sampling classes.

## Prediction and uncertainty

The equal-region held-out log score is **1.714**, compared with 1.683 for the original geometry. Lower scores indicate better predictions. The 95% predictive interval covered **95.3%** of exact held-out thicknesses. Every buffered training fold builds its own bearing support. Censored sites contribute their reported limit events to the score.

Across 30 held-out readings with gap exposure of at least 0.5, mean negative log score was 1.739 for the principal field and 1.630 for its parent. This subset weights individual sites equally.

The shared contour audit identified no qualifying standard-policy band. [Complete decisions and geographic deletions](complete-contour-audit.json)

| Spherical prior | Conditional 95% volume interval (km³) | Numerical checks |
|---|---:|---|
| baseline | 22.1–819.8 | Passed |
| diffuse tail | 23.4–820.3 | volume draw split warning |
| wide geography | 22.5–1,050.4 | Passed |
| volume prior shift | 22.6–1,267.7 | Passed |
| one fan | 71.5–13,738.9 | Passed |
| five fans | 22.9–1,631.5 | Passed |
| gaussian errors | 19.0–1,558.3 | volume draw split warning |
| diffuse mixture weights | 21.5–137.7 | Passed |

The resolved 1, 10 and 100 cm contour areas passed the split-draw test at 384 parent draws per chain. Sparsely represented or empty contour unions remain unresolved.

All four geographic training fits passed their sampling checks.
The tail and overall scale can remain weakly identified even when numerical checks pass. The reference-amplitude prior induces a prior on retained volume. Reworking, incomplete sampling and source attribution can add uncertainty beyond these conditional intervals.

[Prior sensitivity and mass partition](volume.png) · [Derived-volume chains](sampling.png) · [Numerical report](report.json) · [Held-out sites](heldout_predictions.csv) · [Whole-deposit draws](volume_draws.csv.gz) · [Joint sector and support-class volumes](bearing/baseline.npz) · [Original spherical fit and all attempts](bearing/parent-report.json)

[Thickness and predictive intervals at inspected archives](archive-evidence/README.md)
