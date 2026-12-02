# Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall · Spherical mixture

The principal bulk volume is **674 km³**, the whole-Earth integral of the median-thickness map. The conditional thickness-band range is **385–1.31e+03 km³**. Its endpoints integrate the pointwise 25th and 75th percentiles of latent thickness over Earth. **Numerical warning on the fitted deposit distribution.**

![Campanian Ignimbrite (ca. 39.9 ka), Y-5 airfall, Spherical mixture. Full deposit, near the vent and thickness versus square root of cumulative area](deposit.png)

Circles show point thicknesses, including reported lower limits fitted at their stated values. Bounded sites take the colour of their stated limit. The curve counts every patch at or above each thickness. The 1 cm footprint includes 127 of 128 modeled locations. The thickest displayed line is 1024 cm and encloses 1 fitted locations. The volume includes fallout beyond the displayed contours. [Median thickness grid](median-grid.npz) · [Thickness and cumulative area](thickness-area.csv) · [Map integral, resolution and source hashes](deposit.json)

The principal map uses the geographic continuation evaluated on all registered eruptions. [Geographic holdouts, structural alternatives and numerical checks](extent/report.json) · [Complete contour decisions](extent/support.json.gz) · [Predictions at withheld observations](extent/heldout.csv.gz)

[Conditional intervals under all eight fixed prior fits](extent/prior-sensitivity.json)

## Earlier continuation and its diagnostics

The following figures and statistics describe the fitted parent and its broader continuation. The principal estimate and its interval appear above.

## What the unobserved directions contribute

| Continuation assumption | Conditional 95% volume interval (km³) |
|---|---:|
| Broad parent continuation | 864.8–23,054.0 |
| Unknown fan, 90° half-thickness angle | 677.9–12,929.3 |
| Unknown fan, 47° half-thickness angle | 589.9–9,452.2 |
| Enhanced narrow hidden fan, separate sensitivity | 736.8–23,089.3 |

The three principal assumptions allow local thickness up to the parent prediction in the same draw. The enhanced-fan sensitivity allows extra ash along a hidden axis. Changing the angular spread of measured reach also changes the inferred mass.

| Angle at which measured reach halves | Conditional 95% volume interval (km³) | Numerical checks |
|---|---:|---|
| 11.25° | 456.7–15,212.2 | Passed |
| 45° | 774.4–17,438.8 | Passed |

The median fraction inside the screened measurement footprint is **1.6%**. The median fraction beyond the farthest exact site is **7.1%**. Other mass lies in the intervening gaps and the unmeasured proximal cap. These are sampling classes.

## Prediction and uncertainty

The equal-region held-out log score is **2.028**, compared with 2.096 for the original geometry. Lower scores indicate better predictions. The 95% predictive interval covered **85.8%** of exact held-out thicknesses. Every buffered training fold builds its own bearing support. Censored sites contribute their reported limit events to the score.

Across 44 held-out readings with gap exposure of at least 0.5, mean negative log score was 1.708 for the principal field and 1.808 for its parent. This subset weights individual sites equally.

The shared contour audit identified no qualifying standard-policy band. [Complete decisions and geographic deletions](complete-contour-audit.json)

| Spherical prior | Conditional 95% volume interval (km³) | Numerical checks |
|---|---:|---|
| baseline | 637.3–16,379.1 | parent sampler warning |
| diffuse tail | 656.9–13,872.8 | parent sampler warning |
| wide geography | 738.5–70,656.0 | parent sampler warning |
| volume prior shift | 687.7–64,242.3 | parent sampler warning |
| one fan | 3,811.6–43,457,110.1 | volume draw split warning |
| five fans | 496.5–63,380.9 | parent sampler warning |
| gaussian errors | 618.5–15,677.1 | parent sampler warning |
| diffuse mixture weights | 575.2–4,655.0 | Passed |

At 384 parent draws per chain, the following resolved contour areas still differed by at least 10% between draw halves: SW 10 cm (16%), S 100 cm (15%), SW 100 cm (15%).

Geographic folds with sampling warnings (numbered from one) include 2, 4.
The tail and overall scale can remain weakly identified even when numerical checks pass. The reference-amplitude prior induces a prior on retained volume. Reworking, incomplete sampling and source attribution can add uncertainty beyond these conditional intervals.

[Prior sensitivity and mass partition](volume.png) · [Derived-volume chains](sampling.png) · [Numerical report](report.json) · [Held-out sites](heldout_predictions.csv) · [Whole-deposit draws](volume_draws.csv.gz) · [Joint sector and support-class volumes](bearing/baseline.npz) · [Original spherical fit and all attempts](bearing/parent-report.json)

[Thickness and predictive intervals at inspected archives](archive-evidence/README.md)
