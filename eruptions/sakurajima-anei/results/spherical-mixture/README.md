# Sakurajima An-ei (1779–1782), P2 airfall · Spherical mixture

The principal bulk volume is **7.13 km³**, the whole-Earth integral of the median-thickness map. The conditional thickness-band range is **3.08–23.7 km³**. Its endpoints integrate the pointwise 25th and 75th percentiles of latent thickness over Earth.

![Sakurajima An-ei (1779–1782), P2 airfall, Spherical mixture. Full deposit, near the vent and thickness versus square root of cumulative area](deposit.png)

Each circle shows a measurement. Bounded sites take the colour of their stated limit. The curve counts every patch at or above each thickness. The 1 cm footprint includes 72 of 74 modeled locations. The thickest displayed line is 128 cm and encloses 5 fitted locations. The volume includes fallout beyond the displayed contours. [Median thickness grid](median-grid.npz) · [Thickness and cumulative area](thickness-area.csv) · [Map integral, resolution and source hashes](deposit.json)

The principal map uses the geographic continuation evaluated on all registered eruptions. [Geographic holdouts, structural alternatives and numerical checks](extent/report.json) · [Complete contour decisions](extent/support.json.gz) · [Predictions at withheld observations](extent/heldout.csv.gz)

[Conditional intervals under all eight fixed prior fits](extent/prior-sensitivity.json)

## Earlier continuation and its diagnostics

The following figures and statistics describe the fitted parent and its broader continuation. The principal estimate and its interval appear above.

## What the unobserved directions contribute

| Continuation assumption | Conditional 95% volume interval (km³) |
|---|---:|
| Broad parent continuation | 9.4–13,051.2 |
| Unknown fan, 90° half-thickness angle | 7.4–7,993.4 |
| Unknown fan, 47° half-thickness angle | 6.4–5,348.6 |
| Enhanced narrow hidden fan, separate sensitivity | 8.2–12,258.6 |

The three principal assumptions allow local thickness up to the parent prediction in the same draw. The enhanced-fan sensitivity allows extra ash along a hidden axis. Changing the angular spread of measured reach also changes the inferred mass.

| Angle at which measured reach halves | Conditional 95% volume interval (km³) | Numerical checks |
|---|---:|---|
| 11.25° | 4.6–7,681.8 | Passed |
| 45° | 8.8–10,677.1 | Warning |

The median fraction inside the screened measurement footprint is **0.0%**. The median fraction beyond the farthest exact site is **34.4%**. Other mass lies in the intervening gaps and the unmeasured proximal cap. These are sampling classes.

## Prediction and uncertainty

The equal-region held-out log score is **2.341**, compared with 2.319 for the original geometry. Lower scores indicate better predictions. The 95% predictive interval covered **87.5%** of exact held-out thicknesses. Every buffered training fold builds its own bearing support. Censored sites contribute their reported limit events to the score.

Across 4 held-out readings with gap exposure of at least 0.5, mean negative log score was 1.587 for the principal field and 1.230 for its parent. This subset weights individual sites equally.

The shared contour audit identified no qualifying standard-policy band. [Complete decisions and geographic deletions](complete-contour-audit.json)

| Spherical prior | Conditional 95% volume interval (km³) | Numerical checks |
|---|---:|---|
| baseline | 7.3–8,593.5 | Passed |
| diffuse tail | 7.1–7,316.9 | Passed |
| wide geography | 10.6–32,487.5 | Passed |
| volume prior shift | 7.8–16,960.9 | Passed |
| one fan | 54.5–40,707,963.1 | volume draw split warning |
| five fans | 7.6–8,894.5 | Passed |
| gaussian errors | 5.8–7,725.7 | Passed |
| diffuse mixture weights | 4.0–574.7 | parent sampler, volume draw split warning |

At 384 parent draws per chain, the following resolved contour areas still differed by at least 10% between draw halves: Earth 1 cm (11%), SE 1 cm (55%), S 1 cm (24%), W 1 cm (20%), NW 1 cm (10%).

All four geographic training fits passed their sampling checks.
The tail and overall scale can remain weakly identified even when numerical checks pass. The reference-amplitude prior induces a prior on retained volume. Reworking, incomplete sampling and source attribution can add uncertainty beyond these conditional intervals.

[Prior sensitivity and mass partition](volume.png) · [Derived-volume chains](sampling.png) · [Numerical report](report.json) · [Held-out sites](heldout_predictions.csv) · [Whole-deposit draws](volume_draws.csv.gz) · [Joint sector and support-class volumes](bearing/baseline.npz) · [Original spherical fit and all attempts](bearing/parent-report.json)

[Thickness and predictive intervals at inspected archives](archive-evidence/README.md)
