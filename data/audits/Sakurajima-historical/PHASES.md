# Two historical Sakurajima sequences at Kurokami

**Current primary survey** · [114 sites and holdout scores](../../../eruptions/sakurajima-bunmei/README.md) · [Three-scale map](../../../eruptions/sakurajima-bunmei/results/angular-reach+regional-flanks/deposit.png)

The section survey now supplies the catalogue fit. Earlier comparisons below retain their original targets and methods.

The same excavation preserves five measurable Bunmei beds with a damaged top and three An-ei units between soils. Keep the beds separate within each eruption. The older maps describe undivided deposits at most other localities.

[Bunmei beds](../../inputs/sakurajima-bunmei-phases.csv) · [Expanded Bunmei survey](../../inputs/sakurajima-bunmei-expanded-reported.csv) · [Fitting input](../../inputs/sakurajima-bunmei-expanded-fitting.csv) · [Map](https://github.com/siyulai21/tephra-fallout-isopachs/blob/40203191a713f92ce585822ab29791720e17dcb7/eruptions/sakurajima-bunmei/results/expanded-transport-trend.png) · [An-ei beds](../../inputs/sakurajima-anei-phases.csv)

## The KURP excavation

[Tsutsui et al. (2025), DPRI Annuals 68B, pp. 118–121, Figs. 1b and 3–5](https://www.dpri.kyoto-u.ac.jp/nenpo/no68/ronbunB/a68b0p14.pdf). Use the [An-ei excavation fix](anei/README.md) at 130.7015° E, 31.5837° N. The independent, older mapped P3-L61 position lies about 0.49 km away. Keep the new excavation separate.

| Sequence | Beds from base to top, cm | Interpretation |
|---|---|---|
| Bunmei P3 | Lower pumice 80, lower ash 4–8, middle pumice 18–25, upper ash 1–2, upper pumice 15–30 | The lower pumice has two gradings within one thickness. The upper bed is poorly preserved (p. 121). Use ≥118 cm for the sequence. |
| An-ei P2 | Lower 40, middle 30, upper 30 | Bounding soils support a complete local 100 cm package. The three bed rows replace the undivided record in the companion only. |

The surviving P3 beds sum to 118–145 cm. Omit the 20 cm reworked sand and avoid duplicating the approximate 150 cm description or borrowing the photographed metre near lava. The original An-ei reported and fitting inputs already include KURP.

## Evidence checked on 24 December 2026

* Reviewed the [historical station ledgers](README.md) and [An-ei follow-up](anei/README.md), including excavation, field-guide and Tsukui document readings. [Ikuta et al., pp. 92–94](https://doi.org/10.5575/geosoc.2016.0003) describe P3 at 2013112701 (20–40 cm), 2013112602 (at least 30 cm) and 2013112601 (10–20 cm). The locations overlap the P3-L39, A24-YUN and A24-NAG survey areas respectively. Withhold extra weights pending independent station ties.
* [Nishihara et al. (2022)](https://doi.org/10.3389/feart.2022.988373), Fig. 3B against S2 I9/I10 and H13/H15/H17, shows bounding contacts. I26 explicitly exceeds 250 cm and is partial. K68-050 records P2 as horizon 5 bounded by 4 and 6.
* Kuwae et al. (2007), Table 1 and Fig. 2, Kagoshima Bay Kg1. Kg1-6 spans 158.5–166.5 cm and includes its 1 cm pumice-rich part. Kg1-4 spans 63–67 cm. Keep the two locally complete, undifferentiated beds distinct from turbidites Kg1-2/3. Their internal pulse ties remain unknown.
* For unmapped bed divisions within 10 km retain the P2 or P3 bulk label. More distant unpartitioned packages use the distal label. Neither convention asserts intact contacts or assigns the fall to an individual pulse. Verified local totals with no internal split appear once.

Bunmei has 118 readings at 114 sections (3 complete, 2 partial, 109 unresolved). An-ei has 99 readings at 97 sections (6 complete, 91 unresolved). Capturing only the thickness at a named locality usually leaves the contacts unverified.

## Effect of adding KURP to Bunmei

[Reproduce](../../README.md) with `sakurajima-bunmei`. Transport-trend median-map volume moves from 0.58207 to **0.58139 km³**. Integrating the two pointwise quartile maps gives 0.36005 and 1.03132 km³. These integrals are separate map summaries. The exponential, power and Weibull laws give 0.376, 7.958 and 0.984 km³. The long power tail is poorly constrained.

Geographic log loss across 104 measurements moves from 1.4688 to 1.4696. Nominal 95% coverage stays low at 88.75%. Geographic minimum loss moves from 2.7037 to 1.6848 with two minima instead of one. Quadrant and distal measured losses move from 1.8419 to 1.8457 and 1.1436 to 1.1444, with coverage of 97.62% and 100%. The new minimum enters the fit at its lower endpoint. There is no change to the signed P3 or P2 fit.

For comparison, gap thinning on the expanded input gives a median integral of 0.58122 km³ versus 0.58190 originally. The quartile-map integrals are 0.35995 and 1.03101 km³. Geographic loss rises from 1.5167 to 1.5185, with 86.89% coverage and minimum loss 1.8400. Quadrant and distal losses are 1.8762 and 1.1444, with 97.62% and 100% coverage. The exponential, power and Weibull estimates are 0.375, 7.976 and 0.979 km³. Use `--model angular-reach+gap-thinning` in a fresh directory.
