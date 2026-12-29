# What controls the El Reventador estimate?

[Field evidence](README.md) · [Isopachs and validation](../../../eruptions/reventador-2002/README.md) · [Design](DESIGN.md) · [16 fits](sensitivity.csv) · [192 site checks](site-checks.csv) · [Reproduce](DISTAL.md#reproduction)

**The exponential tail reduces the estimated volume by 5.3%. The nearest station changes it much more.** Publish the 3–6 November preserved layer provisionally. Only three reports constrain the inner 50 km, which accounts for 70.9% of the fitted volume. Early fallout, rain and gaps near the vent make the final event volume particularly uncertain.

![Loose, observed and wet thicknesses react differently to removing three reports. The fitted wet contours span less area at 3 to 20 mm. Both forecasts overpredict all 14 outer measurements.](comparison.png)

## What the measurements support

Volumes below are integrals of the pointwise median, in **million m³ of bulk ash**. All 16 regional numerical checks passed. The [registered case](../../../eruptions/reventador-2002/README.md) uses the standard grid, giving 84.354. The finer quadrature used for all [paired runs](ROSTER.md) gives 84.389. Across these runs changing quadrature changed volumes by less than 0.007% and 1 cm areas by less than 0.30%. These small numerical differences say little about geological uncertainty. Conditional 95% limits from coherent draws on the main case span roughly 43 to 1,179 million m³.

| Sites used | As observed | Loose | Rain compacted |
| --- | ---: | ---: | ---: |
| A1 including S1–3, 67 | 80.40 | 87.54 | 45.22 |
| A1 without S1–3, 64 | 108.55 | 147.36 | 137.98 |

Omitting **S2 alone** from the 68-site principal fit raises volume from 84.39 to **150.35**. Inside 20 km it rises from 31.42 to 87.75. Yet at S2 itself, 7.76 km southeast of the vent, the fitted median drops from 4.11 to 0.50 mm. A single report can constrain both the shape and the extrapolation of a sparsely sampled plume. The 3 mm area changes by only 0.1%. Keep the attributed 4 mm. Seek the original time, coordinate zone, measurement protocol and neighbouring sections, particularly east of the vent. Discarding a site because it changes the result would bias the reconstruction.

| Change from principal | Volume | 3 mm area change | 10 mm area change | Probes changing at least twofold, of 12 |
| --- | ---: | ---: | ---: | ---: |
| Omit first day | 139.94 | −1% | +12% | 4 |
| Omit S2 | 150.35 | 0% | +9% | 1 |
| Omit S36 and S68 | 77.97 | −2% | −6% | 0 |
| Omit both upper limits | 86.36 | 0% | −2% | 0 |
| Omit maximum S53 | 76.52 | −1% | −5% | 0 |
| Omit last traverse | 47.49 | −5% | −37% | 1 |
| Add late ice pit | 66.57 | +46% | +23% | 3 |

The first day, S2, the last traverse and the ice pit clear the design's 10% volume threshold. None of the other three omissions here crosses any threshold. Removing the airport alone yields the 67-site raw case, below all three thresholds too. Standardizing the same 67 sites to loose or wet changes both contour areas by over 25% relative to raw. Site selection can almost erase the difference between those states. Timing, rain and location are confounded. Decline pooling these states or promoting the ice pit.

## A discrepancy in the wet correction

In [Le Pennec et al. (2026)](https://doi.org/10.1016/j.jsames.2026.105997), compare Table 1 notes d–e, Appendix A1 and A3. For fully wet sites, take raw depth *x* in mm as rain-compacted depth. The printed loose relation *U* = 3.8316 *x*^0.6773 reproduces just **2 of 35** loose entries within 0.05 mm. Trying 0.6673 after inspection reproduces all 35 and their paired rain depths *R* = 0.13905 *U*^1.47185. Holding raw values and the other coefficients fixed, the rounding intervals intersect between 0.66725179 and 0.66730034 (rounded outward). With *U* = *x*(1 + *f*/0.60) elsewhere, where *f* is the wet fraction from 0 to 1, the trial reproduces both columns at all 65 measured sites.

[Check each conversion](compaction.csv). The printed variant gives 89.9 and 46.5 million m³, about 2.7% higher than the tabulated loose and rain runs. This suggests a possible transcription or coefficient discrepancy. It cannot establish what calculation the investigators intended. Preserve their tables and use observed depth for the main estimate. Also check the repeated S32 label against S34 (10.6 mm) and the crowded Fig. 7b labels around S26–28 against A1 (2.7, 5.3 and 5.0 mm) before reusing the drawings.

## Does exponential extrapolation explain the published volume?

On the principal median field the [standard volume comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/reventador-2002/results/wrapped-angular-covariance/volume-methods/volume-methods.csv) retains 69.845 million m³ inside the 3.536 mm contour. Outside it the direct integral gives **14.509**, the fitted exponential **10.012**. This removes 31% of the thin contribution and reduces the whole to 79.857. That numerical resemblance to the paper's final 80 is misleading.

The authors use rain-compacted contours (section 5.5, Figs. 7–8 and Table 3). They report 62 with one exponential and 71 with a break at 20 mm. A 15% allowance based on analogous deposits for missing eastern and proximal material brings the latter to roughly 80. Exclude the separate 55 attributed to pyroclastic currents. Our map already extends across the unsurveyed sectors. Adding another allowance would risk counting them twice.

| Rain-compacted area (km²) | 3 mm | 10 mm | 20 mm | 40 mm |
| --- | ---: | ---: | ---: | ---: |
| Table 3 | 4,312 | 1,799 | 848 | 188 |
| Median fit on A1 | 2,485 | 1,008 | 533 | 227 |

Use the [same four levels and regression](laws.csv) on each set. With *x* = √area in km and thickness in mm, fit log(*T*) = *c* − *kx* by ordinary least squares. Integrating with respect to area gives 0.002 exp(*c*) / *k*² million m³ on the plane. For the portion beyond *x₀*, multiply by exp(−*kx₀*)(1 + *kx₀*). To anchor the continuation at 3 mm, replace exp(*c* − *kx₀*) by 3 in the tail.

The common fit gives **65.65 vs 41.64**. Keeping the wet model core and replacing only its sub-3 mm tail changes 8.31 to 5.15. The contour areas already differ enough to outweigh this tail effect. Four levels cannot reproduce the paper's six-level calculation. The digitized evidence, compaction model, missing sectors and hand-drawn interpolation remain entangled. Treat this as a diagnostic comparison with a shared source.

## Can the thinner tail predict unseen beds?

On the same [14 measured outer beds](forecasts.csv), mean negative log score for a preserved-bed prediction is 5.582 nats when withholding the outer sites together, versus 1.164 with geographic blocks. All 14 score worse. Twelve fall below the distal 2.5th percentile versus one geographically. S9, S6, S47, S8 and S7 account for 69% of the net difference. This materially shifts the [36-eruption comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/README.md#does-one-eruption-change-the-comparison).

After seeing that failure we tested a [training-only continuation](DISTAL.md). Among 14 measurements it lowers mean absolute log error from **1.198 to 1.057**. Six improve, eight retain the core prediction. All 14 remain too thick. Both median maps also miss both limits and the airport interval. This is the opposite direction from [Novarupta](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/distal-tails/README.md). The registered scores evaluate predictive distributions. The continuation test evaluates point predictions only. Keep both results for development. Defer changing the estimator until tests on fresh deposits distinguish the thinning law from uneven survey coverage and weather.
