# Field interpretation and independent checks

[Design](PLAN.md) · [Pre-fit supplement](CONTROL.md) · [Field audit](../../../data/audits/vesuvius-pollena-472/README.md)

## What the columns support

**Source and credit.** Mauro A. Di Vito, Ilaria Rucco, Sandro de Vita, Domenico M. Doronzo, Marina Bisson and Elena Zanella (2024), [Field data collected from pyroclastic and lahar deposits of the 472 AD (Pollena) and 1631 Vesuvius eruptions](https://doi.org/10.5281/zenodo.10814860), Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [original files](../../../data/sources/vesuvius-pollena-472/README.md) and the [paper](https://doi.org/10.5194/se-15-405-2024). We use the repository's conversion and site selection, recenter the UTM positions, assign groups, hide parts of readings and calculate forecasts and scores. This experiment uses no value from a contour.

On 18 December 2026 UTC two readers separately examined the paper or the workbook with metadata. Both used the [reading guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md) at the starting revision, private scratch space, one thread and an eight-minute limit each. Each recorded the design and original answer before comparison, without access to earlier results. The director had seen those results. The checks below are reproducible from public inputs. The private notes themselves may not persist. All digests are SHA-256.

- **Paper only.** Which in-place units make up primary fallout at a section? Require explicit depositional evidence. The publisher PDF `cde7af1fbb55f2100ba1073f13c229fd478e8dc9e68ab33acbab0b1317bf3fd6` supports combining the main fall and later airborne ash where distinct. Section 4.1.1 and Fig. 5, p. 412, include final ash over coarse fall or directly on the ground. In Appendix C1, pp. 426–427, main package a already contains interbedded ash. Fine cap b can have suffered erosion. Appendix C2, p. 428, describes ash without coarse fall. C3 explicitly interprets co-ignimbritic ash as airborne. Exclude material emplaced directly by currents and the lahars. First reading `e9400863e8ccc23f107a410a02600b08e26bce8664ab618bbf65a6ca975b7d42`.
- **Workbook only with metadata.** Reconstruct each site, duplication, qualifiers and numerical support for sums. The 573 IDs include 107 positive E values, 73 positive F values and 55 pairs. The metadata distinguish fallout and especially late primary ash, but specify neither thickness units nor universal disjointness. The reader therefore left event totals unresolved. The director checked all 573 IDs, worksheet rows, X, Y, E, F and M against the independent extraction and replayed the audit. First reading `9944d325b954a796824fbd3afe5ef1bb8bbec69e921742eb92e963e3f2c2c98d`.

The 37 raw positive pairs flagged N and the 37 targets are **different sets**. From the former the audit drops ID 146 (an overlapping excavation with 1 m entered for F), then adds ID 101 (assessment unavailable). Seventeen pairs have a positive erosion flag. The flag can also concern a contact within the lahar. ID 36 has a literal ash zero and an erosion warning. No blank stands for zero. The lone distal site 307 has more F than E, inconsistent with assuming F always sits inside E in the same units.

The director checked the printed figures, descriptions and units against the sheet. Metres yield 1–9 cm for all 20 reported Nola ash values (C1 gives 1–14 cm), 1–5 cm at Acerra (C2 describes centimetres), and 65 cm combined at T15 in Pago del Vallo di Lauro (C5, p. 430, typically 50–70 cm). These are regional checks. We retain the published audit's working interpretation. A field log could still change whether a given sum represents an intact original bed.

## A calculation without any survey readings

A third reader received [the design](PLAN.md), the guide and an artificial 7 cm ash observation at (6, 8) km. The target is (12, 16) km. Neither code nor forecasts were supplied. One thread, eight minutes. First reading `1df1dcce224dae442a65354092abc12da33ee2bd7d710ccfbb0e4c61ad6d75ff`.

| Law | Broader component | Training log density | Mean log total | Mean log ratio |
|---|---|---:|---:|---:|
| Fractions | Ash | −1.29648837 | 3.09859675 | 1.17123298 |
| Fractions | Main | −1.29435640 | 2.94109917 | 1.59476087 |
| Joint | Ash | −1.32159089 | 3.23662800 | 1.21140363 |
| Joint | Main | −1.31568587 | 3.05512325 | 1.64483088 |

To reproduce the check, integrate over the training log ratio z. Multiply its Gaussian density by the Gaussian density of U at log(7) minus the ash offset at z. Normalize by this integral. At each z condition the two processes separately and integrate over the new ratio for the expected log sum. The reader used direct quadrature, Simpson refinement and a Gaussian check for joint log ash. The director used an independent scalar integral and compared the 16,384-draw calculation with all twelve entries. Maximum differences were below 0.00005 for log density and 0.00013 for either mean. See [tests](../../../tests/test_pollena_fields.py).

Why include extra controls? Write F(z) = log(1 + exp(z)). The joint law's log total is U + F(z) − F(m) − w(z−m). The extra term is nonnegative by convexity. At the manufactured target its prior mean is 0.12933 with broader ash and 0.11020 with broader main, also reproduced by the director with 120-point Gaussian quadrature. Even before seeing named readings this changes predicted totals. The [supplement](CONTROL.md) compares information within each law.

## How a numerical check passed with the wrong answer

A fourth reader reviewed the design, supplement, both programs and tests at `1ccbd1600df6edfae35e2b743aaa0362bd8042f7` without seeing survey results. One thread, eight minutes. First critique `f2ce4ca582b05ecf301e10289662a0c0787bc0477093a7763f1de78d52fdb328`.

At (12, 0) km show 3 cm of main alone. At (27, 0) show a 100 cm total. Score the ordinary joint mixture at (29, 0) against a 30 cm sum and a main/ash ratio of two. This is a deliberately difficult synthetic case.

| Calculation | Log-total CRPS | Log-ratio CRPS |
|---|---:|---:|
| Local proposal, 32,768 | 0.352940 | 0.699670 |
| Local proposal, 65,536 | 0.353471 | 0.702562 |
| Conditional quadrature | 0.375389 | 0.630193 |
| [Second proposal](FOLLOWUP.md), 65,536 | 0.375173 | 0.633781 |

Both refined local runs gave effective weight counts above 1%. They agree closely while the last total score misses by 0.0219. The first-order fit can give too little probability to an important region. With sums alone, the derivative of the extra term at m vanishes. A stationary point there need not be a mode. The original algorithm then samples the prior and still applies its nonlinear correction.

The director reproduced the scores and [implemented a separate integral](../../../tests/test_pollena_challenge.py). Condition on the first log main and both fields at the second site. For each second-site ratio, its sum fixes U. Integrate the conditional target's ratio by Gaussian quadrature for the total, then the squared CDF on either side of the observed value (use survival above it). Two quadrature orders agree within 0.000001. This verifies a synthetic reference. It gives no error bound for Pollena.

### Field checks

- The reviewer also found that averaging could silently skip a missing score. All primary scores and applicable probabilities were finite. Added rejections for invalid weights, targets and entries before aggregation. The complete replay preserved the numbers.
- The wrapped mixture uses the training coordinates for direction, a fixed summit latitude of 40.821° and zero additional log error at all 123 sites. Perturbing all held log thicknesses in block 94 by +2 left weights, means and variances identical with and without the natural minima. Tests also perturb hidden cells, check the 15 training sets and compare joint total predictions and weights at the largest group. The study conditions on having two recorded positive components for scoring. It does not predict which sites would be paired.
- Three fraction-law ratio checks in the main mask exceeded 0.05 at one or more sites, triggering the planned refinement of the **whole mask**. In the refined runs the joint ratio with broader ash fixed failed at ID 234 (absolute change 0.06764). See [both rounds](precision.csv). Leave that comparison unresolved. The [follow-up](challenge.csv) gives 1.02558 and 1.02358 there. Keep the original failure visible.
- Across the repeated comparisons at the original distance, the largest change of group-mean CRPS between methods was under 0.0015. Maximum individual changes were 0.01294 for totals and 0.03770 or less for splits. The largest absolute change in broader-ash probability was below 0.005. Second-method refinements differed by under 0.008 per site, including the wider exclusions. The effective fraction stayed above 0.23. These are numerical checks of selected comparisons, with the same underlying data and kernels. No field result establishes that the true split, timing or sampled territory is known.
