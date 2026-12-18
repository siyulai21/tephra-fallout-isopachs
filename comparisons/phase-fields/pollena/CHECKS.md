# Field interpretation and independent checks

[Design](PLAN.md) · [Pre-fit supplement](CONTROL.md) · [Field audit](../../../data/audits/vesuvius-pollena-472/README.md)

## What the columns support

**Source and credit.** Mauro A. Di Vito, Ilaria Rucco, Sandro de Vita, Domenico M. Doronzo, Marina Bisson and Elena Zanella (2024), [Field data collected from pyroclastic and lahar deposits of the 472 AD (Pollena) and 1631 Vesuvius eruptions](https://doi.org/10.5281/zenodo.10814860), Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [original files](../../../data/sources/vesuvius-pollena-472/README.md) and the [paper](https://doi.org/10.5194/se-15-405-2024). We use the repository's conversion and site selection, recenter the UTM positions, assign groups, hide parts of readings and calculate forecasts and scores. This experiment uses no value from a contour.

On 18 December 2026 UTC two readers separately examined the paper or the workbook with metadata. Both used the [reading guide](../../../docs/research/REVIEW.md) at the starting revision, private scratch space, one thread and an eight-minute limit each. Each recorded the design and original answer before comparison, without access to earlier results. The director had seen those results. The checks below are reproducible from public inputs. The private notes themselves may not persist. All digests are SHA-256.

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
