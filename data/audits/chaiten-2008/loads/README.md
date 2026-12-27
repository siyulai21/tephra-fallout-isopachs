# Recovering the Chaitén β layer from the grain-size study

**Two conditional thickness candidates.** The grain-size data and the three plotted component loads imply about **1.0 cm at F23** and **17.0 cm at F43** in layer β, assigned to the climactic 6 May plume. These are reconstructions. The [accepted composite](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/chaiten-2008-composite-reported.csv) keeps the whole-bed and preservation questions separate. A β thickness would be a component minimum there, conditional on the material assignment and retention. The published loading column alone would give very different answers.

[Reading index](index.md) · [Numbered panels](panels.svg) · [Load inversion](inversion.csv) · [Coordinate review](positions.csv) · [Independent rounding tests](../rounding/README.md) · [Cross-plots and distal errors](crosschecks/README.md) · [Parent audit](../README.md)

This audit works from [Alfano et al. (2016)](https://doi.org/10.1007/s00445-016-1040-5), the [Oxford manuscript](https://ora.ox.ac.uk/objects/uuid:36391342-083d-4951-abe2-035d38d24e08), Online Resources 1 and 2, and the earlier [Alfano thesis](https://doi.org/10.13097/archive-ouverte/unige:18489). File identities A16, A16-S1, A16-S2 and A3 are in the [source register](../../../sources/chaiten-2008/originals.csv). Pages and line numbers below refer to the pinned manuscript.

The [alternative composite](../supplementary/README.md) tests both inferred values together and separately. Its candidate register retains different possible positions for each reading.

## Three readings of the same station network

1. **Map geometry.** The 22 January 2009 proximal samples are attributed to β on lines 166–172. Fig. 1b on PDF p. 46 names the stations. Fig. 6a–d on p. 51 show the median grain size and three component loads. The caption, lines 926–927, identifies b–d as lapilli, coarse ash and fine ash in kg/m². The prose on lines 364–366 loosely gives maxima and refers to a panel e. The four labelled panels and caption agree on the displayed quantities. No contour or synthetic point enters the reading.
2. **Independent station linkage.** SM1.A gives named coordinates and loadings. SM1.B on PDF p. 3 gives the named grain-size percentages in [17 classes](distribution.csv). The `Convolution` worksheet's first 22 data columns C–X lack station names. The [mass crosswalk](../mass-crosswalk.csv) matches them geographically. We can recover the same identities using only particle counts.
3. **Direct controls.** Twenty stations have a separately legible β measurement in [thesis Tables A3.5–6](../../../sources/chaiten-2008/Alfano-thesis-cells.csv). F23 has a blank section. F43 is absent from that register. The tests below use the other 20 values for checking. All derive from related fieldwork, so the checks establish internal consistency and cannot establish independent replication or a new measurement precision.

The appendix also describes synthetic sites used to extrapolate across gaps, starting at 40 km from the vent (lines 688–704). Both reconstructed candidates are much closer and their named grain-size series are in the proximal sample table. The red symbols in Fig. 1b distinguish the componentry subset (lines 895–896). Colour conveys no additional thickness classification. An [independent inversion](../rounding/README.md) works directly from rounded grain percentages and tests whether the arithmetic can distinguish nearby candidate values.

### From a PDF symbol to the printed value

The [marks](marks.csv), [leaders](leaders.csv) and [labels](labels.csv) retain drawing paths or text word positions counted from 1. The manuscript has a 90° display rotation. Display points have origin at upper left, x = 792 − native y, y = native x, in points. Count path 71 on p. 46 just once with identical path 69 at D08. Each panel uses a minimum-total-distance matching of mark centres to nearer leader ends, then opposite ends to label centres. All 110 text choices are independently nearest to the assigned leader ends. Maximum gaps to the marker and the type centre are 0.897 and 8.672 pt. The [full join](linked.csv) exposes each path and word.

The site order across Figs. 1 and 6 was read visually. We check it against the registrations below and against all station medians and 20 layer amounts. Fig. 6 repeats one set of centres after translation to within 0.003 pt in all four panels. The [three](readings-1.svg) [reading](readings-2.svg) [sheets](readings-3.svg) show new diagrams of all 110 marks and their own leaders. Blue identifiers give the path in the source panel. Grey dots in each card show nearby centres. Axes and magnification differ by card. The overview replaces the printed text with the corresponding path numbers.

### Recovering the anonymous columns

Under the manuscript's sphere model, lines 235–247 and 327–330, a cubic metre of proximal material has bulk mass 1,250 kg and particle density 2,140 kg/m³. Subtract consecutive cumulative counts in SM2 rows 2–19, treating leading blanks as zero. The [increments](particle-increments.csv) are counts per cubic metre in nominal φ bins −5 to 11. Convert to kg/m³ by multiplying each count by (π/6) × 2,140 × d³ using the arithmetic mean diameter d in metres between adjacent sieve edges. Multiply by 100/1,250 for weight percent.

The inferred sieve edges in mm are 64, 32, 16, 8, 4, 2, 1, 0.5, 0.25, 0.125, **0.063, 0.032**, 0.016, 0.008, 0.004, 0.002, 0.001 and 0.0005. The last class represents the fine tail. The transfer from nominal φ to these practical sizes is an inference from the mass balance. Using exact powers of two for the fine edges instead leaves 131 of 374 cells outside rounding and column sums of 1,236.55–1,249.92 kg/m³. The stated edge list yields **1,250.000000000 kg/m³ at all 22 sites** and recovers **374 of 374** displayed percentages to their printed precision. This converts the unit-volume calculation back to fractions. A unit volume contains no station thickness information.

SM2 cells B2:B19 give exact powers of two in mm, so we also [solve for the particle sizes](closure.json) without any named percentages or station positions. Let each row of N contain the 17 adjacent differences at one station. Solve Nw = 1,250 at all 22 stations in least squares, where w contains the unknown kilograms per particle in each class. Scale each column by its maximum before solving and recover w on the original scale. The scaled condition number is 2,315.7. The system has column rank 17, also after withholding any one station. Every withheld bulk mass is correct within 10⁻⁸ kg/m³.

Invert the sphere calculation as d = (6w / (π × 2,140))^(1/3) in metres. The effective diameters in mm start at 48, 24 and 12, and the fine sequence includes 0.094 and 0.0475. Every diameter changes by less than 10⁻⁸ in relative terms in each withheld fit. Assuming an initial 64 mm edge and an arithmetic midpoint d for each class, the next edge is twice the midpoint minus the preceding edge. This reproduces the practical list above. Both the midpoint convention and the first edge are assumptions. The counts constrain the sequence of effective diameters given the two densities.

We match each anonymous column to the named distribution with the smallest maximum absolute bin discrepancy. The largest discrepancy for the chosen matches is 0.004964 percentage points. The closest wrong candidate differs in at least one bin by 3.78 percentage points or more. See the [374 checks](grain-check.csv) and [22 column summaries](column-check.csv).

A separate check linearly interpolates the nominal φ classes from the coarse end to recover the median and half the distance between the 16th and 84th percentiles. The resulting medians and sorting coefficients all agree with SM1.A to 0.1 φ. Fig. 6a agrees at all 22 medians. In SM2, the [two statistic cells](sheet-statistics.csv) V24 and V25 read −1.51764204545 and 1.10394499474, which match **F43** in column X. The distribution in column V uniquely matches **F23**, with calculated median 1.194680 and sorting 2.585629. Scalar metadata in one column can disagree with the underlying counts. No relocation or reassignment of the size distribution follows from those two cells.

### Layer inversion and counterexamples

The label sums divided by **12.5 kg/m² per cm** recover all 20 separately measured thicknesses to the nearest 0.1 cm with maximum absolute error 0.044 cm. That factor is the mass of one centimetre at the stated proximal bulk density. The result supports a shared conversion in the published calculations. It does not measure local density.

For a stricter check use the recovered mass fractions for bins −5 to −1, 0 to 4, and 5 to 11. Multiplying each by 12.5 and a candidate thickness in cm gives three loads in kg/m². We tested two display conventions.

| Display assumption | Result |
|---|---|
| Round lapilli and coarse ash to 1 kg/m² and fine ash to 0.1 kg/m² directly | Four measured controls fail at their recorded thickness, F09, F12, F13 and F20. |
| Round all three to 0.1 kg/m², then round lapilli and coarse ash to 1 kg/m², half up at ties | All 66 labels match, with exactly one solution on a 0.1 cm grid per site. It gives the 20 direct β values exactly. |

The second convention is an inferred explanation. It emerged while testing the first and requires no station-specific adjustment. It has no independent verification as an author workflow. For integer label m the unrounded component can then lie from m − 0.55 inclusive to m + 0.45 exclusive. For fine ash the corresponding offsets are ±0.05. Intersect the component intervals after conversion to thickness. The unit tests also search deci-centimetres exhaustively from 0 to 30 cm as a check on the analytic intersections. Both display conventions give the same unique tenth for each new candidate.

| Site | Three printed loads, kg/m² | Sum divided by 12.5 | Compatible cm under two-stage display | Chosen tenth |
|---|---|---:|---:|---:|
| F23 | 2 + 8 + 2.2 | 0.976 | [0.9863, 1.0043) | 1.0 |
| F43 | 146 + 66 + 0.6 | 17.008 | [16.9577, 17.0743) | 17.0 |

### How much does the rounding rule matter?

The [second test](closure.json) lets the mass-to-thickness conversion density ρ and the display rule both vary. Keep the recovered weight fractions fixed. For integer label m use m ≤ ρk + δ < m + 1, where k is the layer thickness in metres times the component weight fraction. All stations must share a single offset 0 ≤ δ < 1. For fine ash, require the load within the 0.1 kg/m² rounding interval. At a fixed ρ, intersect all permitted offsets. For an unknown ρ, impose the condition that every lower offset limit lies strictly below every upper one. This gives simultaneous linear inequalities for ρ.

| Assumption for the 20 controls | Compatible values rounded to six decimals |
|---|---|
| ρ = 1,250 kg/m³ | 0.548007 ≤ δ < 0.637850 |
| Direct nearest integer, δ = 0.5 | No solution. Requires ρ ≥ 1,254.754898 and ρ < 1,251.081263. |
| Two-stage, half up, δ = 0.55 | 1,249.976598 ≤ ρ < 1,250.689075 kg/m³ |
| Unknown common δ | 1,248.932346 < ρ < 1,250.769872 kg/m³ |

Rounding ties to even in both stages at 1,250 fails at F12, F13 and F20. With both δ and ρ free, test each possible tenth at each candidate along with all 20 controls. The upper search limit uses the sum of the printed loads plus 2.05 kg/m² at the lowest allowed density. **Only 1.0 cm at F23 and 17.0 cm at F43 survive.** Both candidates and controls also work together at δ = 0.55 and ρ = 1,250.

These narrow ranges describe arithmetic compatibility under the assumed common conversion, mass fractions, class assignment and rounding only. They must never stand in for observation errors, geological uncertainties or a ceiling on the full deposit. In particular F23 and F24 have distinct fine populations. Lines 473–488 discuss local co-PDC transport, aggregation and deposition from other phases. Even if all the material fell through the air, the inferred thickness may not isolate one plume.

### Loading column and scatter plot

SM1.A heads a different field g/m². At 19 of 20 direct stations the **number** in that field is consistent with 1.25 times the measured thickness in cm, rounded half up to 0.1. This would be g/cm², a factor of 10,000 from the header. F13 has 3.1 instead of 6.3. F23 and F43 read 21.3 and 26.9, compared with expected 1.3 and 21.3. Even a repaired unit heading cannot reconcile all three, and the [distal unit pattern](../README.md#near-vent-deposits-and-repeated-surveys) differs again. Preserve the original numbers. Do not infer new thicknesses from that field.

[The scatter and distal checks](crosschecks/README.md) locate additional conflicting records. The same three anomalous proximal codes lack clean one-to-one counterparts in Fig. 5a. In the distal part of SM2, column AC accumulates column AA a second time. These conflicts warrant keeping both new proximal values conditional.

## Geography and conditional status

The [positions](positions.csv) and [registration record](registration.json) use 19 uncontested coordinate pairs to fit separate affine transformations for Figs. 1b and 6d. Training residuals reach 37.4 and 21.4 m. Leaving each control out in turn raises those maxima to 62.93 and 23.52 m. Every Fig. 1 centre's nearest registered Fig. 6 centre is its assigned counterpart. We withheld the following three from both transformations.

- **F23** has the same UTM 18S coordinates in A3.2 and SM2 V, 696363 E, 5264447 N. The two map centres lie 18 and 24 m away. The named SM1.A pair lies 377 m from the A3.2 position. Its reported 10.6 km is consistent with that alternate pair. The workbook distance 11.955 km is incompatible with both plausible positions.
- **F43** has 695560 E, 5260365 N in both supplements. The mapped positions disagree by 731 and 842 m toward the southwest. The tabulated point lies 355 m from F09, which has the same β thickness but a different distribution and appears separately in both maps. Unresolved displacement is large in this steep thickness gradient. Test the mapped location as well as the direct coordinates.
- **CH71** differs by 20 m between the supplements. A3.2 agrees with SM2. Fig. 1 is close to the SM1.A location. Fig. 6 is within 14 m of D16 and about 197 m from the A3.2 point. Keep the direct CH71 reading. Its β thickness of 4 cm also matches the inversion.

To check the printed ranges separately, fit a single origin by least squares to UTM distances at all 20 SM2 locations except F23 and F43. The apparent origin 692436.9 E, 5255050.45 N is only a diagnostic for the workbook. All range discrepancies apart from F23 are below 15 m, including 5.7 m at F43. F23 differs by 1,771 m. This test favours the **tabulated** F43 point as the position used in calculating the distance. It does not resolve the true field position. The [earlier polar discrepancy](../polar/README.md) concerns a different register.

## Reproduce

The ordinary check uses only the deposited numerical transcriptions and transformations. From the repository root run

```sh
python -m benchmarks.andes_chaiten_loads --verify
python -m pytest -q tests/test_andes_chaiten_loads.py
```

For optional source re-extraction follow the [source instructions](../../../sources/chaiten-2008/README.md#repeat-the-source-extraction). Only A16, A16-S1 and A16-S2 are required for this step. Use PyMuPDF 1.26.6 and Poppler. The extraction checks all three original digests. The optional `--cards` argument writes two numbered review pages and 110 native and 110 marked crops outside the repository.

```sh
"$PDF_PYTHON" -m benchmarks.andes_chaiten_loads --originals "$ORIGINALS" --verify --cards "$ORIGINALS/review-a16"
```

Omitting `--verify` writes the six source snapshots for the originals invocation, or the derived tables and diagrams for the ordinary invocation. A [checksum list](SHA256SUMS) covers both sets.
