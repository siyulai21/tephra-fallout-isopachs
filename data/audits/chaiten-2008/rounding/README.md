# A check using printed percentages instead of the particle workbook

Both candidate β thicknesses can be recovered without assumptions about sieve diameters or the density of an individual particle. **1.0 cm at F23 and 17.0 cm at F43** are the only pair on a 0.1 cm grid that fit the three component labels, the rounded 17-bin percentages and all 20 β controls under the two-stage display hypothesis. Allowing a full display unit of error on the two integer component maps weakens the F43 result.

The [plan](design.md) follows the [earlier inversion](../loads/README.md). The original 2016 manuscript, Online Resource 1 and the 2011 thesis are identified in [the source register](../../../sources/chaiten-2008/originals.csv). We checked the F23 and F43 leader lines and labels on the original Fig. 1b and 6b–d panels. The text at lines 166–172 assigns the 22 proximal specimens to the 6 May 2008 layer, collected in January 2009. The symbols in red in Fig. 1b flag separate componentry work. The 2016 paper's synthetic sites begin at 40 km (lines 688–704), beyond this network. The printed maps and tables use overlapping observations. Recovering their arithmetic does not supply independent field replication.

## How much depends on the display convention?

The density column is the common conversion factor compatible with the separately printed thicknesses under the stated arithmetic assumptions. Endpoints below are rounded for readability. The pair columns show all joint solutions in cm. A missing solution rules out that arithmetic convention under these assumptions.

| Whole kg/m² labels | Compatible density (kg/m³) | F23 and F43 at 1,250 | F23 and F43 with common density free |
|---|---:|---|---|
| Direct rounding | None | None | None |
| Tenth, then integer | 1,249.780–1,251.091 | 1.0 and 17.0 | 1.0 and 17.0 |
| Either convention for each label | 1,249.780–1,251.483 | 1.0 and 17.0 | 1.0 and 17.0 |
| Up to one whole unit each way | 1,245.279–1,255.407 | 1.0 and 16.9–17.1 | 1.0 and 16.9–17.2 |

Direct rounding at 1,250 kg/m³ fails at F12, F13 and F20. The fourth failure in the workbook calculation, F09, can disappear because the bin fractions themselves have been rounded in print. The two-stage result survives every single-control deletion. F07 matters if the rounding convention is unknown. Omitting that section permits 16.9 cm as well as 17.0 cm at F43 under the mixed convention. Under the widest display allowance, deleting F07 admits 16.8 cm too. Deleting another control never changes those sets.

F23 and F43 still have conflicting field metadata. The [position checks](../loads/positions.csv) concern *where*, and the analysis here concerns *what the map calculations used*. The conversion interval is conditional on the controls and the assumed common arithmetic. It is inadequate as an error model for density or true thickness. An internally consistent inferred β value does not tell us how much else accumulated there, or how much was preserved. Keep the [supplementary thicknesses](../supplementary/beta-reported.csv) separate from the principal survey.

## Exact calculation

Let $x$ be positive total loading in kg/m². Each of 17 percentages is allowed half a unit in the last displayed decimal, clipped at zero and 100. Divide by 100 and sum within each of three disjoint size groups to obtain $[a_i,b_i]$. Let $[l_i,u_i]$ bracket its printed load. Fine ash always uses ±0.05 kg/m². A two-stage integer label $m$ allows $[m-0.55,m+0.45]$ before nonnegative clipping. Keeping both endpoints includes any ambiguous tie.

At fixed $x$, each component load lies in $[\max(l_i,a_ix),\min(u_i,b_ix)]$. Every interval must be nonempty and the lower and upper sums must straddle $x$. These conditions are sufficient because the sections of a box by the sum constraint cover the interval between those sums. Enumerating the eight choices of lower terms and the eight upper choices reduces the test to linear inequalities in one variable. For a control of thickness $h$ cm, the conversion density is $100x/h$. Intersect the ranges of all controls and both candidates using the **same** density for each. We retained exact rational endpoints in [individual ranges](identified.csv) and [joint solutions and omissions](joint.json). The JSON depths use integer millimetres.

Reproduce with `python -m benchmarks.andes_chaiten_rounding --verify`. The [independent tests](../../../../tests/test_chaiten_rounding.py) use linear programming over the 17 separate mass variables to minimize and maximize total loading in all 88 site and display combinations. Run `python -m pytest -q tests/test_chaiten_rounding.py`. The implementation uses the [displayed percentages](../loads/distribution.csv), [numbered figure readings](../loads/linked.csv) and [thesis cells](../../../sources/chaiten-2008/Alfano-thesis-cells.csv).
