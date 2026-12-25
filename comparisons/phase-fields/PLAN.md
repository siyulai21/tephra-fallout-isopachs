# When can phase measurements constrain total volume?

17 December 2026 UTC. Starting tree `6056efdb93faa26545714f8d9715ba44b7279149`. The founder proposed a joint model for phase-resolved proximal sections and cumulative distal beds during the Tambora audit. The director has seen the [site completion study](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-pollena-fractions/README.md), the coastal evidence and the [agenda](../../docs/research/README.md). This new development calculation uses no field rows or withheld answers. Commit before computing. It can test identifiability and failure modes only.

## Question and construction

Can named partial observations at different locations identify the integral of a sum without local totals? They might supply independent constraints on differently thinning phases. They might also fit perfectly while leaving the whole deposit ambiguous. Test the favourable case first, giving the inversion the exact set of permitted shapes.

Use two nonnegative airborne phase thicknesses A and B in cm, each a mixture of exp(−r/5) and exp(−r/25) at great-circle distance r in km from one vent on a sphere of radius 6371.007180918 km. The four nonnegative amplitudes are free. Generate the reports with A = (80, 2) and B = (20, 8). The objective is cubic kilometres of **A+B** integrated over the entire sphere, with one common thickness convention. Use no fitting prior or spatial noise. This deliberately radial example gives no justification for assuming radial or fixed shapes in the field.

## Complete comparison

Each design contains one distal report of A+B at 50 km. All other locations are distinct except the explicit pair. Different radii can be on the same transect.

1. **Separated** adds A at 5 km and B at 10 km.
2. **Paired** adds A and B at the same complete 5 km section. Its arithmetic total is available to any method but never an independent third observation.
3. **Bridge** adds a second A at 15 km to the separated design.
4. **Distal** adds a second A+B at 80 km to the separated design.

For each design try exact reports and independent deterministic intervals of ±10% of each reported depth. These are tolerance tests, not standard errors. Compare (i) the correct phase sums, (ii) a single total field in the same two-shape cone using unpaired parts only as lower bounds and forming the paired sum once, and (iii) the same total field treating unpaired parts as if complete. The third is a failure control. Add two further tests, each at both tolerances, on the bridge design with correct operators otherwise. Mislabel the 15 km report as B without changing its value. Separately allow arbitrary additional near-vent fallout inside 4 km, zero outside, for example a multiple of max(0, 1−(r/4)²)². This makes 28 cases.

## Decision

Minimize and maximize total volume under all rows and nonnegativity. Preserve infeasible systems and unbounded objectives. Check whether the generator volume is covered, record interval widths and whether the noiseless design fixes the complete coefficient vector or only the total or neither. For exact consistent designs distinguish row-space identification from accidental uniqueness on a boundary. Show the two extremal fields for at least one ambiguous case. A unique volume means a range at most 10⁻⁷ of the generator volume. A practically useful change here is narrowing the correct range by at least 10% of that volume versus respecting only bounds without losing coverage. Compare both signs of discrepancy from the generator. These scales apply only to this simulation.

Cross-check finite optima against direct enumeration of constraint intersections and integrated weights against quadrature. Require absolute differences below 10⁻⁸ km³, report constraints in cm to 10⁻⁷, and resolve failures before interpreting. Verify the compact term analytically. Seek critique of the inference. No conclusion about real forecast skill, regional phase correlation, choice of kernel or replacement of the published model follows. Use the test to identify what the next field experiment must measure.
