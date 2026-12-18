# Where do the two maps disagree?

Exploratory follow-up on 18 December 2026 UTC. Early sensitivity results at the inferred source showed smaller areas at 10 cm and larger areas at 1 cm than [Table S.3](../../sources/veidivotn-1477/isopachs.csv). The published bulk estimate also exceeds several of the fitted volumes. Before running the comparison at the stated source, distinguish a difference in outer extrapolation from disagreement within the mapped thickness range.

Write A(t) for the area in km² at or above t cm. For each adjacent pair l, h in Table S.3 the volume contribution in km³ is bounded by

`(h − l) A(h) × 10⁻⁵ ≤ ∫[l,h] A(t) dt × 10⁻⁵ ≤ (h − l) A(l) × 10⁻⁵`.

This uses only nesting. It avoids selecting an interpolant or a distal continuation. Evaluate the median field independently in each band by integrating `min(max(T − l, 0), h − l)` in cm over equal-area Earth cells. This is a thickness increment at every location above l, not a geographic annulus. Retain the contributions below 0.5 and above 1,000 cm separately. Check the sum against direct integration and test the rectangles on a constant patch.

Use the two standard rules, then 32 radial nodes per annulus with 288 angles and phase 0.75 for the principal estimate. Show the end areas too. Flag a band as clearly different only if each of the finer two results lies beyond the same limit by over 5% of that limit, and their difference is smaller than the smaller gap. A numerical margin does not account for uncertainty in the original contour positions. Near agreement or a wide bound cannot validate either map. The maps share some stations and differ in their survey inputs.
