# Follow-up after seeing the first scores

The [planned experiment](PLAN.md) improved mean loss for isolated H at all 36 combinations of setting and coupling against the paired predictor. At ρ = 0.5 in the main setting the measured-total gain was much smaller and the four-section gap became worse. We saw individual loss changes including a large contribution from S64. Several H measurements in the northwest share the same value and only a few kilometres separate them. We also confirmed three discrepancies in sample distances on pp. 656–657 of the 1992 paper.

This is a post hoc challenge to interpretation. Freeze it before computing these additional scores. Keep all previous tables. Use the same survey and parameters as the main comparison, including the corrected locality file SHA-256 `6b7fd2280e6ac9def1503fc8599e05ec00374e19233cfa76c6c35d892ebbdee3`. See the accompanying commit for exact program and table identities.

For each of the four original couplings, at 8 km length, compare layers with paired. Split the added information into E alone, H alone and both. Also check a constant at the assumed marginal median of each layer (6 and 8 cm), and a predictor using only the isolated training values of that same layer. Score all ten isolated H, four isolated E and twelve measured totals separately. The layer controls apply only to their own layers. Keep the all-total targets even when one marker is absent from a sector. Do not condition on the held station's other observations.

Use two alternative location lists. Use Table 3a as before, then replace **only** the three conflicting distances with Table 4 (K-285 19, K-732 2.3, K-803 17 km). For each list use three exclusions.

1. Original 2 km site buffers.
2. Remove all records in the test station's 90° quadrant as well as its 2 km buffer. Start quadrants at north, include the lower end of each bearing interval.
3. Rotate boundaries by 45° and repeat.

Keep possible aliases out together as before. The test concerns spatial transfer. A gain of at least 0.05 mean absolute log error over paired and the constant for both sector orientations, distance lists and nonnegative couplings would support pursuing regional H prediction. Check whether gains persist over same-layer interpolation. Examine failures across individual sectors and other targets regardless of the ranking. Resolve no field identity or general model change on this comparison. Verify forecast convergence as in the original design and verify the common rows against the first run. Retain failed cases.
