# Which positions can share the printed polar precision?

In the preceding [origin study](ORIGIN.md), 52 of the 69 Fig. 1
station vectors relative to the dome's bounding-box centre and printed
bar fell within ±50 m and ±0.05° of Tables A3.1–2. Only the same four
stations identified in the earlier [polar study](../../../audits/chaiten-2008/polar/README.md)
exceeded 150 m. Fig. 4 repeats these stations. This follow-up asks if
a common geometric transformation can explain the remaining discrepancies.

- Keep every vector as printed. Use all 69, then the fixed omission of
  RA08, RA09, RM02 and F11 where present. No other ad hoc deletion.
  Check Fig. 1, the three Fig. 4 panels and the direct UTM grid. Also
  condition on the two disjoint thesis tables. Repeated panels are
  technical comparisons of artwork, never additional independent sites.
- Given a printed range r and bearing direction e, resolve the fitted
  vector into along-bearing and transverse distances u, v. Let a = 0.05°
  and h = 50 m. Enclose the rounded wedge with (r−h) cos a ≤ u ≤ r+h
  and |v| ≤ u tan a. For an inscribed approximation take r−h ≤ u ≤
  (r+h) cos a with the same angular limits. The inscribed solution is
  sufficient, the outer limits are necessary. Recheck feasible points
  in polar coordinates. Report undecidable cases. Keep station centres
  fixed, distinguish page coordinates from metre values printed at
  limited precision and check whether UTM axis rounding can change an
  exclusion.
- Test a fixed bar and fitted origin, common scale, unequal axis scales,
  similarity (rotation and common scale), then full affine. Preserve the
  coordinate systems and identify the scale convention. For each class
  solve linear programs, reporting maximum violation or slack and a
  numerical margin with independent verification. Test horizontal
  scaling against outline uncertainty, the existing polar discrepancy
  and the fitted origin against the dome symbol. No precision model is
  claimed for drafting or GPS errors.
- For the four exceptional station labels compare printed and alternate
  correspondences via nearest centres under the unchanged graphic bars.
  Preserve distances, alternatives and conflicts even when a nearby
  mark agrees. Test whether a bijection would resolve them. Similarity
  or a near neighbour alone does not identify a clerical error, survey
  relocation, or a different measured site. Retain all original labels,
  survey positions and field fits.
