# First native image reading

Read after [study design](../READING.md), before exchange with another reader.
Positions are zero-based image pixels from upper left. No station coordinates
or section thickness estimates from georectification or tape calibration have
been computed. These are reading hypotheses, including doubtful ones.
No records here are proposed as precise field measurements.

* Hildreth and Drake, Fig. 8 upper panel. The original PDF page 12,
  xref 168, 2490 × 3270. [h8](h8.csv) uses approximate centres of the
  full printed labels including inequality symbols and units, via
  magnified pixel grids and inspection of the proposals superposed
  on the original positions. Bare values read as centimetres, `m` suffix
  as metres. Glyph `>`, even when tentatively recovered from touching
  labels, is distinct from `~`. I see no separate, repeated system of
  station markers. Occasional single pixel specks, such as at (983,488)
  near a northern `>11`, do not constitute identifiable stations.
  The six large black triangles along the border are peaks according to
  the caption. Thick or rotated 20, 50, 100, 200, 500, 1000 along
  the arcs are contours. The small upright 50, etc., among the
  stations require separate consideration.
* Rovere et al., Fig. 2b, PDF page 6, xref 14, 2031 × 1062.
  [r2b](r2b.csv) includes the full image width, even though the
  reading uses a crop starting at x = 1110. The yellow circles in
  this map are large (~38 × 35 pixels). Their plotted positions
  and order need checking, especially at La Playa. The right hand
  longitude is clipped. Internal fine grid lines tilt relative to
  the heavier black lines. [Map controls](map-controls.csv) are
  preliminary readings for both maps.
* Rovere et al., Fig. 3, PDF page 9, xref 22, 1535 × 971.
  [r3](r3.csv) gives proposed contacts on verticals at x, with
  ambiguity and local variation. Base includes any darker lamina
  if recognized. Light end is an optional interior boundary.
  An absent entry means uncertain or unresolved. [Scale checks](r3-scale.csv)
  are preliminary readings of possible tape, ruler and staff pitches
  beside the bed plus tool positions when no tape is visible. Some
  ticks or digits are unresolved. Distortion and perspective are
  uncorrected. Profile P19 shows two halves from a single core.
  P42 is especially uncertain. Pale underlying material can be
  mistaken for the bed itself. The text reports regional ranges and
  sample depths, distinct from the section interpretations in this sheet.
