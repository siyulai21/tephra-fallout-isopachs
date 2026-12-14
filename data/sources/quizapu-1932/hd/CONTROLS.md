# Fixed geographic controls

The [terrain protocol](../TERRAIN.md) was registered before inspecting
the elevation grids. The controls below were measured on the printed
maps and cross-checked on magnified images, with no use of grid elevations.

* [Tick centres](ticks.csv) are in the native image, x right and y down.
  Longitude 0 and 1 correspond to 70°45′ and 70°30′ W. Latitude 0 and 1
  are 35°30′ and 35°45′ S. A named side's coordinate describes the
  approximate slice through the tick. Some bottom marks belong to
  the next panel. Measure the effect of dropping them. For Figure 2b
  take the centre of the labelled cross (1242,2324), head of the north
  arrow (1241,2091) and 5 km bar (1508.5,2051) to (1854,2051).
* [Shared features](features.csv) are outlines, symbols or approximate
  centres. `h`, `mp` and `ml` are the three panels of Fig. 8.
  `b` is Fig. 2b. Ring centres include their interiors.
  Read triangle locations at approximately half height.
  No attempt to make symbols more exact than the source.
  The proximity of two images in one published work does not establish
  independent surveying.
* [Linework](hydro.csv) is a series of alternating x,y values on the
  printed thickness panel. Arms are tracings, not an assertion of mapped
  flow direction or hydrological connectivity. Group codes designate
  western, eastern, northern and southern local systems or neighbouring
  fragments, not mapped basins. N, NW, W, SW, C, S, E, NE and SE test
  valleys. D tests the international drainage divide. The traces omit
  several short headwaters and portions obscured or uncertain in the
  linework. Gaps bridged by eye are approximate.
* The sketched traces include probable banks of Laguna del Caracol
  (SW arms a, b) and Laguna Invernada (S arms b–d) identified by
  comparison with Fig. 2b. Omit those arms for primary valley scoring.
  Preserve them in an all-traces check. Keep arrow tips, lakes and crater
  symbols separate from the traces in the panel comparison.
* Divide each arm into equal intervals close to 250 m and test each
  midpoint. Use the secant through points 125 m either side, clipped
  at the ends of the trace, as local tangent. For each side
  distance, score the mean flank elevation minus line elevation, signed
  positively for valley and reversed at divide. Keep a second,
  conservative test using the worse of the two flanks. Use common
  spatial support across candidate transformations and ±1 km shifts,
  withholding grid edges where needed. Average within each group first,
  balancing the two signs by reversing crest relief. Preserve group-only
  and river-only comparisons. Withhold every group in turn. A sweep at
  the nominal map scale is exploratory evidence about direction and
  ambiguity. Testing discrete datum hypotheses does not imply these
  are the only possibilities.
* [Companion labels](companions.csv) were transcribed to aid station
  identification. Digits occupy space, and the two clast measures can
  be absent or reported on different station subsets. `m` indicates metres
  and unmarked units are millimetres in these panels. Count glyphs
  independently of any interpretation of the adjacent `>20`, `<40`
  in the upper right of MP. Source context is HD p. 104, not a new
  grain-size compilation.
