# Cordón Caulle Unit I field audit

The target is the primary A–F airfall erupted on 4–5 June 2011, the first 24–30 hours of the Puyehue–Cordón Caulle episode. The 96 surveyed sections form one opening-phase dataset. Deposits G, H and K were produced by later activity. Ballistic blocks, pyroclastic density currents, resuspended ash and the rhyolite lava flow have separate emplacement histories. The vent study reports 40°32′ S, 72°08′ W to minute precision. This origin represents the vent area throughout Unit I. [Source register](../../sources/cordon-caulle-2011/README.md)

## From the survey to 76 fitted sections

The source table gives 75 positive A–F totals, 19 zeros and two dashes. The literal zero and blank codes are retained in the ledger. Section 038 has a missing A–F total but a measured 3 cm C–F package. Including that preserved minimum gives 76 distinct fitted locations. There are 20 additional locations at which the wrapped field is predicted. [All 96 decisions](localities.csv) · [Verbatim layer table](layer-table.csv) · [Archive locations](archive-sites.json) · [Input and source checksums](provenance.json)

| Field record | Treatment |
|---|---|
| Río Gol Gol, 057 (2) | The six measured layers sum to 86 cm. The 39 cm A–B and 47 cm C–F subtotals reproduce the published total. |
| Paso Cardenal Samoré, 001 (3) | The six beds sum to 38 cm. GPS12, about 54 m away, records a separate 31.5 cm section. The main fit retains the two published stations. One refit removes GPS12. |
| Vent area, 055 (1) and 056 | Authors assign the 5 cm basal muddy lapilli at key section 1 to Unit I and distinguish the overlying G and later ash. Section 056 reports 6 cm. The local plume source is rounded, so these sites cannot resolve vent-scale gradients. |
| Section 038 | C–F is 3 cm, A is zero and B is unquantified. The fit uses 3 cm under the reported-minimum convention. |
| GPS 53 and GPS159 | C–F is printed as −98.1 and −1.6 cm. The A–F cells independently report 0.9 and 5.6 cm. Both totals are retained and omitted together in a sensitivity fit. |
| Ingeniero Jacobacci, 055r (7) | The 0.6 cm observation matches the published 6 mm opening-phase deposit on a tombstone circa 240 km from the vent. Later layers share this section. |
| Nineteen zeros and CC10 MV | The table reports zero or omits the target total. The authors describe northern sections where Unit II lies on soil. The individual station logs supply no quantified detection limit. At CC10 MV, C–F is zero and A–B is unknown. These stations supply no numerical ceiling. |

Each station’s own WGS84 UTM zone controls the transformation. Zones 18S and 19S meet within the field area. The letters G and H are southern latitude bands. Applying the table caption’s zone 19 to all rows would move the Chilean stations into Argentina. Source identifiers retain the distinct survey suffixes, including 055 and 055r. The Word row, original coordinates and every printed component are recoverable. Bonadonna et al.’s grain-size isomass maps and the IVESPA phase compilation reuse the survey. Neither provides additional independently located A–F bed thicknesses. [Pistolesi et al., electronic supplement 1](https://doi.org/10.1007/s00445-014-0898-3) · [Numbered observation atlas](../../../eruptions/cordon-caulle-2011/observations/README.md)

## Survey coverage and sensitivity

Seventy of 76 fitted sections lie east or southeast of the registered source. The west, southwest and northeast 45° sectors have no fitted section. The 1 cm display floor and the unsampled sectors matter when reading the full map. With Jacobacci omitted, the whole-Earth median integral declines from 0.633 to 0.479 km³. Both refits reach the 1 cm level out to 95 km along that bearing on the 5 km sampling grid. The sensitivity refits report all three map integrals, median thickness at four stations and the farthest sampled 1 cm point on the vent–Jacobacci bearing, evaluated every 5 km. [Bearing and distance counts](coverage.csv) · [Wrapped sensitivity](wrapped-sensitivity.csv) · [Case results](../../../eruptions/cordon-caulle-2011/README.md)

## Airfall after the opening phase

The [phase table](../../inputs/cordon-caulle-2011-phases.csv) covers 86 sections.
It keeps 133 opening readings at the 76 survey stations and 199 later readings
at 81 stations. Ten sites have quantitative later fall only (005, 053, 063,
064, 068–070, CC12 MV, CC13 MV and GPS4). They have no measured positive
opening thickness to add to the Unit I fit.

Checked all 96 rows of [Pistolesi et al. (2015), ESM1](https://doi.org/10.1007/s00445-014-0898-3)
against the [transcription](layer-table.csv) and transformed each station's
UTM coordinates in the stated zone. See the [source receipt](../../sources/cordon-caulle-2011/upstream.json)
and [manuscript](https://flore.unifi.it/bitstream/2158/975999/2/Rosi_800962.pdf),
lines 207–280 and Fig. 4. Use each centimetre column once.

- **I, 4–5 June.** Split A–F into the finest reported disjoint set that
  reproduces the total exactly. Otherwise use the printed total. Keep 004
  together given the 1–2 cm A–B interval. At 026 and 027 the A and B zeros
  conflict with a positive A–B. GPS 53 and GPS159 have negative subtotals
  and GPS158 has a nonclosing pair. At 038 the 3 cm is a measurement of C–F,
  a minimum only for the larger stack.
- **II, 5–6 June.** G and H are distinct. ESM1 and log 9 put the 3 cm at
  005 in H, while lines 249–250 name G. Keep one ambiguous observation.
  Use the station values for G at 055 and H at 013 and 055r where the text
  gives different precision or thickness. Keep the reported station suffixes.
- **III, from 7 June.** Use positive K subbeds when they account for the
  reported package. Otherwise use K tot once. K1 through K5 names the
  inclusive interval, without asserting deposition of each bed. Fig. 4
  narrows the package to K1–K2 at 001 and K2–K3 at 070. A blank or zero
  subtotal cannot cancel positive components at 056, GPS 73, GPS160 or GPS161.
  At GPS184 retain the direct 4 cm subtotal and flag the conflicting 6 and
  0.8 cm subcells. Preserve 028 as 1–3 cm. The four separate <0.7 cm
  bounds at 055r replace the looser <3 cm package.
- **IV, after 15 June.** The authors describe discontinuous, partly reworked
  L within 20 km, with no station-specific L column. The regional millimetres
  to 1–2 cm description supplies no individual depth. [Swanson et al. (2016),
  Figs. 1–2](https://doi.org/10.4067/S0717-92002016000100009) give four
  multi-pit means on Route 215 and describe possible compaction and runoff.
  The plot arrows and longitude transect do not tie individual pits to
  ESM1 or identify a measured L bed.

Fig. 4 logs 3, 6, 9 and 13 show the local sequence with matching totals at
001 (45 cm), 066r (2), 005 (8) and CC13 MV (2). Retain those four as
complete, including the sites without a separable Unit I. At 038 the log
also depicts A–B. At 067 only K2 has an individual value although log 8
shows K1–K4. Both sections are partial. At the remaining 80 sections
(309 readings), ESM1 does not document the intact surface, exposure of
the basal contact or loss of K5 to wind at each site. Even key sections
can conflict with the illustrated totals, e.g. 118.5 versus 112 cm at 057.
Keep coverage unknown without inventing residuals or filling gaps with zeros.
