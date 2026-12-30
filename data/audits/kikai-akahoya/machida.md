# Kikai–Akahoya from the Ōsumi Islands to Ozegahara

[Machida and Arai (1978), pp. 143–163](https://doi.org/10.4116/jaqua.17.143) give coordinates *and* thicknesses in Tables 2 and 4. Their keys distinguish fall pumice (pfa), flow (pfl) and fall ash (afa). The numerator in Fig. 2 is a **flow** thickness. No contour, map class, maximum clast size, glass concentration or vertical scale supplies a thickness here.

[Station readings and exclusions](machida.csv) · [Receipt](machida-provenance.json) · [All phase observations](../../inputs/kikai-akahoya-phases.csv) · [Replay](../../../benchmarks/kikai_airfall.py)

## Readings

The ledger covers all 18 Table 2 rows and the 14 additional quantitative land records from Table 4. Four possible overlaps leave **28 new sections and 31 fall observations**. Of the new observations, 23 are measurements, five are ranges, two are minima and one is a ceiling. KGR denotes the unnumbered 加栗山 row. Append the sample ID to `KA-M78-` for the section key. Suffixes `-A` and `-D` identify separate opening and late readings. The older download restricted to the 189-site Unit A survey stays fixed. The current Single and Joint fits use the full section register.

### Fall on either side of a current

On p. 146 the authors identify Fig. 1 sections 62-5, 52-7 and 82-12 as examples of the three deposits. The logs on p. 147 show older and younger units. Table 2 on p. 148 separates all three at each location. Use the complete local stack at a single fix, with opening KyP as one A package, and the overlying Ah as D. No split among A subunits is supported. Scour by the intervening current remains possible.

| Section | Opening pumice (cm) | Flow excluded (cm) | Overlying ash (cm) | Airfall sum (cm) |
|---|---:|---:|---:|---:|
| Sata 62-5 | 45 | 110 | 25 | 70 |
| Ōnejime 52-7 | 23 | 35 | 35 | 58 |
| Ibusuki 82-12 | 5 | 10 | 9 | 14 |

The two 35s at 52-7 belong to separate lithologies. The discussion of unusually thick deposits at the flow margin on p. 151 supplies no replacement reading. At 65-15 use the 10 cm fall **below** 45 cm of flow. At 62-26 and 62-9 use the 55 and 42 cm falls **above** 310 and 53 cm of flow. Each is a measured bed within a partial section. One side lacks a separate fall reading. See pp. 147–149 for variable preservation on the islands. Neither the generic 5–10 cm pumice nor the regional 10–60 cm ash substitutes for a site reading.

### Undivided ash

**Table 2.** At KGR, 710-13, 710-14, 59-10, 52-14, 59-1, 59-15 and 59-19 the survey reports a local ash layer. Fig. 1 brackets Ah at 710-13 and 59-15. Infer a whole local marker at the other six from the survey's layer-thickness column and the absence of a separately logged fall or truncated interval. The authors caution on p. 152 that basal fine pumice or accretionary lapilli can have more than one origin. Keep the ash unsplit even where glass or lapilli were sampled. Do not transfer the isolated phase assignment from an adjacent log.

**Table 4, pp. 155–156.** The middle column gives depth in metres, the next gives bed thickness in centimetres. Fig. 4 (p. 154) independently brackets the Ah horizon at 59-25, 67-10, 59-30, 64-15, 74-1, 80203 and P-73. Follow the explicit >10 cm limit at 74-1 even with the diagram. At 59-30 do not include the deeper Aira bed (p. 152, note 8). Keep the full 0.5–0.6 cm range in humus at 80203 and the 0.2 cm peat interbed at P-73 (Plate I, 7 and 10). At 59-22, 67-7, 59-27 and 67-20 infer a complete marker from its position in soil or under gravel. Preserve <95 cm as a ceiling at 67-7. Reverse only the order of the printed 40–20 endpoints at 67-20. Weathering and local loss can thin soil beds (pp. 152–153). These are preserved local observations.

**Waterlain hosts.** The authors explicitly identify the three interbeds in §IV.2, pp. 158–159. At 59-28 retain the 5–10 cm ash within fluvial sediment. At S-3 retain the 20–30 cm ash range within marine clay, even though 10.3–10.5 m spans only its lower endpoint. At Be4 the explicit >30 cm at about 30 m below sea level in B mud gives a minimum and partial coverage. The working interpretation assumes primary settling, with both limits represented at 59-28 and S-3. Focusing or wash-in could inflate these thicknesses, especially in the shallow fluvial host. If that assumption fails, even the Be4 minimum is unsafe. Test removal together.

Decline the remaining Table 4 entries. KH76-2-7 repeats the [12 cm bed](README.md) at the identical marine fix with a sample depth of 40 cm within the later 32–44 cm interval. The dash, blank or question mark at 67-3, S-1, S-2, 56-23, 711-9, 510-2, K-1, 57-22, 310-1, 85-31, C-1 and 700424 supports no numerical bound. An optical identification can survive physical mixing.

## Coordinates and identity

Read printed degrees and decimal minutes in N,E order. Divide minutes by 60. Assume the historical Tokyo datum for land sites and convert EPSG:4301 to 4326 (Tokyo to WGS 84 (108), longitude first). Six decimals retain the conversion. Half a 0.1′ increment is about 93 m north and 70–80 m east. Allow several hundred metres more for original plotting, local relief or a different datum. No historical section was snapped to another survey. The [GSI DEM](https://cyberjapandata2.gsi.go.jp/general/dem/scripts/getelevation.php?lon=132.509141&lat=33.406658&outtype=JSON) check uses each converted fix on 30 December 2026. The largest absolute difference from the tabulated height is under 34 m. Modern terrain cannot establish exposure identity.

**Ōe 59-28.** The printed 32°24.2′ N, 132°30.7′ E places a 225 m site in the sea. Change just the latitude degree to 33°. The resulting 132.509141° E, 33.406658° N is about 0.52 km from the [GSI 宇和町大江 locality](https://msearch.gsi.go.jp/address-search/AddressSearch?q=西予市宇和町大江) at 132.514206° E, 33.40844° N. Elevation there at the corrected station is 226.6 m. Treat this as an inferred repair.

**Overlaps.** Hold 710-9 and 64-3 including their ash ceilings. The first is only about 20 m from Haruta Oura and the second within 110 m of a modern island fix. Neither is safely independent nor demonstrably the same face. Hold 62-2 and 52-11, 120 and 200 m from Nishihara 26 and 50 respectively. Keep 65-15, 62-5, 52-7 and 82-12 at their own table positions. Their nearest accepted prior sections (2023033001, 2021092603, 2023010711 and 2023012905) are 0.46, 0.99, 0.63 and 2.21 km away. The older measured pumice readings and later visits differ. Test the three separations under 1 km together. The nearest prior Ōita station to 59-27 is Yokoo, 3.50 km away.

## Reproduction and checks

Run `python -m benchmarks.kikai_airfall --verify`. The [source and register hashes](machida-provenance.json) link the field ledger to the previous register. Check exclusion of currents, same-section sums, both one-sided limits and the degree repair in `tests/test_phases_schema.py`. Compare omission of the three closest accepted pumice sites, omission of the alluvial group, omission of Ōe alone, removal of both sub-centimetre sites, loss of the three pair tops, and a common change to the datum assumption. Compare measured prediction error at shared sites under the revised block and outer masks. Treat the trials as sensitivity checks, with no selection by fit.

### Effect on the maps

[Single](../../../eruptions/kikai-akahoya/README.md) falls from 116.56 to 112.58 km³ and Joint from 141.90 to 134.27 km³. Single’s tail contracts from 36.39 to 27.13 km³. The field still exceeds the thin deposits at Ozegahara (0.50 cm predicted against 0.20) and Shirouma (0.70 against 0.50–0.60). Keep the opening pumice survey separate. The 28 sites enter the section register and its citation download.

| One change to the adopted inputs | Single km³ | Joint km³ |
|---|---:|---:|
| Omit 65-15, 62-5 and 52-7 | 112.60 | 135.28 |
| Omit 59-28, Be4 and S-3 together | 119.63 | 135.23 |
| Omit 59-28 alone | 112.73 | 134.20 |
| Omit 80203 and P-73 | 112.07 | 135.96 |
| Keep the three A and D pairs in partial sections | 112.77 | 136.38 |
| Retain only A in those three partial sections | 112.53 | 136.25 |
| Read the minutes directly on WGS84, retaining the degree repair | 112.52 | 134.21 |

The alluvial group has more influence on Single than either the degree repair or the two thin beds. With both editions assigned to the revised folds, mean absolute log error on the same 89 measured block targets changes from 1.608 to 1.549 for Single and from 1.012 to 1.296 for Joint. At 54 shared outer targets it falls from 2.569 to 2.091 for Single and from 1.748 to 1.421 for Joint. Outer prediction improved in both, with a cost to Joint elsewhere.
