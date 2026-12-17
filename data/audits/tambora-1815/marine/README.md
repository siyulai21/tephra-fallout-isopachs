# Tambora 1815 · which core supplied the ash?

**Use T84-27 at 117.8° E when citing the published measurement.** The [2013 paper's own Table 1](https://link.springer.com/article/10.1007/s00445-013-0708-3/tables/1) pairs that key and longitude at 4.46° S. The 2014 prose changes the year code to T83 and the supplied CSV shifts the point 111 km east. Neither shipboard recovery has coordinates. The station history favours the western interpretation under a timing assumption. We still need the ship's track and a link from stored core to analyzed sample.

[Evidence by station](EVIDENCE.md) · [Source editions and independent readings](REVIEW.md) · [Field questions](PLAN.md) · [Depth test](DEPTH.md) · [Original audit](../README.md)

## Decision on the reported thicknesses

| Site | Reported ash | Best lead | What prevents a primary-fall estimate |
|---|---:|---|---|
| T84-27 | 3 cm | The 1,990 m depth matches a long, disturbed core | The undisturbed surface belongs to a separate box. Gear and position are missing for the long core. |
| T84-37 | 20 cm | G1B station 37, two operations at 1,530 m | Discontinuous sampling and a possible 5 April subunit. Depth cannot choose between cores. |
| T84-42 | 4 cm | The piston form carries **T 84-42** and the matching 3,150 m sounding | The box and water cast also carry the key. No transfer record or verified pair of contacts. |
| G6.5 | 20 cm | G6 station 5, June 1985. The piston depth agrees | The sharp boundary is reported for the box, and the cruise geologists describe possible lateral delivery. |
| Earlier Snellius 174 | 3 cm | A distinct bed between two ooze units | The mineral analysis spans the core. The sedimentation rate assumes the very age it would need to test. |

Keep all four modern estimates in their [original provisional roles](../decisions.csv). Keep 174 separate from the mixed equivalents at 175 and 179. None of the new links proves a complete local atmospheric deposit or supplies a defensible new marine bound. On land, [Tandjung Sarokaja](EVIDENCE.md#tandjung-sarokaja) preserves a 20 cm component that gives a candidate minimum for April.

This changes the attribution of the **published position**, leaving the supplied survey and fits intact. [Previous comparisons](../legacy/coordinates.csv) already moved just this longitude. The integral over the median thickness map fell from 118.91 to 117.55 km³ with the other inputs as supplied and rose from 112.37 to 112.99 km³ with three other changes in force. Model response gives no basis for choosing the longitude.

## Testing the two longitudes

![Tyro at 84-27. Starting from the box-core time, travel to the water sample requires 14.4 knots from the published west position or 51.3 from the supplied east position. Using the earlier label gives 4.2 or 14.8. Sea floor ranges overlap the logged interval near both candidates.](longitude.svg)

**Timing is informative only conditionally.** This exploratory check arose after finding [form 3-1149](https://www.vliz.be/imisdocs/publications/363171.pdf#page=262). Read its 19:00 and 19:30 positions as 4°30′ S, 118°01′ E and 4°34′ S, 118°06′ E. That implies 12.77 knots underway. The [TYRO register, IMO 6718427](https://www.marhisdata.nl/schip?id=6766) lists 14 knots, a reference speed with no measured limit on speed over ground that evening.

If the two recoveries share a location and the local clocks agree, the 18:05 box label allows 55 minutes for 24.45 km from the west or 87.05 km from the east. **Even the western centre slightly exceeds 14 knots.** At the final printed precision, allow half a unit on each coordinate and each time. A conservative lower bound falls to 10.16 knots west but stays above 46.54 east. Use the horizontal chord at the closest allowed longitudes and the largest absolute latitude, with radius bounded below by the WGS84 semi-major axis times the cosine of that latitude. Divide by 56 minutes, using 1 nautical mile = 1.852 km. This bounds straight-line travel at sea level, without claiming a navigable route.

Three checks limit that inference.

1. Using just the pump endpoint after 85 minutes gives 13.46 and 29.95 knots. Both fixes could share an error. Adding one degree to both pump longitudes leaves their relative speed unchanged and transfers the western fit to the east.
2. Using only the 15:50 long-core label gives 190 minutes to the first pump fix. The eastern speed falls to 14.84 knots even at the centre. This generous timing allows no handling delay. Neither core time identifies departure or bottom contact.
3. A station number can cover substantial movement. On 15 November forms [3-0210](https://www.vliz.be/imisdocs/publications/363171.pdf#page=82) and [3-1152](https://www.vliz.be/imisdocs/publications/363171.pdf#page=262) both say 84-30. Their piston and pump positions are about 74 km apart, over nine hours apart, reading the last two digits of the former as seconds. The preceding [3-1148](https://www.vliz.be/imisdocs/publications/363171.pdf#page=261) also gives an implausible leg to [3-0215](https://www.vliz.be/imisdocs/publications/363171.pdf#page=83) if read uniformly in whole minutes.

**Depth is inconclusive.** Use both 1,954 and 1,990 m as the comparison interval. Depths below are positive metres from the NOAA grid. The last three columns bound bilinear interpolation by all contributing cell centres. They can overstate the reachable range. Half-widths are latitude then longitude.

| Longitude | Nearest | Bilinear | ±0.005°, ±0.05° | ±0.05° both | ±0.15° both |
|---|---:|---:|---:|---:|---:|
| 117.8° E | 1,867 | 1,875.45 | 1,865–1,975 | 1,841–1,978 | 1,793–1,997 |
| 118.8° E | 1,765 | 1,780.10 | 1,077–1,895 | 914–2,096 | 444–2,116 |

At the printed precision the eastern range misses even the shallower recovery by 59 m. Widen latitude to ±0.05° and the range spans both depths. The largest absolute control residual is 314.75 m at the G6-5 water cast. The G6 box and piston also differ by hundreds of metres. Neither that allowance nor the 200 m floor distinguishes the positions. These are sensitivity checks with correlated controls. Grid smoothing, common underlying soundings, uncertain depth corrections and drift limit interpretation.

## How core positions change with the reading convention

[Six comparisons](forms.csv) use the expedition index for distances to the 2013 sample positions. The indicator pairs test three interpretations of the final two position digits in the [operation forms](EVIDENCE.md). Divide them by 100, 60 or 10 for hundredths of minutes, seconds or tenths of minutes. A 1 requires **both** axes to agree. Rounding allows half a final unit from each record. Truncation tests whether the form value, taken as exact, falls within the one-sided printed bin in positive degrees south and east.

For all three piston candidates the published coordinates can be reproduced by truncation under either of the first two conventions. The tenths convention breaks two matches. This matters because the index and cruise tables can imply different readings. For example, box form 1-0284 gives latitude digits 112307 S. Hundredths give 11.3845°, rounding to the index's 11.38°. Tenths give 11.395°, agreeing with 11°23.7′ in van Weering. Whole seconds give 11.38528°. Treat these as competing transcription processes. Agreement under one process cannot identify the sampled material. Satellite navigation was itself estimated no better than 150 m offshore in the [cruise report](https://www.vliz.be/imisdocs/publications/362234.pdf).

## Replay

From the root with the [tested dependencies](../../../../requirements-tested.txt), run the [comparison](../../../../benchmarks/tambora_marine.py) offline. The case check also replays the earlier archive and reports the pending field audit.

```sh
python -m benchmarks.tambora_marine
python -m pytest -q tests/test_tambora_marine.py
python -m benchmarks.verify_sources --case tambora
```

[Depths](depths.csv) store all 10,968 contributing cells, in metres positive down, west to east from each zero-based first column. Row zero is north. Centres are at 105° + (column + 0.5)/240 east and (row + 0.5)/240 south. Nearest ties go east and south. For an independent extraction, obtain the [original N00E105 GeoTIFF](https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/15s_surface_elev_gtif/ETOPO_2022_v1_15s_N00E105_surface.tif) and pass its path with `--tile`. The program checks the [registered SHA-256](../../../../src/empirical_isopach/assets/relief/isopach-sources.json), extracts the windows and compares their bytes. Use `--output results/new-marine-replay` for a new copy of the comparison and figure. GDAL 3.10.3 separately reproduced every cell and all six bilinear point depths.

Relief comes from [NOAA National Centers for Environmental Information, ETOPO 2022](https://doi.org/10.25921/fd45-gt74), 15 arc second surface, WGS84 and EGM2008 height, [CC0](https://www.ncei.noaa.gov/metadata/geoportal/rest/metadata/item/gov.noaa.ngdc.mgg.dem%3Aetopo_2022/html). The script checks computations and links to existing rows. Verifying the field claims requires the [cited editions](REVIEW.md).
