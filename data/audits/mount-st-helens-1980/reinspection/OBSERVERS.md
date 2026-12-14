# Eyewitnesses and the first hours of fallout

[Map with original numbers](figures/observers.jpg) · [Close-ups](figures/observer-sites.png) · [All accounts](../../../sources/mount-st-helens-1980/reinspection/observer-sites.csv) · [Five reported depths](observer-depths.csv) · [Map checks](field-observers.csv)

Two accounts just north of the blast zone suggest that both maps reverse a local thickness contrast. Two others describe ash high on the volcanoes to the east and north. Keep these observations as checks on the first hours of fallout. The [two surveys](README.md) fit a longer event window.

## What the witnesses actually saw

Rosenbaum and Waitt interviewed people in the months after 18 May. [Page 53](../../../sources/mount-st-helens-1980/reinspection/pp1250-p53.png) identifies most quantities and distances as estimates. [Fig. 35](../../../sources/mount-st-helens-1980/reinspection/pp1250-p54.jpeg) shows where people were when the eruption began. [Table 5](../../../sources/mount-st-helens-1980/reinspection/pp1250-p55.png) describes approximate localities. People moved. The moment of observation, the actual accumulation site and the numbered position need to be examined together.

| Account | Timing and quantity as reported | Exact unit conversion, mm | Earlier and revised median maps, mm |
| --- | --- | ---: | ---: |
| [20N](../../../sources/mount-st-helens-1980/reinspection/pp1250-p65.png) | Fall through trees until about 1000. About 1 inch. | 25.4 | 63.4 and 20.4 |
| [22N](../../../sources/mount-st-helens-1980/reinspection/pp1250-p65.png) | About 2 inches within hours. | 50.8 | 42.8 and 17.1 |
| 22N again | Same location, 1½ inches next morning. | 38.1 | Same comparison |
| [50Ea](../../../sources/mount-st-helens-1980/reinspection/pp1250-p66.png) | Mount Adams. About 30 minutes of fall after 0900. ¼–⅜ inch with wood and pumice. | 6.35–9.525 | 5.48–6.62 and 7.41–8.46 |
| [75N](../../../sources/mount-st-helens-1980/reinspection/pp1250-p66.png) | Mount Rainier. Twigs at 0915, fine ash at camp, ³⁄₁₆–¼ inch on ground several hours later. | 4.7625–6.35 | 1.02–1.34 and 1.61–2.76 |

All times are Pacific daylight time. The decimals from converting inches do not imply submillimetre reading accuracy. The maps describe the whole event's primary field. Values at 20N and 22N use the mapped positions. Two ranges for an unlocated mountain account span plausible terrain cells under the specific ±200 m height test below. They do not represent posterior intervals.

**20N and 22N** are the strongest local leads. The sequence at 22N implies about **25%** shortening overnight if both estimates describe the same material. At 20N the authors examined a sample from a pickup 2½ miles to the northwest that contained accretionary lapilli. This confirms aggregation in the vicinity. It cannot identify the exact bed sampled by the 1-inch estimate. The two accounts concern sites approximately 6 km apart. The estimated ratio 22N/20N is about 2 initially or 1.5 after shortening at 22N. Both maps predict a ratio below 1 at the numbered positions. With independent 2 km shifts, the earlier map's ranges can overlap, while the revised range at 22N stays below 19 mm.

These are approximate local estimates of early fallout under different conditions, with no measured later increment. The chapter does not say whether either number was measured to an undisturbed surface. A recollected estimate, possibly including fragments or drift, cannot guarantee a quantitative minimum. The later section work could have revisited the same area. Keep both readings and the explicit compaction observation available for a separate test of early deposition. Do not multiply the two 22N reports into two stations. To integrate them into a formal likelihood, seek the interview records or field notes for surface, instrument, location, end of deposition and degree of rounding.

**High mountains.** The revised primary field is compatible with the reported early Mount Adams thickness under the southern summit scenario. Both maps predict substantially less than the Mount Rainier estimate across the tested elevation bands. That result is sensitive to where the party moved, when the ash was observed and whether wind redistributed the snow or ash. On Mount Adams, [50Eb](../../../sources/mount-st-helens-1980/reinspection/pp1250-p66.png) reports differing durations with altitude on another flank. These conditions argue for testing topographic and temporal variation. The account supplies no quantitative multiplier for slope or wind.

**Other testimony.** [Pages 64](../../../sources/mount-st-helens-1980/reinspection/pp1250-p64.png)–[65](../../../sources/mount-st-helens-1980/reinspection/pp1250-p65.png) distinguish apparent absence during an early cloud at 8SE, positive sand-sized fallout at 8W, lapilli and later pumice at 15E and drifts at 18N. The 8SE position has modeled full-event medians of 132 and 19 mm. A period of visible cloud without ash is a useful temporal test. It gives neither a calibrated detection threshold nor proof of a zero at the end of the day. The 18N account ranges from 6 inches to knee-deep in drifts where a current passed. It cannot constrain primary fallout alone. Clast diameters, visibility distances and intercepted wet clumps elsewhere are separate quantities. The [complete account ledger](../../../sources/mount-st-helens-1980/reinspection/observer-sites.csv) covers all 21 map codes, groups parties at common map sites, includes the transfer from 25N to 27N and lists eight codes outside the map.

## Registering Fig. 35

The [search](SEARCH.md) located only approximate published place descriptions and a map for the observer positions. There is no coordinate graticule. We distinguish black triangles for numbered sites from open summit symbols. We used five surrounding summits as controls. Each name is resolved by ID in the [USGS GNIS extract](../../../sources/mount-st-helens-1980/reinspection/observer-gnis.txt). Alternate places of the same name such as Goat Mountain and Elk Lake have different IDs.

1. Center native scan pixels at (1634, 2311), the aircraft labelled 0, solely to condition the affine fit. Fit easting and northing in WGS84 UTM 10N by least squares to the five [summit controls](../../../sources/mount-st-helens-1980/reinspection/observer-controls.csv). The map datum is unspecified. No use is made of ash depth.
2. Compare with four lake symbols and refit dropping each summit separately. [Residuals](observer-registration.csv) and [coefficients](observer-registration.json) give a maximum discrepancy of 365 m and a scale check of 9.977 km against the labelled 10 km. Lake symbol centers can depart from modern gazetteer representative points. These errors are illustrative.
3. For example, 20N is (1783, 1520), offset (+149, −791). Multiplying (149, −791, 1) by the coefficient matrix and transforming to longitude and latitude gives about 122.131°W, 46.380°N. It falls about 0.36 km from the independent Deadmans Lake place coordinate. The 22N position gives roughly 122.192°W, 46.393°N. See the [complete positions](observer-locations.csv).
4. Challenge each position using only the scale bar and true north, placing the aircraft over the older field survey's vent. Add a symbol radius of ten pixels times the largest affine stretch to the largest of this shift, any one-control deletion shift and the maximum control discrepancy. This gives about 1.10 km at 20N and 1.04 km at 22N. For each site evaluate the center and every fifth degree at half and full screen radius, repeating with 2 km to include a broader location challenge. This is a sensitivity check without a probability interpretation.

The nearest accepted station is 259-B3, 3.08 km from the 20N symbol and 3.29 km from 22N. Fig. 244 candidate M244-007 lies only 662 m from 20N, within the screen. It carries no independent depth. [Waitt's later synthesis](https://doi.org/10.1007/s00445-026-02059-4), pp. 7–9, gives approximately 19 km for the Deadmans Lake party and about 1½ hours of ash. That is compatible with the duration but about 1.6 km short of the map-based range. It is another recounting of the original episode.

## Testing terrain without inventing a station

Table 5 locates 50Ea at about 3,600 m on the south side of Mount Adams when the eruption began, and 75N at 3,200 m on Mount Rainier. Neither party has a plotted triangle on the main map. Summit locations serve only as search origins. They are not the sampled sites.

For each mountain test every archived USGS 3DEP one-arcsecond cell center within 10 km of the GNIS summit at the reported altitude ±50, ±100 and ±200 m. For Mount Adams retain only cells south of the summit latitude. The [terrain and map probes](observer-scenarios.csv) include cell counts, distance and proximity to accepted and excluded stations. The full terrain tests give distances of 52.89–54.67 km for Mount Adams and 76.71–82.73 km for Rainier. The nearest unused ZERO control is farther than 6.8 km from any tested cell. [Waitt's later account](https://doi.org/10.1007/s00445-026-02059-4) puts the same Rainier witnesses at 65 km on p. 6 and refers to views from approximately 80 km on p. 25. The terrain supports the latter scale. Modern elevations and snow surfaces can differ from those in 1980. A camp reached later could also lie outside every tested band.

**Replay.** The [survey builder](../../../../benchmarks/helens_reinspection.py) recreates the locations and sensitivity samples. The [paired field check](VOLUME-CHECK.md#reproduce-the-physical-checks) evaluates the archived and revised grids. The ranges of the predictions are summarized in [field-observers.csv](field-observers.csv). To check the compact geographic extracts against the original GNIS and 3DEP downloads in the [source ledger](../../../sources/mount-st-helens-1980/reinspection/survey-sources.csv), run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.helens_observers \
  --gnis DomesticNames_WA_Text.zip --terrain USGS_1_n47w122.tif --verify
```

[Extraction code](../../../../benchmarks/helens_observers.py) retains the eleven matching GNIS entries and **all 52,716 cells** at or above 3,000 m in the source tile. The latter are cell-center NAD83 longitude and latitude and NAVD88 height in metres. Treating the horizontal coordinates as WGS84 for this kilometre-scale test leaves residual datum uncertainty. The archived table can be checked by its uncompressed bytes independent of gzip version.
