# Lake Toba · Ash between the Unit 2 ignimbrites

[Reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d9b2fd7a97667dd0424d68138be385a6cad6041d/data/inputs/ytt-unit2-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d9b2fd7a97667dd0424d68138be385a6cad6041d/data/inputs/ytt-unit2-fitting.csv) · [Phase register](../../inputs/ytt-phases.csv) · [Station ledger](unit2.csv) · [Checksums](unit2-provenance.json) · [Previous marine audit](marine.md)

Two exposures each contain **about 5 cm of ash**. The survey now covers 111 locations. The 118 sections in the phase register retain the seven [separate recoveries](drill-holes.md) at previously represented stations. The new constraints are conditional on an airborne origin for the interbed.

## Stratigraphy and correlation

[Bunga Naen et al. (2026), *Earth, Planets and Space* 78, 72](https://doi.org/10.1186/s40623-026-02421-y), §3.1 p. 4 and Figs. 1b and 2a–b, describe a bed of similar thickness between two non-welded ignimbrites at both locations. The authors propose fallout from the lower current. Use their approximate field reading separately at each exposure. Neither enclosing flow contributes to the depth. If this ash settled within a current, omit both constraints.

| Fig. 1b | Table 1, p. 7 | Observed contact and decision |
|---|---|---|
| 1 · BN26-1 | YT2-B1 through B8, north | Fig. 2a shows the lower and upper boundaries of the ash. One bed, eight specimens. |
| 2 · BN26-2 | YTW2-C1 through C8, south | Fig. 2b shows the same intervening bed. Unit 3 overlies the eroded Unit 2 surface without intervening soil (p. 6). Exclude that ignimbrite. |
| 3 · BN26-3 | Unit 4 | Fig. 2c documents a flow exposure. No separate fall depth. |
| S · BN26-S | Earlier comparison | Welded reference material from Shibata et al., no new ash observation. |

The two logged ash beds have certain **stratigraphic** membership in Unit 2. Each reading covers the visible interbed. Each section represents only part of the eruption. Use one `Unit2_ash` measurement per section and one 5 cm lower limit per station in the whole-eruption survey. The fitting policy treats a minimum as a point and scores it separately on holdout. No zero or duplicate sum represents the remaining sequence.

The glass and biotite results (§§4.2–5.1, Fig. 4) support YTT. Only three northern glass analyses were possible. Northern and southern glasses overlap different parts of the YTT field. Similar remanence directions support correlation across the caldera. The authors infer a possible 807 ± 193 year separation from Units 3–4. This catalogue retains a single YTT event grouping. It cannot establish synchronicity, the detailed source of the ash or a Unit 2 assignment for a distal core.

## Location checks on 27 December 2026

The article identifies stations by number. Table 1 gives specimens and magnetic directions. The article describes Supplement 1 as chemical data. Its file could not be retrieved for a check of possible location metadata. The earlier [pumice study](https://doi.org/10.1016/j.jvolgeores.2023.107804) samples multiple compositional populations. Numbering alone does not establish that these two ash sections were sampled there. Seek original field coordinates.

[Figure 1](unit2-map.jpg) · [Numbered overlay](unit2-markers.jpg) · [Mark detail](unit2-crops.png). © The Authors 2026, Bunga Naen et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), Fig. 1 p. 3. The original caption credits Chesner (2012) for the caldera outlines. Panel a locates volcanoes in Sumatra. Panel b locates the four section symbols. The overlay adds outlines and stable IDs. The detail sheet enlarges 124 × 124 pixel crops twice, with nearest-neighbour sampling. The text and Fig. 2 supply all thickness evidence.

* Extract the native 1944 × 2001 JPEG with `pdfimages -f 3 -l 3 -j s40623-026-02421-y.pdf BN26`. The [paper](https://doi.org/10.1186/s40623-026-02421-y) has SHA-256 `696614b6dd0125250343b05546aa6dde8d78ab7ff8730d76d4e3a9e21e5f3e63`. See the ledger for image coordinates from the upper left, first pixel centred at (0,0), x right and y down. Use the centres of the pink circles. No leaders are printed.
* Treat the graticule as geographic and approximate WGS84. No datum is specified. Longitudes 98°36′ and 99°01′30″ E cross x = 575 and 1328. Latitudes 2°47′24″ and 2°19′30″ N cross y = 715.5 and 1539. For location 1, 98.6 + (502 − 575) × 0.425 / 753 = 98.55880° E and 2.79 − (336.5 − 715.5) × 0.465 / 823.5 = 3.00401° N. Location 2 gives 98.70216° E, 2.28801° N. Both extrapolate beyond the latitude controls. Location 1 also extends west of the first meridian.
* The grid implies about 63 m per pixel and a symbol radius near 42 pixels (about 2.6 km). Use roughly 3 km as a working position uncertainty. The two lines on each axis fit exactly by construction, with no independent holdout control. On a separate 1420-pixel-high page rendering the same reader used x = 363.5, 688.5 and y = 467.5, 823.5. The two positions shifted by 195 and 120 m. These are repeat picks, with no test of original map accuracy.
* The nearest located records in the [earlier register](second-review/sites.csv) are W07 and W11, approximately 10.5 and 48.1 km away. Haranggaol X001 lies 17.7 km from BN26-1 and 65.4 km from BN26-2. Its basal fall beneath breccia stays separate. Across the offshore record, [Kutterolf et al. (2023), Table 1, C1](https://doi.org/10.1016/j.jvolgeores.2023.107879) and [Bühring et al. (2000), p. 275](https://doi.org/10.1130/0091-7613%282000%29028%3C0275%3Atalits%3E2.3.co%3B2) support previously reviewed occurrences. The 2.5 and 3.5 cm South China Sea beds at 17961-2 and 17962-4 remain undivided.

## How the interpretation affects the result

The [primary map](../../../eruptions/ytt/README.md) gives 21.1 and 23.0 cm at the two locations. To isolate sensitivity, refit the SPS median using the same vent and minimum policy, then evaluate the segmented estimate on 1,440 azimuths and 385 radii. These are diagnostic integrations, rounded separately from the publication grid. The estimate is 1,316.1 km³ with both, 1,360.1 without the northern bed, 1,343.9 without the southern bed and 1,450.2 without either. Four tests move both stations together by ±42 pixels on one axis at a time. The resulting range is 1,315.8–1,316.5 km³. Whether the interbed represents fallout matters far more than the precision of the map picks.
