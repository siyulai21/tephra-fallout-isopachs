# Mazama ash beneath Newberry pumice and Oregon woodland soils

The [nine new profiles](../../sources/mazama/paulina-soils.csv) bring the [Deschutes edition](DESCHUTES.md) from 345 to **354 sites**. Each contributes one conditional upper limit on local climactic fallout. The [phase register](../../inputs/mazama-phases.csv) has **567 readings at 363 sections**.

## What the survey establishes

Use the USDA National Cooperative Soil Survey **Typical Pedon** for the depths, **Type Location** for the pit and **Geographic Setting**, **Range in Characteristics** or **Remarks** for the attribution. Each row in the [search ledger](../../sources/mazama/paulina-screen.csv) links to its original description and HTML SHA-256. The records are tentative series descriptions dated August 2025 except Toothcomb (February 2025), Crosswhite (March 2013) and the established Ipsoot series (March 2011). These are revision dates. The survey provides field correlations, with no independent age at these pits.

| NRCS section | Contacts in cm unless marked | Upper limit (cm) |
|---|---|---:|
| [Deadwilma](https://soilseries.sc.egov.usda.gov/OSD_Docs/D/DEADWILMA.html) | The description identifies 2Bw1 specifically as buried Mazama ash. At 93 the Newberry C with 92% pumice ends abruptly. At 155 a clear smooth boundary on 3Bw2 separates older lake or alluvial sediment. Exclude both neighbours. | 62 |
| [Kotzman](https://soilseries.sc.egov.usda.gov/OSD_Docs/K/KOTZMAN.html) | From 58 to 75, brown 2Bwb between white Newberry C2 and basalt 3R, with two abrupt smooth contacts. The series-wide 50–75 cm is a range of burial depths. | 17 |
| [Browlo](https://soilseries.sc.egov.usda.gov/OSD_Docs/B/BROWLO.html) | Below litter, A 4–16, Bw 16–35, loose C 35–72. Gradual wavy base on buried gravelly 2Ab over older colluvium or residuum. | 68 |
| [Kawak](https://soilseries.sc.egov.usda.gov/OSD_Docs/K/KAWAK.html) | A1 1–12, A2 12–29, Bw 29–42 between litter and basalt. | 41 |
| [Klawhop](https://soilseries.sc.egov.usda.gov/OSD_Docs/K/KLAWHOP.html) | A 2–14 and Bw 14–35 between litter and basalt. Cobbles occupy half the Bw horizon. | 33 |
| [Pitsua](https://soilseries.sc.egov.usda.gov/OSD_Docs/P/PITSUA.html) | A1 2–11, A2 11–28, Bw1 28–44, Bw2 44–63 between litter and basalt. | 61 |
| [Toothcomb](https://soilseries.sc.egov.usda.gov/OSD_Docs/T/TOOTHCOMB.html) | Remarks assign the uppermost ash to the 7.7 ka eruption. Oe covers A1, A2, A3 and Bw from 3 to 78. Exclude stratified alluvium from 78 to 132 and deeper ash in 3C. | 75 |
| [Ipsoot](https://soilseries.sc.egov.usda.gov/OSD_Docs/I/IPSOOT.html) | 10 November 1993. A, AC1, AC2 and C from 1 to 31 inches under litter. The loose coarse sand ends abruptly on basaltic cinders. 30 × 2.54. | 76.2 |
| [Crosswhite](https://soilseries.sc.egov.usda.gov/OSD_Docs/C/CROSSWHITE.html) | A and Bw from 1 to 16 inches below litter, only 3% gravel in each. Abrupt wavy base on gravelly buried 2AEb over older colluvium. 15 × 2.54. | 38.1 |

The documented cover and basal change support a **complete local package by inference**. Use one `undifferentiated_distal` row with unknown attribution in each section. No pit distinguishes basal ash, either pumice division, divider ash or late airborne co-ignimbrite ash. Younger Newberry pumice only locates the upper contacts. Do not partition a soil horizon by its fragment percentages.

The ceilings assume the host still contains at least the original bulk thickness of local fall. Other ash, gravel and soil development can enlarge the host. Erosion, compaction or downward mixing could violate that assumption. At Kawak, Klawhop and Pitsua the abrupt irregular basalt contacts may conceal loss into voids. Rare flooding at Toothcomb allows both focusing and scour. Burial limits recent disturbance at Kotzman and Deadwilma but cannot establish preservation before burial. Ipsoot and Crosswhite are particularly vulnerable to export on 30% and 31% slopes. Their logs distinguish the mantle from cinders or underlying colluvium throughout. Omission removes the transfer assumption.

## Position and independence

For the first seven rows compare the printed WGS84 GPS fixes with the [BLM Oregon land survey](https://gis.blm.gov/orarcgis/rest/services/Land_Status/BLM_OR_PLSS/MapServer/4) and [USGS 3DEP](https://epqs.nationalmap.gov/v1/json?x=-120.841536&y=43.712012&wkid=4326&units=Meters&includeDate=true). The numerical coordinates in the source file preserve the precision of the published fixes or transformations. Use the printed GPS values except at Kotzman.

| Profile | Township south, range east, section and tract | Survey / terrain elevation (m) | Closest prior record (km) |
|---|---|---|---|
| Deadwilma | 21, 16, 15 NW of SW | 1470 / 1473 | Y1990-A105 (23.04) |
| Kotzman | 21, 16, 31 SW of NE | 1510 / 1505 at tract, 1622 at GPS | Y1990-A105 (18.05) |
| Browlo | 21, 9, 26 SE of SE | 1430 / 1421 | Y1990-A071 (1.23) |
| Kawak | 20, 11, 22 NW of SW | 1354 / 1343 | Y1990-A104 (10.88) |
| Klawhop | 20, 10, 14 NW of SW | 1317 / 1313 | Y1990-A075 (9.84) |
| Pitsua | 19, 10, 12 NE of SE | 1426 / 1423 | Y1990-A104 (8.84) |
| Toothcomb | GPS only | 1242 / 1240 | B2020-054 (11.06) |
| Ipsoot | 23, 12, 20 | 1676 / 1684 | Y1990-A042 (14.05) |
| Crosswhite | 12, 18, 13 | 1615 / 1618 | B2020-053 (41.13) |

**Kotzman** prints 43.7103410° N, 121.0659090° W. The identical longitude at [Moffitt](https://soilseries.sc.egov.usda.gov/OSD_Docs/M/MOFFITT.html), 43.6958540° N, falls in its own T22S R14E section 4 with 1,630 m on both controls. Kotzman's printed pair misses its tract by about 18 km. Use the mean of the four distinct [BLM quarter-quarter](https://gis.blm.gov/orarcgis/rest/services/Land_Status/BLM_OR_PLSS/MapServer/5) corners for OR330210S0160E0SN310ASWNE at 43.712012° N, 120.841536° W. Allow about 300 m to a corner and additional cadastral error. The 18.04 km discrepancy matters if the printed land description is also wrong. Moffitt's Mazama-bearing 2Bw starts at 142 cm under Newberry pumice but the log stops at 170 cm within the mixed horizon. It gives no ceiling or identifiable pure-fall minimum.

**Ipsoot** prints 43°33′40″ N, 121°18′18″ W, NAD27. Apply the [NOAA CONUS grid](https://cdn.proj.org/us_noaa_conus.tif) to WGS84. From the southwest corner at 43.55958234° N, 121.31302629° W, the separate 1,700 ft east and 400 ft north offset gives 43.560680° N, 121.306613° W, about 50 m away. **Crosswhite** gives NAD27 zone 10N 697190 E, 4933820 N. Transform the metric pair with the same grid. The transformed angular pair (44°31′58″ N, 120°31′06″ W) is 11 m away at 44.532632° N, 120.519465° W. Allow at least these differences.

Each pit is a distinct profile. In particular, Young 71 is a mapped outcrop with 13 cm LPU, 0.5 cm DAB and 45 cm UPU. No evidence joins it to the Browlo soil profile. Retain the separate coordinates, section identities and constraints.

## Search and reproducibility · 27 December 2026 UTC

Searched [SoilWeb indices](https://github.com/ncss-tech/SoilWeb-data/tree/main/files), joining `series-mlra-overlap` for MLRA 6 to `pmkind` for pumice, tephra and volcanic ash. Targeted additional Oregon ash and pumice series from `SC-database` and followed competing and geographically associated soils, including the Newberry, Paulina, Fort Rock, Crater Lake and eastern Cascades records. Searching the downloaded descriptions for “Mazama” gave [60 matching series](../../sources/mazama/paulina-screen.csv), six already counted, nine additions and 45 held out. The ledger records individual decisions, source addresses and hashes. The pre-existing [Oregon survey](OREGON-SOILS.md) and [Deschutes records](DESCHUTES.md) retain the earlier decisions.

The [Norwicki](https://soilseries.sc.egov.usda.gov/OSD_Docs/N/NORWICKI.html) 2–54 cm mantle near Klawhop lacks an eruption assignment. A nearby analyst's correlation would need a link to this exposure. Reopen it with that evidence, Moffitt with a deeper log, or the mixed southwest profiles with independent evidence separating local fallout from transported material. No series-wide thickness or contour supplies an extra station.

Original SHA-256 for the three gzip indices, BLM JSON and grid follows. For BLM use layer 4 with `where=FRSTDIVID IN (...)`, quoted identifiers in the order listed, `outFields=FRSTDIVID`, `returnGeometry=true`, `outSR=4326`, `f=json`. For layer 5 use `where=FRSTDIVID='OR330210S0160E0SN310'` and `outFields=SECDIVID,SECDIVLAB`. Select SWNE.

| Record | SHA-256 |
|---|---|
| series-mlra-overlap.csv.gz | `e5e134c19347cc872302756c117456ca068e9642f91fdefaf803241d3c969f60` |
| pmkind.csv.gz | `f9d463337fa492b97c7f1b4950a91e75f990d011cdb7b0f4bb5fbbb95556f82f` |
| SC-database.csv.gz | `d0fc40061949fe33652a68a829522cacb5e40a5fabd970b0729a7e9c2ba14da6` |
| OR330210S0090E0SN260, OR330210S0160E0SN150, OR330200S0110E0SN220, OR330200S0100E0SN140, OR330210S0160E0SN310, OR330220S0140E0SN040, OR330190S0100E0SN120 | `a062671269551ba05df22716ba1ae0f168b1010aae594b13a907364c977e05e2` |
| OR330230S0120E0SN200 | `5b3cf12c79d953a903c55c899045b3a77253eb6963e91f9379b5f3b05309dd06` |
| OR330120S0180E0SN130 | `81d971eee69aec6b0f62f26fcd0bf798bf5a8ffc3dc837a96894d11a29ac464a` |
| Kotzman layer 5 | `e74795d46029e6620ee44b6a68c231a66232a85e8d7d0369c4c59af7e8203d48` |
| us_noaa_conus.tif | `44611d823c48e5347500ee6afe40ff33d2b88cf817bf59f705ed4a4c3bd687d7` |

## Survey sensitivity · 27 December 2026

The published volume changes from 112.14 to 110.22 km³. Kotzman and Klawhop lie below the mapped field even at their upper bounds. Geographic measured log loss improves from 1.823 to 1.772. Quadrant and outer-band scores worsen from 1.957 and 1.507 to 1.958 and 1.531. Exploratory SPS estimates give 110.19 km³ with all sites, 112.11 without these nine profiles, 110.49 without the steep Ipsoot and Crosswhite sites, and 110.89 without Kotzman. The remaining soil bounds likewise depend on preservation.

See the [published holdouts](../../../eruptions/mazama/results/steered-phase-shapes/README.md). Lower log loss is better. Splits can change with the survey. For the local comparisons, omit the specified IDs from the current fitting data and refit Steered Phase Shapes. Use its native median with 1,440 angles, 385 radii and the segmented tail. Small numerical differences from the publication grid are expected.
