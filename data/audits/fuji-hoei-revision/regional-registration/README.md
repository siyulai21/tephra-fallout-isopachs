# How closely can the regional Hōei map identify a field site?

The [regional map](../miyaji-review/README.md) in Miyaji (1984), Figure 1 on p. 18, preserves eight quantified Ho-Ia measurements, six occurrences with no reported thickness and eleven open symbols for other units. The edge grid allows geographic comparison with the later [KML](../../fuji-1707/layer-table.csv). The small map, schematic outlines and displaced place labels preclude automatic identity decisions.

[Landmark readings](../../../sources/fuji-hoei-revision/miyaji-1984/regional-water.csv) · [GSI district readings](../../../sources/fuji-hoei-revision/miyaji-1984/regional-geocodes.csv) · [Source and output hashes](provenance.json) · [Code](../../../../benchmarks/pacific_hoei_regional.py) · [Tests](../../../../tests/test_pacific_hoei_regional.py)

## Separate coordinate checks

Use the fitted [regional graticule](../miyaji-review/ticks.csv). Convert from the historical Tokyo datum to WGS84 as on the local panels. Also test treating the grid as WGS84 directly. Neither coordinate set receives the [local map correction](../station-registration/README.md). The panels have different scales and controls.

The comparison uses 63 hand-picked shoreline points in six sectors, measured on the original PDF raster. For each, compute [distance to a nearby outline](coastlines.csv) in WGS84 UTM zone 54 N using the project's GSHHG 2.3.7 full-resolution mainland coast and the Kasumigaura shoreline. Exclude the artificial edge shared by the two map tiles. These are modern boundaries. Reclamation, changes in lake level, changes in channels and the cartographer's simplification all affect the result. In particular the shortest distance to a shoreline poorly constrains motion along it. These distances cannot be interpreted as isotropic station errors.

[Median displacements by sector](sectors.csv) range from about 0.41 to 1.27 km with the historical datum. Sagami and Miura improve with that interpretation, while Bōsō and Kujūkuri improve without it. At Kasumigaura individual discrepancies reach about 4 km. Neither alternative convincingly corrects all sectors. A registration hypothesis that fits a single settlement can move other points unduly far.

The [Geospatial Information Authority of Japan](https://maps.gsi.go.jp/) reverse geocoder and municipality lookup supply **modern district names** at the 25 approximate map positions and KML 70–82. [Exact queries](districts.csv) and reply hashes preserve that check. A label can cross an administrative boundary or differ from the original excavation name. A dash in the area field is the service response.

## Overlap questions

[Ranked matches](comparisons.csv) include at least four KML stations per symbol and every station within 6 km. The distances are WGS84 ellipsoidal. Keep the mapped thickness, maximum pumice diameter in mm and reported occurrence class in separate columns throughout.

| Map records | Other observations | Working interpretation for the station audit |
|---|---|---|
| R007, 0.5 cm | 2.35 km from 76, Ichihara-Saihiro, also 0.5 | Likely the same reported locality within Ichihara. Seek excavation controls before counting two. |
| R008, 1 cm | Atsugi, about 6.8 km from 81 at Ayase, a presence only | Strong additional candidate. Preserve the original dot and its map-scale precision. |
| R009 and R010, each 1 cm | Two discrete Hadano dots, 2.17 and 1.09 km from 75, Tanzawa-Minoge, 1 cm | The dots supply two original observations. The closer R010 falls near 小蓑毛. One later identifier cannot duplicate both. |
| R011, presence, R012 and R013, both 2 cm | 70, Fujisawa-Ōba, has 2 cm. 77, Chigasaki-Tsutsumi, has a presence. | R012 is 1.08 km from 70 but geocodes to the same district as 77. R013 is 1.16 km from 77. Keep the position and thickness conflicts explicit. R011's maximum grain length of 10 mm cannot supply its thickness. |
| R014 and R015, both 2 cm | 74, Tobiyatsu, 3 cm | R014 and 74 both fall in 上吉沢 about 250 m apart. R015 lies in Tsuchiya 2.77 km from 74. Two locations and a conflicting value merit separate checks. |
| R001 and R025 | Yōkaichiba and Kasumigaura occurrences, 5.12 and 3.29 km from 80 and 73 | Preserve presence and verify against receiving-site evidence. At R025, 0.5 is a **maximum clast length in mm**. |

The other occurrences and open symbols stay in the ledger. In particular the open circles R018 and R019 are about 350 and 330 m from KML 66 and 65 with zero numerals. Even that spatial match supplies no detection limit. Do not infer exact zeros from the map.

## Reproduction

Run `python -m benchmarks.pacific_hoei_regional --verify` and `python -m pytest -q tests/test_pacific_hoei_regional.py` from the root. The default uses archived district readings and the project's installed coastlines. To recheck native map ink, run `python -m benchmarks.pacific_hoei_visual --my84 /path/to/1984.pdf` with Poppler installed. Each shoreline pick has a pixel under intensity 100 within a 3 × 3 neighbourhood. This is a location check. The correspondence to a shoreline remains a visual reading.

For optional GSI replay use `--geocoder /path/to/responses` with the municipal list at `cities.js` and replies named by record, for example `R008.json`. Retrieve from the original URLs in [the provenance file](provenance.json) and [query table](districts.csv). The online service may change. Investigate changed hashes as a new edition.
