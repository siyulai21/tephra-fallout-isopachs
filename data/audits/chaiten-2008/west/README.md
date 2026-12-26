# A western addition to the Chaitén survey

[Read the original evidence first](CHECKLIST.md) · [Source register](../../../sources/chaiten-2008/west/README.md) · [43 additional decisions](additions.csv) · [Location checks](positions.csv) · [Survey coverage](coverage.csv) · [Receipt](provenance.json)

The coastal survey adds one observation, **about 2 mm of fine ash at Chumildén by 2 June 2008**. The source is a contemporaneous field report in Spanish. The locality was identified independently through dated accounts, the Chilean school register, census geography and named features. The location is a settlement proxy 37.20 km NNW of the adopted vent. The observers describe gusts redistributing ash in the populated area. They give no plot, instrument, exposure interval or start of deposition. Use this reading as one conditional estimate in an asynchronous deposit survey, with possible gains or losses. No erosion adjustment or local minimum was applied.

Only one row changes the reconstruction. In the earlier 328-site survey the nearest usable position is 26.58 km away. At 25 km and beyond, the N, NW and W sectors of the earlier survey contain no retained observations. This is a meaningful new constraint, even though the timing and cause of the local ash accumulation remain unresolved.

## Keep the comparisons separate

1. [Pre-inclusion plan](PLAN.md) and [prediction and critique](challenge/README.md). Five preliminary predictions had already been seen. The 328-site field is frozen. The 2 mm report far exceeds the pointwise predictions throughout the locality. Other spatially held-out estimates demonstrate substantial undercoverage. These calculations alone cannot distinguish a missing episode of fallout from localized collection, redistribution or a source error.
2. [Transport follow-up](transport/PLAN.md). Independent weather and imagery checks were specified after the initial anomaly. Separate possible ash transport aloft from surface movement and wetting.
3. [Coastal survey](../../../replay/chaiten-2008-coastal-reported.csv) and [model input](../../../replay/chaiten-2008-coastal-fitting.csv). They preserve the [328-site report](../../../replay/chaiten-2008-composite-reported.csv) and [model input](../../../replay/chaiten-2008-composite-fitting.csv) byte for byte before the extra line. Inclusion and alternative readings test model influence. A refit using the point cannot validate the point. The [two reconstructed northern beds](../supplementary/) are a separate experiment.

The ledger consists of the [original decisions](../localities.csv) followed by the [extension](additions.csv). Extra rows include comments on reports of the same occurrence, alternate units, suspended ash, pumice, mud, shipboard depth and positions that cannot be established. None is a second independent measurement at Chumildén. The number of reviewed rows reflects documentary decisions. The earlier [76 archived probes](../archive-sites.json) also remain unchanged.

## Why the Talcán report was not added

The [10th report, p. 34](https://www.ign.gob.ar/descargas/cnuggi/chaiten.pdf#page=34) states a thickness of 0.5–1.0 mm on parts of the vessel *Aquiles* around midday on 15 May. It also records ashfall on Talcán Island. Later summaries can give the impression that both locations had the quoted thickness. The Spanish sentence identifies the measuring surface only on the vessel. Nearby reports put the ship west of the volcano on 11 May and in the northern bay of Talcán on 20 May. Neither position can be transferred to 15 May. Even a known track would leave the exposure and collection efficiency of a moving ship uncertain. Keep only the island occurrence and ship's unlocated observation in the record.

## Replay

Run `python -m benchmarks.andes_chaiten_west --verify` and `python -m pytest -q tests/test_andes_chaiten_west.py tests/test_andes_chaiten_challenge.py` from the project root. [The source notes](../../../sources/chaiten-2008/west/README.md) explain how to verify the original documents. The [prediction audit](challenge/README.md) gives the versioned commands for the signed model and an independent refit. See the [parent survey](../README.md) for baseline measurements, stratigraphy and alternative choices.
