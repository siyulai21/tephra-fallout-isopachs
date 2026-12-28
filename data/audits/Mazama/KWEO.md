# Mazama ash on a Jefferson County cinder cone

The [Kweo description](https://soilseries.sc.egov.usda.gov/OSD_Docs/K/KWEO.html) adds one **63.5 cm conditional ceiling** to the [Blue Mountains inventory](BLUES.md). The [375 sites](https://github.com/siyulai21/tephra-fallout-isopachs/blob/061d0c0479e127b239055031968db0f29a6a7781/data/inputs/mazama-kweo-reported.csv) include 160 ceilings, 131 minima, 31 ranges and 53 measurements. The [Kweo phase register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/061d0c0479e127b239055031968db0f29a6a7781/data/inputs/mazama-phases.csv) has 588 rows at 384 sections. [Fitting survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/061d0c0479e127b239055031968db0f29a6a7781/data/inputs/mazama-kweo-fitting.csv)

## Field basis and location

USDA NRCS, July 2003 revision, *Typical Pedon* and *Remarks*. On 18 September 1984 the crew logged litter at 0–1 inch, A at 1–14 and AC at 14–26. The andic package ends at a clear wavy contact with loose cinders. The survey assigns its fine-earth ash to Mount Mazama. Use (26 − 1) × 2.54 once at NRCS-KWEO. The 20–35 inch series range and lab comparison with Smiling S87OR-031-004 add no readings.

Infer a complete local package from the cover and basal contact. The 32% average cinder content in the upper control interval can enlarge its thickness. The ceiling assumes that the mineral mantle still encloses the local fall and remains at least as thick. Export from this convex 33% slope, compaction or transfer into voids below AC could violate it. Omit Kweo to remove that assumption. Retain one undifferentiated bed with unknown phase attribution. Neither independent dating nor separate basal ash, pumice, divider or co-ignimbrite depths are available.

*Type Location* gives 44°31′16″ N, 121°38′58″ W. Convert to 44.5211111, −121.6494444 as a proxy of unspecified datum. This falls inside [BLM NW¼ NW¼](https://gis.blm.gov/orarcgis/rest/services/Land_Status/BLM_OR_PLSS/MapServer/5/query?where=FRSTDIVID%3D%27OR330120S0090E0SN220%27&outFields=SECDIVID%2CSECDIVLAB&returnGeometry=true&outSR=4326&f=json) of §22 T12S R9E, Willamette meridian. The 3,520 ft field elevation is 1,073 m, about 50 m above [USGS 3DEP](https://epqs.nationalmap.gov/v1/json?x=-121.6494444444&y=44.521111111&units=Meters&wkid=4326&includeDate=False). Allow several hundred metres of location uncertainty. Round Lake B2020-054, the nearest earlier section by WGS84 geodesic, lies 13.96 km away.

## Search on 28 December 2026 UTC

Searched 24,928 text descriptions in the [NRCS registry](https://github.com/ncss-tech/OSDRegistry/tree/b13c37ebe8de7fe4a455e0fa60f6d0b08686972b/OSD), including tentative series outside the earlier parent-material filters. Case-insensitive Mazama, Masama or Crater Lake returned 128 names. After matching the Paulina and Blue Mountains screens and earlier local soil ledgers, 25 names required review. Two repeat [Rainier pits](RAINIER.md). Fifteen use place or soil names alone. Aval cites another soil, Caldwell suggests a future investigation, Bolletto and Ludi contain colluvium, Morehouse has windblown sand, and Thornlake and Tonor contain lake deposits. Only [Kweo](https://github.com/ncss-tech/OSDRegistry/blob/b13c37ebe8de7fe4a455e0fa60f6d0b08686972b/OSD/K/KWEO.txt) adds a located mantle. Associated [Smiling](https://soilseries.sc.egov.usda.gov/OSD_Docs/S/SMILING.html) lacks the eruption tie. Comparable [Bluesters](https://soilseries.sc.egov.usda.gov/OSD_Docs/B/BLUESTERS.html) lacks a protected upper contact.

SHA-256 of Kweo HTML, registry text, BLM response and 3DEP response in order

```
0319a07ecc32b93d5102aac6ab10f9b30fd573781b72db377678023b0755be7a
81f1964476055b283a14dd9191cbf795e6ad2cb2a675dce76628d544e749eab6
8decd3edd529ab623d776c2c0762987a17649e692467a3e2494447f700118b3d
ead19a2e4ef53f01366ca63004184d779f983bf7d1c9b7efcf5f1c4ea5ad255c
```

## How much does the ceiling constrain the field?

The [Kweo reconstruction](https://github.com/siyulai21/tephra-fallout-isopachs/blob/061d0c0479e127b239055031968db0f29a6a7781/eruptions/mazama/README.md) gives 109.867 km³ against 109.880 previously. Geographic and outer-band log losses remain 1.748 and 1.488 at three decimals. The mapped median at Kweo is 10.60 cm. In exploratory refits at 385 radii and 1,440 angles the retained, doubled (127 cm) and omitted ceilings give 109.840, 109.844 and 109.853 km³ respectively. The small response is consistent with a weak ceiling. It gives little information about how much of the mantle is primary ash.
