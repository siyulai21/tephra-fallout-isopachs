# What fixes the origin of the two early fallout surveys?

[Survey audit](README.md) · [Position and terrain checks](vent-registration.json) · [Optical comparison](origin/summit.jpg) · [Image and map provenance](../../sources/soufriere-st-vincent-2021/README.md)

For both units we use **696856 E, 1474557 N in WGS84 UTM zone 20N**, equivalent to approximately **61.18251° W, 13.33187° N**. The digits identify a reproducible modelling assumption. They cannot locate an individual explosion to the nearest metre. The two alternative origins in the [prefit protocol](PROTOCOL.md) move the centre 147 or 238 m, enough to change bearings appreciably at stations only about a kilometre away.

The [recorded coordinate](u1/provenance.json) keeps the projection used to prepare both surveys. Two projection builds returned latitudes of 13.33187371018423° and 13.331873710184228°. This final binary digit mattered to the byte comparison. The [replay](../../../benchmarks/st_vincent_evidence.py) checks the stored longitude and latitude against the original UTM pair in both directions to within one micrometre, then uses the recorded pair. That tolerance tests the computation. It has no bearing on vent uncertainty. The accepted CSVs, alternative inputs, positions and hashes are unchanged.

## Which point is the source?

| Evidence | Approximate location in zone 20N | Interpretation |
|---|---|---|
| [PEST and Tephra2 archive](../../sources/soufriere-st-vincent-2021/inversion-check.json) | 696856 E, 1474557 N | Same pair in seven configuration or vent files, both units. Six also give 780 m elevation. Adopted to compare the same survey about a documented origin. |
| [Gueugneau et al.](https://doi.org/10.1144/SP539-2022-290) Figs 3 and 7 | 696620 E, 1474590 N and 696710 E, 1474540 N | Radar-informed centre marks registered to terrain. Use as two alternative hypotheses. |
| [Joseph et al.](https://doi.org/10.1038/s41467-022-31901-4) Fig. 9 | 696550 E, 1474590 N | Source of the 2020–21 effusive dome according to the plotted marker. Roughly 310 m west of the adopted origin. |
| [Frey et al.](https://doi.org/10.6084/m9.figshare.23179831.v1) S1 dome sample | 696620 E, 1474470 N | A sampling location 254 m away. Cannot assign it to the early explosive vent. |
| [Constantinescu et al. Fig. 1](../../sources/soufriere-st-vincent-2021/constantinescu-figure1.jpeg) and [Fig. S2](../../sources/soufriere-st-vincent-2021/constantinescu-s2.png) | 697150 E, 1475450 N and 697260 E, 1475530 N | The hashed 2021 crater and the volcano triangle plot about 940 m and 1,050 m northeast of PEST. Their position conflicts with the southwest explosive-crater evidence. |

The numerical workflow uses the pair of horizontal coordinates. Check zone and order by projecting the source tables against the matching UTM positions in the inversion archive, and by independently mapping the coincident Horwell and Frey stations. See the [geographic checks](MAPS.md#geometric-checks). The 780 m configuration elevation is consistent in scale with the neighbouring pre-event surface. The nearest resampled GLO-30 values are about 762 m at PEST, 761 and 782 m at the radar alternatives, and 1,009–1,059 m at the two locator symbols. This is a coarse diagnostic of summit setting. A pre-eruption digital surface model is a poor proxy for vent altitude during excavation.

[Cole et al.](https://doi.org/10.1144/SP539-2022-292) report a roughly 600 m diameter crater in the **southwest** part of the summit crater by the Capella acquisition at 14:03 UTC on 10 April, during U2. The authors infer destruction of almost all the new dome and roughly 60% of the 1979 dome at this stage. The [May GVP bulletin](https://doi.org/10.5479/si.GVP.BGVN202105-360150) reports an 800 m crater and destruction of both domes in its 10 April account. The observation time and feature definitions in these descriptions may differ. [Gueugneau et al.](https://doi.org/10.1144/SP539-2022-290) Fig. 2 compares 10 and 23 April imagery, recording morphological change. A 300 m radius about either registered radar mark would encompass the PEST pair. We have no basis for assuming an exactly circular crater, a fixed centre through U1 and U2 or a unique phase-specific vent. Both radar maps rely on related evidence and share a terrain base.

## Recovering the radar-informed marks

The two figures in the Gueugneau accepted manuscript show **simulation results** for concentrated currents and ash-cloud surges. A small cross inside each model source disk is explicitly labelled as the centre of the new crater from radar images. We register that annotation. Neither run's deposit nor the disk radius supplies fallout observations. The text describes a preliminary simulation on 10 April and Fig. 3's caption dates the simulation to 11 April. Fig. 7 shows a later source configuration. The model used Pléiades terrain reduced to 8 m and an extension using UWI-SRC data. The map graticules cannot safely locate the marks. In Fig. 3 the labelled northing at the mark is roughly 1479400, far north of the actual crater area. In Fig. 7 the labelled northings increase **downward** despite the north arrow and coast.

The [registration script](../../../benchmarks/st_vincent_crater.py) reads the original JPEG streams by pinned hash in the accepted PDF. It uses integer pixel centres with (0, 0) at upper left, positive x right and y down.

| Figure | Pick in px | Registration crop x, y half-open | Nominal px per m | Matched samples | Correlation | Largest half-map shift |
|---|---:|---|---:|---:|---:|---:|
| 3A | 1023, 210 | [440, 1268), [58, 685) | 0.109 | 7,126 | 0.754 | 17.9 m |
| 7 | 900, 296.5 | [81, 1382), [29, 794) | 0.1445 | 12,349 | 0.755 | 9.1 m |

1. Resample the archived one-arcsecond Copernicus GLO-30 tile N13 W062, treating the northwest sample as a point at 62° W, 14° N. Bilinear interpolation onto a 20 m grid supplies elevations at 550 × 450 centres from 690010 E, 1478990 N southeastward. The outputs are checked for finite values, relief range and map scale.
2. Search the full feasible 20 m translation grid. Compare band-filtered grayscale texture to both horizontal components of a terrain normal using the sum of squared normalized correlations. This allows either contrast polarity. The top matches put the marks near 696620 E, 1474574 N and 696704 E, 1474533 N.
3. Sample every sixth native pixel in the interior where the centre and at least 70% of a 13 × 13 window are nearly grey. Channel range must be below 11 and mean brightness between 16 and 246. This suppresses most deposit colours. Match local texture to filtered northwest illumination, solving jointly for translation, a free two-dimensional affine correction and brightness gain with a soft-L1 loss. Require solver convergence, correlation ≥0.6 and a shift ≤50 m from the coarse match.
4. Refit four overlapping subsets separately using the east, west, north or south half of retained points. The [full results](vent-registration.json) give 696615.7 E, 1474584.9 N and 696707.1 E, 1474537.9 N before rounding. A separate implementation by the director, sharing the pixel picks and DEM, recovered both to within 1 m of those values. The ~103 m separation between figures exceeds the observed half-map shifts. These internal variations do not include the error in choosing or drafting the symbol, radar geolocation, the terrain base or the physical source.

We therefore keep the rounded alternatives separate. Fitting relative to either position changes the reference frame of the complete survey. It does not translate the stations.

## Optical cross-check after the prefit decisions

[Unannotated windows](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/soufriere-st-vincent-2021/origin/summit-tci.png) · [Annotated SVG](origin/summit.svg) · [JPEG preview](origin/summit.jpg) · [Position checks](origin/position-check.csv)

![St Vincent summit before and after April 2021, with proposed source positions](origin/summit.jpg)

A search of Sentinel-2 Level-2A scenes returned six windows for visual inspection. This is an exploratory check on source plausibility. It was added after registering the two principal choices and alternatives. No fitted field or volume entered the check.

- **3 January 2021.** A dark oval near (112, 160) in the 300-pixel window lies on the southwest side of the older dome. Its apparent centre is about 22 m from the plotted Joseph vent, consistent with the effusive interpretation. The PEST position is around 330 m away.
- **5 and 30 September 2021 and 3 April 2022.** There is a persistent pale, textured central area in a wider depression. On 5 September the initial estimate for the relief feature was about (126, 149). The director independently picked the centre of the pale area near (138, 145), with an apparent edge spanning roughly x=105–171 and y=111–180 inside a broader region near x=80–195 and y=95–201. These feature definitions differ. The centres are about 125 m apart. The adopted PEST origin lies about 200–240 m from them. Both radar alternatives lie about 120–230 m away. All three plot inside the approximate central region. F1 and S2 lie about 790–1,020 m away to the northeast. A persistent visible patch can reflect post-eruption alteration, retained water or drainage. Its centre need not coincide with the April source.
- **18 January and 5 September 2022.** Strong shadow and partial cloud reduce confidence. These dates are shown because they pass the same scene screen. Neither is needed to position the source.

None of these images resolves a U1 or U2 explosion. The most useful post-event scenes were acquired months later. Cloud, shadow, uneven illumination, changing crater morphology and relief displacement during orthorectification can move apparent edges. Elevation changes since the reference terrain used for correction are especially relevant on the crater floor. A 10 m sampling interval does not imply 10 m geolocation accuracy.

### Optical search and extraction

[Catalogue queries](origin/catalog-queries.csv) · [Scene choices](origin/catalog-scenes.csv) · [Byte ranges and hashes](origin/catalog-ranges.csv) · [Local class counts](origin/scene-check.csv) · [Rebuild](../../../benchmarks/st_vincent_summit.py)

We queried Earth Search `sentinel-2-l2a` over St Vincent and its summit in eight date intervals from 1 January 2021 through 31 January 2023. Each query returned all listed items at retrieval. Retain tile 20PPV and, where several products represent a date, choose the lowest catalogue cloud percentage for the whole tile. The result contains 151 dates. A duplicate with better visibility on the summit could be missed. The historic catalogue-response hashes document the search. The pinned scene names, dates, URLs and per-range hashes support direct replay without mutable catalogue responses.

Read the 16 KiB TIFF header and the compressed source block containing the summit. Verify the pixel-area tie point (600000, 1500000), units, EPSG:32620, dimensions, band layout and horizontal predictor. The 3 km square starts at **695400 E, 1476200 N**. The classification layer is 20 m. Count classes on rows 55–104, columns 38–95 in that square, zero based and inclusive. The screen retains dates with less than a quarter of 2,900 cells classified 8–11, combining medium- and high-probability cloud, cirrus and snow/ice. This was chosen during exploration and leaves shadow, dark surfaces, unclassified cells and possible missed cloud. On 5 September 2022, for example, 2,245 cells are assigned to class 3.

The six visible windows are true-colour products sampled at 10 m. In the same projected CRS, pixel indices of position (E, N) are `x = (E − 695400)/10 − 0.5` and `y = (1476200 − N)/10 − 0.5`. A separate GDAL read over each source block reproduced all 151 classification subsets and all six RGB windows byte for byte. Reproduction checks these digests and preserves the original 8-bit values in the PNG.

## Reproduction

The [source retrieval instructions](../../sources/soufriere-st-vincent-2021/README.md) cover the manuscript and terrain files. Use an external cache. The optical range check requests 314 small headers or image blocks. Subsequent checks use the cache. The final optional `--raster` flag requires Inkscape to regenerate the JPEG preview.

```sh
python -m benchmarks.st_vincent_crater --cache "$CACHE"
python -m benchmarks.st_vincent_summit
python -m benchmarks.st_vincent_summit --cache "$CACHE/summit" --fetch
```

Add `--write` to regenerate each script's products. If the original STAC search responses are available by the names in the query register, `--catalog DIRECTORY` additionally verifies the selection and asset URLs. The radar map imagery remains in its source publication.

Contains modified Copernicus Sentinel data (2021, 2022). The modifications are crops, juxtaposition, classification statistics, source-location marks and scale bars. The terrain calculations use Copernicus GLO-30. [Full terrain acknowledgement and licence](../../sources/soufriere-st-vincent-2021/README.md#terrain-coast-and-weather)
