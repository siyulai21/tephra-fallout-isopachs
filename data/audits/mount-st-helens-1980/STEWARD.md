# Pumice beneath the July surface in two Washington drainages

[Reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6fbcc53afae1814123b9690014b47303861fa506/data/inputs/mount-st-helens-1980-steward-reported.csv) · [Fitting survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6fbcc53afae1814123b9690014b47303861fa506/data/inputs/mount-st-helens-1980-steward-fitting.csv) · [Depths and locations](steward.csv) · [Phase register](../../inputs/mount-st-helens-1980-phases.csv) · [File hashes](steward-provenance.json)

Two July field sections extend the [Bilderback edition](bilderback.md) to 273 sites with 183 measurements, 83 lower bounds, six ranges and one upper bound. The phase register has 285 readings at 275 sections. The **middle pumice layer** supplies a conditional minimum for the May 18 fall at each new site. Use that depth once per section. Fitting evaluates each minimum at its lower endpoint.

## What Steward sampled

The USDA Forest Service Watershed Rehabilitation Team, led by John Pruitt, issued the [*Mount St. Helens Emergency Watershed Rehabilitation Report*](https://archive.org/download/nfsl_2_79836/p17053coll2_79836.pdf) on August 15, 1980. John Steward was the team's geotechnical engineer. The Engineering Soils and Materials Testing Laboratory forms preserve the actual sampling dates, locations and depths. The [physical properties appendix, PDF pp. 172–173](https://archive.org/download/nfsl_2_79836/p17053coll2_79836.pdf#page=172), distinguishes a fine surface layer, a middle pumice bed and basal black sand. The quoted 1½–6 inch range for pumice is regional. Use only the site-specific depths below.

| Section | Field evidence and laboratory sample | Middle layer in inches | Retained cm |
|---|---|---:|---:|
| MSH-ST13A1 | Upper Clearwater, 13A-1-M. [Summary](https://archive.org/download/nfsl_2_79836/p17053coll2_79836.pdf#page=174) and [0192-26-02, July 8](https://archive.org/download/nfsl_2_79836/p17053coll2_79836.pdf#page=182). Light gray, predominantly pumice, fragments to 2 inches. | ¼ to 2¾ | 6.35 |
| MSH-ST14A2 | Bean Creek, 14A-2-M (14-A-2-M on form). [Summary](https://archive.org/download/nfsl_2_79836/p17053coll2_79836.pdf#page=176) and [0193-26-03, July 10](https://archive.org/download/nfsl_2_79836/p17053coll2_79836.pdf#page=189). Gravelly, predominantly light gray pumice. | ¼ to 4 | 9.525 |

Subtract the upper contact from the lower and multiply by 2.54. The decimals reflect conversion. The two samples have 11.6% and 0.6% passing the No. 200 sieve, respectively. The contact depths, material descriptions and order support the same broad correlation despite this difference in fines.

## Attribution and limits

The report's [eruption chronology, PDF pp. 16–17](https://archive.org/download/nfsl_2_79836/p17053coll2_79836.pdf#page=16), describes heavy May 18 vertical fallout in these drainages. The main May 25 deposition was west and June 12 southwest, with lesser June deposition to the north. Both samples predate the July 22 northeast fall and August 8 activity. The [Clearwater description, printed p. 45](https://archive.org/download/nfsl_2_79836/p17053coll2_79836.pdf#page=46) reports no observed airborne blast material there. The [Bean–Smith section, printed pp. 53–56](https://archive.org/download/nfsl_2_79836/p17053coll2_79836.pdf#page=52) explicitly describes May 18 pumice fallout, blast debris and severe erosion. The upper Bean narrative gives ¼ inch ash, 3¾ inches pumice and 8 inches black sand. It corroborates that sampled middle thickness and adds no second site.

Compare [Waitt and Dzurisin, USGS PP 1250, p. 606](../../sources/mount-st-helens-1980/reinspection/pp1250-p606.jpeg), [p. 607](../../sources/mount-st-helens-1980/reinspection/pp1250-p607.png) and [p. 610](../../sources/mount-st-helens-1980/reinspection/pp1250-p610.png). At roughly 15 and 11 km northeast of the vent, coarse pumice above a darker sandy base is consistent with May 18 unit B. Tentatively assign the middle beds to **B**, with ambiguous attribution. Their measured intervals are complete as sampled. The sites remain partial. The descriptions cannot distinguish B2 from B4, demonstrate coverage of all of B, or exclude overlap with unit C. No independent geochemical tie is available.

* Upper Clearwater 0192-26-05 records a 0–¼ inch crust and 0192-26-01 black sand at 2¾–6¼ inches. Bean Creek 0193-26-06 has fine top ash at 0–¼ inch and 0193-26-04 black sand at 4–12 inches.
* Withhold both fine caps. C, D, the June fall and redistribution cannot be separated here. The basal sand may include B1 or A3, but the laboratory summary groups basal sand with material similar to pyroclastic flows. The forms do not establish an airborne fraction. The Bean bottom sample also has a conflicting location. Neither basal interval enters a sum.
* The minima assume negligible later coarse additions and no local concentration by runoff or slope movement. Compaction, the documented July erosion and differences between sampling depths and actual stratigraphic contacts remain sources of uncertainty.

## Reproducing the locations

Use the [BLM national cadastral section polygons](https://gis.blm.gov/arcgis/rest/services/Cadastral/BLM_Natl_PLSS_CadNSDI/MapServer/2/query?where=PLSSID+%3D+%27WA330090N0060E0%27+AND+FRSTDIVNO+IN+%28%2703%27%2C+%2712%27%2C+%2717%27%29&outFields=PLSSID%2CFRSTDIVID%2CFRSTDIVNO%2CFRSTDIVTXT&returnGeometry=true&outSR=4326&f=geojson), Willamette meridian, Washington T9N R6E. Approximate the centre of each quarter-quarter section by fractions of its section's longitude and latitude spans measured east and north from the southwest corner of the bounding box. These are area proxies with several hundred metres of positional uncertainty even if the labels are correct.

* **13A-1-M** prints NE¼ of SW¼ of section 3, **T9S**, R6E. That township lies in Oregon. Use T9N as a geographical correction, retaining the section, range and subdivisions. Section 3 in T9N R6E is consistent with upper Clearwater Creek ([Washington GNIS](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_WA_Text.zip) 1517844, source −122.0617601, 46.3184447) and the nearby Bean drainage. The report also mentions a section 3 road bridge in Clearwater. Use fractions ⅜, ⅜ to obtain −122.0448436, 46.2891051. A larger clerical error is possible.
* **14-A-2-M** and the top sample specify SE¼ of SE¼ of section 17, T9N R6E. Use fractions ⅞, ⅛ to obtain −122.0763806, 46.2567044. Section 12 on the basal sample lies east even of the Bean mouth (GNIS 1516212 at −122.0262018, 46.2228900). Keep the printed middle sample location without moving any underlying sand.
* The nearest previously fitted sections are USGS 247-12 for Clearwater (2.54 km, blast component) and CAREY1 for Bean Creek (1.47 km, 20 cm). Neither identifies the Forest Service samples.

## Other entries checked on 27 December 2026 UTC

Printed p. 45 also gives upper Clearwater depths of ¼, 1 and 3 inches against a rounded four-inch total. This conflicts with the dated profile if treated as the same exposure. Paradise Falls (GNIS 1524189) has a six-inch pumice layer between fine ash and sand. Its field date remains unresolved. Map 2 (PDF p. 232) shows more than one fallout episode and differs in the cap depths. Do not count the map symbols or use the August summary as another dated July sample.

Across the [materials summaries, PDF pp. 174–178](https://archive.org/download/nfsl_2_79836/p17053coll2_79836.pdf#page=174), Green River stop 1 lacks a legal location and 9B-2-T prints section 0. The fine ash alone cannot exclude June. Coldwater dam and South Fork Toutle have flow or debris substrates. Mt. Margaret records overlapping 0–15 inch samples. Jackson Creek and Spirit Lake outlet give sampling intervals without an isolated airborne bed. Stream-bank gravel and channel ash are unsuitable.

A separate check of [Skille et al. (1983), Fig. 3 and Table 3](https://objects.lib.uidaho.edu/iwdl/iwdl-cda_skille_1983.pdf#page=22), printed pp. 11, 13, 16, 30 and 42, resolves why the two land observations remain outside the [lake survey](preserved-beds.md). The authors distinguish one floodplain sampling site per river. The fall 1981 and 1982 ash averages are 3.0 and 4.7 mm near the Coeur d’Alene River and 9.0 and 9.0 mm near the St. Joe. They describe stable terrestrial ash. The figure lists CT and ST in its key but the map lacks matching labelled marks. The plotted CR and SR river stations represent separate samples. Do not transfer their mileages to the floodplain beds or count repeat years separately. The PDF SHA-256 is `7f5101bf456a2f7f9dfe192411132e862a701be6afc34244e990c34cf3253d81`.

SHA-256 of the Forest Service PDF is `aea507008d1b8f38a007bee3c67c106cfa785e2aa8789bd41822f9c82512670d`, BLM GeoJSON `b5f9e8a0e8d7bc59fc3de66945a8e600dc6447a0029137bed41e2b0605160645` and Washington GNIS ZIP `106138d20f657e31dd28806903dd7d4524bd066edade801c3a7659703f3bb6e7`.

## Effect on the reconstruction

The [primary volume](../../../eruptions/mount-st-helens-1980/README.md) changes from 0.9046 to 0.9059 km³. The map gives 4.61 and 5.12 cm at Upper Clearwater and Bean Creek, below both inferred minima. Geographic measured log loss rises from 1.677 to 1.682. Outer-band loss falls from 2.588 to 2.480. The sensitivity runs give 0.90492 km³ without either site, 0.90628 with both, 0.90580 without Upper Clearwater and 0.90444 without Bean Creek. Neither conditional correlation establishes an independent B map.

Sensitivity runs refit Steered Phase Shapes with 1,440 angles, 385 radii and the segmented volume estimator. Their common grid differs from the publication grid.
