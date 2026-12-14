# Undivided Hōei pumice beneath cultivated fields at Yubune Castle

Katsumata, Nasu and Takahashi (2019), [湯船城跡他](https://doi.org/10.24484/sitereports.54343), Shizuoka Prefectural Archaeological Center, series 58, [operator record](https://sitereports.nabunken.go.jp/ja/54343). Site 10, Yanagishima, Oyama Town. This reading refers to the **north wall of TR17 at Yubune Castle**, distinct from other TR17 trenches in the same volume. The 2015 fiscal year survey ran 20 November 2015 through 26 February 2016. The [control data](../../../sources/fuji-hoei-revision/yubune-2019/controls.json) identify the full report, exact page numbers and PDF vectors. The publisher’s PDF stays external.

### Phase, preservation and chronology

Pages 33–34 and Fig. 18 place layer V directly on the cultivated surface VIa under successive layers of scoria. V is dull yellow-orange dacitic pumice, explicitly correlated to **Ho-I** as a group. Neither this section nor the discussion on p. 81 supplies an internal change of material assignable to the A/B boundary. The reported 2–3 cm and over 5 cm refer to **clast diameters**. Pumice filled hollows in ploughed ground. An intact basal contact permits a geometrical constraint on preserved material at a section, while redistribution between furrows can change thickness relative to primary fallout.

The top of VI is about a metre below ground at this trench and nearly two metres below ground in some trenches. Layer I includes soil and affected ground. The authors warn of reversals, runoff and loss on steeper sectors and withhold a direct correspondence of II–IV to Ho-II through IV. Keep those depths, the cited 1–1.5 m historical village estimate and the 128 cm hazard-map contour separate from direct deposit readings. The report assigns the same lunar date 宝永四年十一月二十三日 to both 15 December on p. 33 and 16 December on p. 127. Use the latter for eruption onset, consistent with the site-wide evidence reviewed [here](../EVIDENCE.md). The survey shows a single basal succession.

### Trench and thickness checks

* Fig. 19, p. 35, and p. iv give national grid VIII at 10 m intervals. Easting increases up the printed page. Northing decreases to the right. Derive both scales separately from the grid ticks. Convert the trench polygon centroid to geographic coordinates using JGD2011 as a working interpretation of the world datum. Treat these as approximate WGS84. The trench location within the outline remains uncertain by several metres. The [inferred position](positions.csv) is 74 m from the general site in the report abstract on PDF page 190. Exchanging the axes misses by 160 km.
* [Nearby stations](nearby.csv) include the corrected [1984 station positions](../station-registration/README.md) and the [KML](../../fuji-1707/layer-table.csv) within 1.5 km. The closest marks are 671 m and 748 m away respectively. Distances alone cannot identify one measured thickness with a given sum. This excavation postdates both datasets.
* Fig. 18 vertical scale from 388 to 389 m is 141.841 PDF points per metre. Evaluate both cubic contacts at each integer x within their common domain. [All 76 readings](depths.csv) belong to **one graphic**. Centre-line thickness varies from 7.67 to 8.11 cm. Adding half of each line width vertically gives a maximum of 8.36 cm. This checks graphic scale, with no allowance for field or drawing error.
* Omit from direct A thickness. If testing whether Ho-I can constrain the preserved fraction, use a separate rounded-up **9 cm ceiling** here. This admits an unquantified, possibly absent A component and assumes the chart approximates local bed thickness. The figure supplies neither a fraction nor a detection threshold. Test that assumption against complete sections before treating such inequalities as sampling information.

### Reproduction

[Code](../../../../benchmarks/pacific_hoei_yubune.py) · [Tests](../../../../tests/test_pacific_hoei_yubune.py) · [Hashes](provenance.json)

Run `python -m benchmarks.pacific_hoei_yubune --verify` and `python -m pytest -q tests/test_pacific_hoei_yubune.py`. To verify the source PDF, add `--pdf /path/to/54343.pdf` to the first command, with optional PyMuPDF 1.26.6 installed. The source check verifies the SHA-256, plotted trench outline, axis ticks and section strokes.
