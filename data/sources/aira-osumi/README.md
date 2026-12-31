# Sources for the Ōsumi pumice fall and later airborne ash

[Hikami and Mikata boreholes](../../audits/aira-osumi/hikami.md) · [Field readings](../../audits/aira-osumi/hikami.csv)

[Itai-Teragatani and Lake Biwa BB55](../../audits/aira-osumi/itai.md) · [Field register](../../audits/aira-osumi/itai.csv) · [Input receipt](../../audits/aira-osumi/iyo-provenance.json)

[Kawai, Yoshikawa and local AT logs](../../audits/aira-osumi/kawai-2001.md) · [Field register](../../audits/aira-osumi/kawai-2001.csv) · [Input receipt](../../audits/aira-osumi/iyo-provenance.json) · [Undivided AT beds](../../audits/aira-osumi/nara.csv)

[Four additional AT readings](../../audits/aira-osumi/yamato-at.csv) come from [Tsukawaki et al. (2012)](https://doi.org/10.24517/00029502), [Domitsu et al. (2002)](https://doi.org/10.5575/geosoc.108.545) and [Ishimura et al. (2010)](https://doi.org/10.5026/jgeography.119.775). See the [audit of contacts, positions and PDF hashes](../../audits/aira-osumi/PHASES.md#yamato-bank-oki-trough-and-two-land-sections) and the [input receipt](../../audits/aira-osumi/yamato-provenance.json).

Takarada et al. published two locality layers in the 2022 *Distribution Map of the Ito Ignimbrite and Associated Deposits*. The local ZIP preserves the upstream SHP, SHX, DBF, PRJ and encoding members for the 39 GSJ sites and 41 literature sites. The inventory identifies the entire upstream distribution by SHA-256 and every retained member by name and digest. Coordinates use JGD2000 and the original DBF thicknesses are centimetres. [GSJ releases](https://www.gsj.jp/Map/JP/lvi.html) · [Release and member hashes](upstream.json) · [Original point layers](fall-points.zip) · [GIS legend](https://www.gsj.jp/data/LVI/01/GSJ_MAP_LVI_01_2022_V01.zip)

The 33-site 2021 field release includes a workbook in metres and an illustrated outcrop-by-outcrop log. Join point number to Excel row number plus the printed field ID and coordinates. The audit retains the site descriptions, qualifiers and disagreements between the two files. [GSJ Open-File 721](https://www.gsj.jp/publications/pub/openfile/openfile0721.html) · [Field workbook](<Osumi thickness_table.xlsx>) · Outcrop log (osumi_thickness_text.docx, not redistributed; see GSJ Open-File 721)

Kobayashi, Hayakawa and Aramaki (1983) report site thicknesses, including minima, on Figure 3. Figure 1 identifies the 1,000 cm Igurusu profile and Figure 2 identifies the Shibushi and Miyazaki localities. The workbook, GSJ point layers, paper tables and field descriptions were checked first. Figure 3 supplies the missing field symbols and positions. The retained page was rendered at 1,520 pixels on the long side from PDF page 6, printed page 134. Pixel positions start at the upper left. [Original paper](https://doi.org/10.18940/kazanc.28.2_129) · [Source page](kobayashi-fig3.png) · [Selections](map-readings.csv) · [Graticule checks](map-controls.csv) · [Numbered map and close-ups](../../audits/aira-osumi/figures/README.md)

The paper is linked because permission to redistribute the PDF is unconfirmed. For local replay use an authorized copy at `figures/kobayashi1983.pdf` with SHA-256 `5576df3d0db7890a5895e2f6fae9f43cf7f85613d43d212908f1aa360f63f90f`. The following command reproduces the unrotated, uncropped source raster. The review plates crop that same page. [Kobayashi et al., Fig. 3, p. 134](https://doi.org/10.18940/kazanc.28.2_129) · [Pixel selections](map-readings.csv) · [Plate renderer](../../../benchmarks/japanese_caldera_maps.py)

```sh
pdftoppm -f 6 -l 6 -scale-to 1520 -png -singlefile figures/kobayashi1983.pdf kobayashi-fig3
```

[Field-record decisions](field-records.csv) · [Reconciled audit](../../audits/aira-osumi/README.md)

## Second review

The prefectural field cards retain the original DMS and longitude-degree corrections. The numerical values come from the station tables, profile descriptions and printed annotations. The two 1965 Shibushi landmarks use GSI standard tiles at zoom 13. The station CSV gives the tile address, chosen pixel and proxy uncertainty for each. [Museum transcriptions](museum-stations.csv) · [Reach positions](historical-positions.csv) · [Field and retrieval audit](../../audits/aira-osumi/second-review.md)

Fukushima and Kobayashi (2000) give the thickness of the combined fall layers in Figure 8. The retained unmarked pixels are the grayscale crop (174, 1244, 950, 2285) of PDF page 8 rendered with Poppler at a 2,800-pixel long edge. Coordinates start at the upper left of the crop. The SHA-256 of the publisher PDF is `d868112626bcb167beb62949acf5cffc7ef7614060060fa9a36b35d805317020`. The controls are corresponding points on the GSHHG high-resolution coastline. The measured scale and near-north-up chart constrain the similarity transform in EPSG:32652. The published register keeps all 19 marks and their dispositions. [Publisher PDF](https://www.jstage.jst.go.jp/article/kazan/45/4/45_KJ00001052822/_pdf/-char/ja) · [Pixel table](fukushima-pixels.csv) · [Control coordinates](fukushima-controls.csv) · [Annotated plate series](../../audits/aira-osumi/figures/fukushima.md)

The museum PDFs have SHA-256 hashes `19410053b2a597e92cfb5c3668e9a680fb2f603ba129e137b41a3c665bd19777` (volume 1), `5976d0ff064c74a3c9f0d500ac4be36f0e75074feb0fca9114158bff8c4934cb` (volume 2), `1ec3b9a8475ad187d4ca86b8292a9b238bb6984be3b8b2db145a5c5568b38389` (volume 3) and `b044ac9a72e7d6a17019ed49c60813c83bcdc2194f60b002f6b334913b64da5b` (volume 5). [Prefectural museum downloads](https://www.pref.kagoshima.jp/bc05/hakubutsukan/iimono/letsstudy/letsstudy.html)

## Opening phase and buried sections

Kawai and Miyake's source table includes Japanese place names, printed DMS, the opening phase and three later ash columns at distal sites. The proximal transcriptions retain the opening pumice column. The historic Tokyo datum is an interpretation. EPSG:4301 to WGS84 puts station 7 within 36 m of the modern survey. [Original article and Table 1](https://doi.org/10.5575/geosoc.105.597) · [Scanned table](kawai-table1.jpg) · [Transcription](kawai-miyake-table1.csv)

Nagaoka's Figure 17 is rotated on the printed page. Render PDF page 21 (printed p. 69) with the long edge at 2,400 pixels. The original retained crop is 1,080 × 1,050 pixels beginning at (310, 312). Fit an affine transform from the five printed graticule crossings to UTM 52N. Source pixels, raw values, possible repeats and dispositions are retained for all 13 field marks. [Source publication](https://cir.nii.ac.jp/crid/1572824501881266816) · [Original crop](nagaoka-fig17.png) · [Controls](nagaoka-controls.csv) · [Selections](nagaoka-pixels.csv) · [Numbered map and close-ups](../../audits/aira-osumi/figures/nagaoka.md)

Kubota et al.'s Appendix III (printed pp. 99–100, PDF pp. 20–21) places two independent ten-column tables side by side on each page. Transcribe within each half, retaining blank cells and signed elevations relative to the Japanese vertical datum (T.P.). Identifiers join to the ledger as K05 plus the printed number. For this table the first plane coordinate gives easting, the second northing. The Tokyo plane rectangular system II (EPSG:30162) reproduces the W3 wellhead within 35 m. Appendix I supplies the geological contacts at W3. The depth arithmetic, deeper-marker ceilings, non-bed observations and repeated 5 m spring assumption are described in the field audit. [Original paper](https://www.naro.go.jp/publicity_report/publication/archive/files/203-8.pdf) · [225-row transcription](kubota-appendix3.csv) · [W3 core log](kubota-w3-log.png) · [Borehole interpretations](../../audits/aira-osumi/distal-review.md#buried-pumice-at-kasanohara)

The publisher PDF SHA-256 values are `1b9ca634e3044d599590928a44af4baf4724a2a820ea90ead6bb5dcf6fb69a06` for Kawai and Miyake, `c5df67224d544973a30f099ee5afd25ebfbb1ac7bc3982892b0c8d9d5bf77317` for Nagaoka's scanned copy and `aa10bf6e89303484a34bf86deed4395d22fde904b8ae1a3675f3cd37f8792381` for Kubota et al. Each distributed crop and CSV has a separate digest. [Archive hashes](../../audits/aira-osumi/provenance.json) · [Distal field and excavation references](../../audits/aira-osumi/distal-review.md)
