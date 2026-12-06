# Sources for the Ōsumi pumice fall

Takarada et al. published two locality layers in the 2022 *Distribution Map of the Ito Ignimbrite and Associated Deposits*. The local ZIP preserves the upstream SHP, SHX, DBF, PRJ and encoding members for the 39 GSJ sites and 41 literature sites. The inventory identifies the entire upstream distribution by SHA-256 and every retained member by name and digest. Coordinates use JGD2000 and the original DBF thicknesses are centimetres. [GSJ releases](https://www.gsj.jp/Map/JP/lvi.html) · [Release and member hashes](upstream.json) · [Original point layers](fall-points.zip) · [GIS legend](GIS-readme.pdf)

The 33-site 2021 field release includes a workbook in metres and an illustrated outcrop-by-outcrop log. Join point number to Excel row number plus the printed field ID and coordinates. The audit retains the site descriptions, qualifiers and disagreements between the two files. [GSJ Open-File 721](https://www.gsj.jp/publications/pub/openfile/openfile0721.html) · [Field workbook](<Osumi thickness_table.xlsx>) · [Outcrop log](osumi_thickness_text.docx)

Kobayashi, Hayakawa and Aramaki (1983) report site thicknesses, including minima, on Figure 3. Figure 1 identifies the 1,000 cm Igurusu profile and Figure 2 identifies the Shibushi and Miyazaki localities. The workbook, GSJ point layers, paper tables and field descriptions were checked first. Figure 3 supplies the missing field symbols and positions. The retained page was rendered at 1,520 pixels on the long side from PDF page 6, printed page 134. Pixel positions start at the upper left. [Original paper](https://www.jstage.jst.go.jp/article/kazanc/28/2/28_KJ00003453579/_article/-char/en) · [Source page](kobayashi-fig3.png) · [Selections](map-readings.csv) · [Graticule checks](map-controls.csv) · [Numbered map and close-ups](../../audits/aira-osumi/figures/README.md)

The retained original PDF has SHA-256 `5576df3d0db7890a5895e2f6fae9f43cf7f85613d43d212908f1aa360f63f90f`. The following command reproduces the unrotated, uncropped source raster. The review plates crop that same page. [Original PDF](figures/kobayashi1983.pdf) · [Pixel selections](map-readings.csv) · [Plate renderer](../../../benchmarks/japanese_caldera_maps.py)

```sh
pdftoppm -f 6 -l 6 -scale-to 1520 -png -singlefile figures/kobayashi1983.pdf kobayashi-fig3
```

[Field-record decisions](field-records.csv) · [Reconciled audit](../../audits/aira-osumi/README.md)

## Second review

The prefectural field cards retain the original DMS and longitude-degree corrections. The numerical values come from the station tables, profile descriptions and printed annotations. The two 1965 Shibushi landmarks use GSI standard tiles at zoom 13. The station CSV gives the tile address, chosen pixel and proxy uncertainty for each. [Museum transcriptions](museum-stations.csv) · [Reach positions](historical-positions.csv) · [Field and retrieval audit](../../audits/aira-osumi/second-review.md)

Fukushima and Kobayashi (2000) give the thickness of the combined fall layers in Figure 8. The retained unmarked pixels are the grayscale crop (174, 1244, 950, 2285) of PDF page 8 rendered with Poppler at a 2,800-pixel long edge. Coordinates start at the upper left of the crop. The SHA-256 of the publisher PDF is `d868112626bcb167beb62949acf5cffc7ef7614060060fa9a36b35d805317020`. The controls are corresponding points on the GSHHG high-resolution coastline. The measured scale and near-north-up chart constrain the similarity transform in EPSG:32652. The published register keeps all 19 marks and their dispositions. [Publisher PDF](https://www.jstage.jst.go.jp/article/kazan/45/4/45_KJ00001052822/_pdf/-char/ja) · [Pixel table](fukushima-pixels.csv) · [Control coordinates](fukushima-controls.csv) · [Annotated plate series](../../audits/aira-osumi/figures/fukushima.md)

The museum PDFs have SHA-256 hashes `19410053b2a597e92cfb5c3668e9a680fb2f603ba129e137b41a3c665bd19777` (volume 1), `5976d0ff064c74a3c9f0d500ac4be36f0e75074feb0fca9114158bff8c4934cb` (volume 2), `1ec3b9a8475ad187d4ca86b8292a9b238bb6984be3b8b2db145a5c5568b38389` (volume 3) and `b044ac9a72e7d6a17019ed49c60813c83bcdc2194f60b002f6b334913b64da5b` (volume 5). [Prefectural museum downloads](https://www.pref.kagoshima.jp/bc05/hakubutsukan/iimono/letsstudy/letsstudy.html)
