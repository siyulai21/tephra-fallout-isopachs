# Sources for the Ōsumi pumice fall

Takarada et al. published two locality layers in the 2022 *Distribution Map of the Ito Ignimbrite and Associated Deposits*. The local ZIP preserves the upstream SHP, SHX, DBF, PRJ and encoding members for the 39 GSJ sites and 41 literature sites. The inventory identifies the entire upstream distribution by SHA-256 and every retained member by name and digest. Coordinates use JGD2000 and the original DBF thicknesses are centimetres. [GSJ releases](https://www.gsj.jp/Map/JP/lvi.html) · [Release and member hashes](upstream.json) · [Original point layers](fall-points.zip) · [GIS legend](GIS-readme.pdf)

The 33-site 2021 field release includes a workbook in metres and an illustrated outcrop-by-outcrop log. Join point number to Excel row number plus the printed field ID and coordinates. The audit retains the site descriptions, qualifiers and disagreements between the two files. [GSJ Open-File 721](https://www.gsj.jp/publications/pub/openfile/openfile0721.html) · [Field workbook](<Osumi thickness_table.xlsx>) · [Outcrop log](osumi_thickness_text.docx)

Kobayashi, Hayakawa and Aramaki (1983) report site thicknesses, including minima, on Figure 3. Figure 1 identifies the 1,000 cm Igurusu profile and Figure 2 identifies the Shibushi and Miyazaki localities. The workbook, GSJ point layers, paper tables and field descriptions were checked first. Figure 3 supplies the missing field symbols and positions. The retained page was rendered at 1,520 pixels on the long side from PDF page 6, printed page 134. Pixel positions start at the upper left. [Original paper](https://www.jstage.jst.go.jp/article/kazanc/28/2/28_KJ00003453579/_article/-char/en) · [Source page](kobayashi-fig3.png) · [Selections](map-readings.csv) · [Graticule checks](map-controls.csv) · [Numbered map and close-ups](../../audits/aira-osumi/figures/README.md)

The retained original PDF has SHA-256 `5576df3d0db7890a5895e2f6fae9f43cf7f85613d43d212908f1aa360f63f90f`. The following command reproduces the unrotated, uncropped source raster. The review plates crop that same page. [Original PDF](figures/kobayashi1983.pdf) · [Pixel selections](map-readings.csv) · [Plate renderer](../../../benchmarks/japanese_caldera_maps.py)

```sh
pdftoppm -f 6 -l 6 -scale-to 1520 -png -singlefile figures/kobayashi1983.pdf kobayashi-fig3
```

[Field-record decisions](field-records.csv) · [Reconciled audit](../../audits/aira-osumi/README.md)
