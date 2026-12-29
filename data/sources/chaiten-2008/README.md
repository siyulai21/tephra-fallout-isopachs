# Chaitén source register and recovery

The [coastal extension](west/README.md) documents the new mainland observation at Chumildén, the reason to exclude the ship's numerical depth from Talcán and the original Chilean reports and gazetteers. The following register applies to the earlier 328 sites, all retained.

[Original file identifiers, dates and SHA-256](originals.csv) · [Checksums of the reusable evidence](SHA256SUMS) · [Field decisions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/README.md) · [Survey search record](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/SEARCH_AND_GAPS.md)

The 36 entries in `originals.csv` identify the editions inspected. `local_name` is a reproducible scratch filename. `public_locator` gives a public landing page or download. Obtain the stated edition under its own terms. A repository cover page or replacement supplementary file can change the hash, PDF page numbers and figure paths. If a hash differs, check which edition changed before updating any marks. Do not store private papers, page crops or account-specific links in this project.

## Survey materials

| Keys in originals.csv | Factual records | Location in the source |
|---|---|---|
| W | [Appendix G](Watt-G.csv), [photographs](Watt-photos.csv), [Fig. 5.3 paths](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/watt/README.md) | DPhil pp. 353–355, PDF 189–191, both groups of four columns, and figure captions in the Chaitén chapter. Thickness in mm. |
| M, M1, M2 | [Both supplements](Martin-S1-S2.csv) | Seven lake-survey columns in supplementary Table 1 and 50 vegetation entries in Table 2. Parentheses retain the later resurvey. |
| A3 | [UTM](Alfano-thesis-sites.csv), [cells](Alfano-thesis-cells.csv), [second reading](Alfano-thesis-check.txt) | [UNIGE 18489](https://archive-ouverte.unige.ch/unige:18489), pp. 82–87, PDF 101–106 including the repository cover. Tables A3.1–6. Layer thickness in cm. |
| A11 | [Location map](Alfano-1.csv), [logs](Alfano-bars.csv), [contacts](Alfano-contacts.csv), [phase labels](Alfano-4.csv), [composite symbols](Alfano-5-markers.csv), [labels](Alfano-5-labels.csv), [leaders](Alfano-5-leaders.csv), [associations](Alfano-5-links.csv) | [UNIGE 30282](https://archive-ouverte.unige.ch/unige:30282), Figs. 1–5 on PDF pages 4, 5, 7, 10 and 11. [Location rereads](Alfano-1-reread.csv) and [log assignments](Alfano-2-3.csv) preserve manual decisions. |
| A16, A16-S1, A16-S2 | [SM1.A](Alfano-SM1.A.csv), [SM2](Alfano-SM2.csv), [load inversion](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/loads/README.md), [cross-plots](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/loads/crosschecks/README.md) | Supplementary PDF pp. 1–2 and spreadsheet `Convolution` C:X proximal and Y:BN distal. Raw OOXML values in rows 21, 22 and 26. Keep printed mass units and coordinates separate. |
| S, J, P | [Transects](Swanson-4.csv), [sections](sections.csv), [first and second picks](figure-picks.csv) | Swanson Tables 2 and 4, Figs. 1–2, Major Fig. 12, Pierson Figs. 1–2 and section descriptions listed by page. |
| D, O | [Fall samples](Durant-2.csv) | Durant Table 2. Keep printed time, degrees and date anomalies. Check Osores for the same eruption and model inputs. |
| GB, TH, TA, B1–B3 | [Sample provenance](Shovel-provenance.csv) | Chemical signatures, sample codes, coordinate and locality conflicts. Page and table details accompany the field decisions. |
| AG0, AG, LA, SOIL | [Farm reports](Craig-farms.csv), [sampling sites](La-Manna-1.csv), [soil profiles](Forest-profiles.csv), [micromorphology](Forest-micromorphology.csv) | Craig supplementary PDF p. 6, La Manna Table 1 and Mendeley data v2. Preserve the decimal commas and separate sample hierarchies. |
| SA, SA1, VR, RV, FU | [Port records](Salgado-ports.csv), [forest plots](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/forest/README.md) and [evidence ledger](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/localities.csv) | Regional checks for distal fallout, vegetation, rivers and lakes. |
| A12, MAV, GVP | Chronology, comparisons and vent | Companion paper, later summary and the Global Volcanism Program Chaitén record, volcano 358041. |
| DEM, DEM-S, DEME, DEME-S | [Registration materials](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/GEOMETRY.md) | Four GLO-30 tiles for the two western longitude bands, 72–73° W and 71–72° W, over 42–44° S. |

## Verify the field data without external documents

From the root of the project, run the following with the project interpreter. These checks do not download papers or run a model. They verify the file hashes, registration, station assignments, ledger, accepted inputs and public review sheets.

```sh
(cd data/sources/chaiten-2008 && sha256sum -c SHA256SUMS)
python -m benchmarks.andes_chaiten --verify
python -m benchmarks.andes_chaiten_visual --verify
python -m benchmarks.andes_chaiten_layers --verify
python -m benchmarks.andes_chaiten_watt --verify
python -m benchmarks.andes_chaiten_loads --verify
python -m benchmarks.andes_chaiten_grains --verify
python -m benchmarks.andes_chaiten_forest --verify
python -m benchmarks.andes_chaiten_supplementary --verify
python -m benchmarks.andes_chaiten_revision --verify
python -m benchmarks.andes_chaiten_polar --verify
```

## Repeat the source extraction

Use an external scratch directory for the works you may access. Name the copies using `local_name` in the original file register. The Geneva entries can be obtained through the PDF links on the corresponding archive records. The checked edition includes the repository cover page. Poppler 25.03.0 was used for text and embedded images. The optional PDF paths use PyMuPDF 1.26.6, which can be installed in a separate environment. In the commands below, set `PDF_PYTHON` to that interpreter and `ORIGINALS` to the directory of originals. The seven tabular checks require W, M1, M2, A16-S1, A16-S2, D, AG and SOIL. Other steps use only the named article, thesis or terrain inputs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CARDS="$(mktemp -d)"
python -m benchmarks.andes_chaiten_tables "$ORIGINALS"
"$PDF_PYTHON" -m benchmarks.andes_chaiten_loads --originals "$ORIGINALS" --cards "$CARDS/loads" --verify
"$PDF_PYTHON" -m benchmarks.andes_chaiten_grains --originals "$ORIGINALS" --verify
"$PDF_PYTHON" benchmarks/andes_chaiten_thesis.py "$ORIGINALS/Thesis_Alfano.pdf"
"$PDF_PYTHON" benchmarks/andes_chaiten_alfano.py "$ORIGINALS/Alfano-2011.pdf" "$CARDS" --cards
"$PDF_PYTHON" benchmarks/andes_chaiten_layers.py --original "$ORIGINALS/Alfano-2011.pdf" --verify
python -m benchmarks.andes_chaiten_registration --dem \
  "$ORIGINALS/Copernicus_DSM_COG_10_S43_00_W073_00_DEM.tif" \
  "$ORIGINALS/Copernicus_DSM_COG_10_S44_00_W073_00_DEM.tif" \
  --alfano "$CARDS" --verify
python -m benchmarks.andes_chaiten_terrain5 "$CARDS" --dem "$ORIGINALS"
```

The A3 extractor checks the layer rules crossing each heading in the sideways tables. Station order runs along decreasing y and layer order along increasing x in native unrotated PDF coordinates. The A11 extractor reads the printed paths, text and glyph positions, writes five numbered pages and a `native-index.csv` for 526 pairs of unmarked and marked crops. Coordinates refer to the native page, from the top left at 72 points per inch. A1 raw pixels are related to their actual image rectangle on PDF page 4. The other panels use PDF points directly. At a map mark the crop extends 45 points to either side and 35 up and down, rendered at 8 pixels per point. Each section crop extends 30 points to either side of the bar and from y=341 to 731 at 4 pixels per point. The marked version overlays the actual source raster. The paired images and full pages stay with the reader. The [public index](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/visual-check/README.md) carries the equivalent assignments, station diagrams and decisions.

The manual evidence includes figure transcription and text interpretation. Byte-identical table checks do not independently establish a station name, a marker's meaning, how much reworking occurred or the correctness of a published layer boundary. Consult the independent readings and [open decisions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/SEARCH_AND_GAPS.md) when revisiting those judgments.

## Open figure sources and attribution

The following are the embedded source images inspected, preserved at native size. Public plates and close-ups add numbered overlays, crops and enlargements, with nearby evidence and selected decisions. They are project annotations. The journal authors have no responsibility for the interpretation.

* Frederick J. Swanson, Julia A. Jones, Charles M. Crisafulli and Antonio Lara (2013), [*Effects of volcanic and hydrologic processes on forest vegetation, Chaitén Volcano, Chile*](https://www.andeangeology.cl/index.php/revista1/article/view/V40n2-a10), Andean Geology 40, 359–391, [doi 10.5027/andgeoV40n2-a10](https://doi.org/10.5027/andgeoV40n2-a10). [Fig. 1](swanson-000.jpg) and [Fig. 2](swanson-001.jpg), PDF page 4. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) per the journal article page.
* Jon J. Major, Thomas C. Pierson, Richard P. Hoblitt and Hugo Moreno (2013), [*Pyroclastic density currents associated with the 2008–2009 eruption of Chaitén Volcano (Chile)*](https://www.andeangeology.cl/index.php/revista1/article/view/V40n2-a09), Andean Geology 40, 324–358, [doi 10.5027/andgeoV40n2-a09](https://doi.org/10.5027/andgeoV40n2-a09). [Fig. 12](major-000.png), PDF page 18, CMYK image converted to PNG by Poppler. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) per the journal article page.
* Thomas C. Pierson, Jon J. Major, Álvaro Amigo and Hugo Moreno (2013), [*Acute sedimentation response to rainfall following the explosive phase of the 2008–2009 eruption of Chaitén volcano, Chile*](https://doi.org/10.1007/s00445-013-0723-4), Bulletin of Volcanology 75, 723. [Fig. 1](pierson-000.jpg), PDF page 3, and [Fig. 2](pierson-fig2-000.jpg), PDF page 5. The article's Open Access paragraph specifies Creative Commons Attribution without identifying a version.

To reproduce the original open figure files, run in a scratch directory with Poppler. Check the listed files against [the source hashes](SHA256SUMS). The other published figures are cited and represented by factual measurements and project diagrams. Access to their original artwork follows each source's own terms.

```sh
pdfimages -f 4 -l 4 -j "$ORIGINALS/Swanson-2013.pdf" swanson
pdfimages -f 18 -l 18 -png "$ORIGINALS/Major-2013.pdf" major
pdfimages -f 3 -l 3 -j "$ORIGINALS/Pierson-2013.pdf" pierson
pdfimages -f 5 -l 5 -j "$ORIGINALS/Pierson-2013.pdf" pierson-fig2
```

The [forest audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/6964d35c8ba4e8b76575727ebc828cd6692d620e/data/audits/chaiten-2008/forest/README.md#attribution-and-replay) gives an additional CC BY 4.0 figure, citation, page, source image checksums and extraction command for Moreno-Gonzalez et al. (2025).

## Terrain

The seven `*-terrain.png` images are transformed regional relief used for matching the controls. The registration code verifies the source tiles by hash and reproduces the reference pixels. Published coordinates in `Alfano-1-controls.csv` and `Alfano-5-terrain-controls.csv` are derived control pairs. The original map backgrounds are omitted.

Produced using Copernicus WorldDEM™-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM™-30. Subsequent redistribution of the Copernicus-derived imagery is subject to the obligations in article 6 of the [GLO-30 licence](https://dataspace.copernicus.eu/sites/default/files/media/files/2025-06/copernicus_contributing_mission_data_access_v2_cop_dem_licenses.pdf).
