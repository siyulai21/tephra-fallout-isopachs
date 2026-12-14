# Misti sections in Boletín C100

Kevin Cueva Sandoval & Jersy Mariño Salazar (2025), *Geología y nuevos mapas de peligros del volcán Misti*, INGEMMET Boletín C 100, 192 pp., [handle 20.500.12544/5309](https://hdl.handle.net/20.500.12544/5309), ISBN 978-612-5215-09-3. Pages below use printed page numbers. For this PDF, add two for the one-based PDF page.

**Read [the station audit](../../../audits/misti-sacarosa/c100/README.md) before using a location or a thickness.** The three SW sections, two SE candidates and a nearby different sequence have different evidentiary status. Our [20-log index](sections.csv) preserves numbers on the named beds only. Blanks have no quantitative value. `alternative` points into the audit's positions table.

## How to check the readings

The source PDF and both original annexes are available from [the publisher](https://repositorio.ingemmet.gob.pe/handle/20.500.12544/5309). [publications.csv](publications.csv) gives the public download locations, filenames, exact archive members and SHA-256. The PDF allows attributed non-commercial use. The item's DC.rights and item-specific licence link specify [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Keep the original diagrams, photographs and annexes outside this repository. We provide factual observations, source locators and our own checks. No request for this publication implies permission to redistribute those source files under the code licence.

- Fig. 3.9 p. 28, image object 113, native 1834 × 1202 JPEG. [Ticks](ticks.csv) and [marks](marks.csv) give native pixel centres indexed from zero, x right and y down, positions rounded after comparing visible centres with dark pixels. Keep covered centres C-09 and C-11 as exceptions. The frame coordinates are metres. We infer zone and likely datum separately. Do not use the order of the log images as the map identifier.
- Annex 1, the first DOCX in the RAR. Log numbers follow document image order, resolved through Office relationships. See the [image receipts](../../../audits/misti-sacarosa/c100/log-images.csv). [headers.csv](headers.csv) records reported eastings, northings and elevations. [codes.csv](codes.csv) collects the legible sample codes from each column by prefix, preserving the spelling, year, accents in suffixes and leading zero differences. A space separates suffixes. The underscores in `012K_sup` and `012K_inf` stand for spaces. Groups do not imply that a single section was physically measured in one place.
- Annex 2, second DOCX. Read each of the five tables from left to right. Column 1 contains row names. Verbatim dry and raw readings, units and detection limits can be checked there. No Word or Excel automation is needed. Reproducible extraction, matching and numerical checks are in the modules below.
- The supplementary panels are Fig. 3.10 p. 29, Fig. 3.11 p. 30, pp. 32–34, Fig. 3.18 p. 49, Fig. 3.19 p. 50, pp. 51–54, §3.6 pp. 86–88, and the concluding summary. [harker-panels.csv](harker-panels.csv), [harker-squares.csv](harker-squares.csv) and [axis-centres.csv](axis-centres.csv) use native pixel indices. Their positions can be reviewed in the original PDF by extracting its embedded images with Poppler. The plot legend in the top-left Harker panel is excluded.
- [table3.csv](table3.csv) selects the major oxides and named trace rows of [Harpel et al. (2023)](https://doi.org/10.1007/s00445-023-01654-z), pp. 10–12, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It adds grouping rows and a method prefix for the second set of trace measurements. Major oxides and LOI are wt.%, trace elements ppm, and iron in either row is total iron. Blank means unreported. Laboratory superscripts follow the paper, including prior Legros columns `c`. These are whole-rock results. The electron microprobe rows of the electronic supplement are a different sample type.
- Terrain inputs for S17W072 and S17W071 are in [the main inventory](../geometry-sources.csv) and [outlier tile inventory](tile-supplement.csv). S17W071 checks one location printed against two assays. See the parent notices for source and terrain terms.

## Replay

From the project checkout, with the project dependencies, Pillow and a UTF-8 locale, run the following offline checks. The chemistry comparison of two anchors can be checked from their reported log ratios, the mixture bounds by exact fractions, and the pixel witnesses against the projected assay positions. The offline checks do not re-extract tables or pixels from external sources.

```sh
for step in c100 chemistry controls tas axes harker colours residuals
do
    python -m "benchmarks.andes_misti_$step"
done
python -m pytest -q tests/test_andes_misti_{c100,controls,harker}.py
```

For an original-source replay set `D` to a directory outside the project with the two original public files from [publications.csv](publications.csv), both terrain inventories' GLO30, GLO90 and Skadi files, and the PDF labelled `F1` from the main inventory. Preserve the filenames from those tables. Use GDAL CLI (`gdalinfo` and `gdal_translate`), Poppler (`pdfimages` and `pdftotext`), and either libarchive with RAR5 support or a manual extraction of the two named DOCX members using a compatible archiver. The archive module is optional when both files have already been extracted.

```sh
python -m benchmarks.andes_misti_archive "$D"
for step in c100 chemistry controls tas axes harker residuals
do
    python -m "benchmarks.andes_misti_$step" "$D"
done
python -m benchmarks.andes_misti_colours
python -m benchmarks.andes_misti_controls --solve-again
```

Each reader compares its results with the checked-in outputs. Add `--write` for intentional regeneration in that order. The LP fit can have more than one dual certificate. The default validates the stored certificate exactly against the calculated fractions. `--solve-again` additionally re-solves the programme and requires that the new optimum intervals intersect the stored ones.

[PLAN.md](PLAN.md), [SCOPE.md](SCOPE.md), [CONTROLS.md](CONTROLS.md), [AXES.md](AXES.md), [HARKER.md](HARKER.md) and [RESIDUALS.md](RESIDUALS.md) record what we had already seen at each step. The separate age-colour test is exploratory.
