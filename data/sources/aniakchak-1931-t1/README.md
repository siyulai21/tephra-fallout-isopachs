# Aniakchak, May 1931 · field sources for T1

[Scientific audit](../../audits/aniakchak-1931/README.md) · [Search limits](../../audits/aniakchak-1931/SEARCH.md) · [Public references and file identities](sources.csv) · [Factual extract hashes](files.csv)

The bed register is Robert Stokes Nicholson's 2003 [University of Alaska Fairbanks thesis](https://scholarworks.alaska.edu/uaf_grad_geosci/91), abbreviated N03 here. [Appendix A](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci#page=115) begins on printed p. 101, PDF p. 115. For this edition the PDF page equals the printed page plus 14. Check the plate dimensions if using a different scan. A new wrapper can shift page numbers without changing the printed work.

## What is retained

| Files | Scope and reading rule |
| --- | --- |
| [sections.csv](sections.csv) | All 95 section headings, including two explicit skips. Preserve raw signed decimal degrees, elevation, components, printed page and source qualification. Top-level comma-free component tokens are separated by spaces. Unless a component specifies mm, depths are in cm. A missing entry supplies no numerical bound. |
| [marks.csv](marks.csv) and [first-passes.csv](first-passes.csv) | Station symbols on Figs. 10–12 and A-1, A-2, plus two preliminary readings of positive T1 labels and selected ambiguous marks. The preliminary picks use an image 2,350 pixels high. The station marks use the original scan. |
| [native-plates.csv](native-plates.csv), [ticks.csv](ticks.csv), [rim.csv](rim.csv) and [vent-rays.csv](vent-rays.csv) | Original page streams and checksums, graticule controls tagged by latitude or longitude, Main Crater outline dots and the four printed Fig. 21 bearings and distances. Figure coordinates are in pixels from the upper left, x to the right and y down. |
| [fig14-marks.csv](fig14-marks.csv) and [fig14-lines.csv](fig14-lines.csv) | Published thickness–area graph, plotted squares and strokes in native pixels. These are an arithmetic cross-check. No reading of an isopach or plotted curve enters the observation list. |
| [outside.csv](outside.csv) and [historical.csv](historical.csv) | Other 1931 field candidates and documentary reports. The archive retains unresolved locality, unit and timing conflicts. |
| [PP1810 B1](checks/pp1810-b1.csv), [PR126 A and B](checks/pr126-survey.csv) and [RDF 2025–2](checks/rdf-2025-2.csv) | Specimen and itinerary checks, including the distinction between a generic volcano coordinate and a sample location. Numeric mentions in descriptions can be clast sizes, depth to a contact or offsets. Never interpret that column as bed thickness. |
| [MP164 samples](checks/mp164-samples.csv), [MP164 contours](checks/mp164-contours.csv) and [AVO sample pages](checks/avo-samples.csv) | GeoDIVA identities, citation relationships, attribution, datum and derivative map geometry. A current web page can repeat a copied error in the older export. |
| [Terrain samples](checks/terrain.csv) and [present crater basin](checks/crater-basin.csv) | USGS 3DEP elevation checks on the direct and NAD27 interpretations of the coordinates. Modern topography provides no quantitative 1931 fallout reading. |

The [section review](../../audits/aniakchak-1931/READING-CHECK.md) links the factual redrawings, candidate numbers and original pages. The [position audit](../../audits/aniakchak-1931/POSITION.md) explains which coordinates survived independent checks and where location estimates rely on the drawings. Table 2 and Figs. 16–17 receive a separate [lithic check](../../audits/aniakchak-1931/figures/lithic-map.csv) after the original registration.

## Local visual review

Use a checkout with the tested Python environment. The stored factual edition can be rebuilt offline. These **additional** commands inspect the originals. Obtain the [unaltered thesis PDF](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci) under its access terms and save it as `results/aniakchak-sources/ania/uaf1090.pdf`. For review of the plates only, that is the sole external file. The PDF is approximately 291 MB. Use Poppler's `pdfimages` with JPEG extraction, tested with 25.03.0. Do not resample or print the pages to a new PDF.

```sh
base=results/aniakchak-sources
python -m benchmarks.aniakchak_1931_sources --folder "$base" --native-dir "$base/native"
python -m benchmarks.aniakchak_1931_figure --verify --native-dir "$base/native" --overlay-dir "$base/review"
python -m benchmarks.aniakchak_1931_lithics --verify --native-dir "$base/native" --overlay-dir "$base/review"
python -m benchmarks.aniakchak_1931_area --verify --native-dir "$base/native" --overlay-dir "$base/review"
```

The [source checker](../../../benchmarks/aniakchak_1931_sources.py) verifies the PDF, each of ten JPEG streams, their dimensions and selected Fig. 14 ink runs. The [station checker](../../../benchmarks/aniakchak_1931_figure.py) verifies the seven redrawings and the Fig. 10 stroke measurements. Open `review/figure-10.html` and the six companion indices to compare all **191** plotted positions in the seven views with their native neighbourhoods and ringed copies. The number counts repetitions on different plates. `review/lithics-16.png` and `review/lithics-17.png` show the separately checked clast-size markers. Keep the original pages, overlays, enlargements and review indices outside tracked files.

The [contour check](../../../benchmarks/aniakchak_1931_area.py) also writes four local `review/area-*.png` overlays. Yellow points and red chords identify the geometry used to check published chart areas. The component indices depend on the JPEG decoding and threshold. The program stops if component counts differ. In that event inspect a fresh local copy and the stroke selections before interpreting any difference. The [offline calculation](../../audits/aniakchak-1931/figures/graph-check.csv) starts from the retained numerical summaries.

## Recheck the other archives

Each source in [sources.csv](sources.csv) has an identifier, public locator, expected size, SHA-256 and local name relative to `base`. Assemble only the groups needed, preserving the original filenames within ZIPs. The archive URLs offer alternatives when a public source changes. Match bytes before interpreting an updated edition. `--review` verifies the ten remaining static publications, `--extract` checks 11 original files and seven derived CSVs, and `--web` compares the sample name, station, coordinates and link keys in nine saved AVO sample pages with the retained extract. The last check is semantic because page wrappers can change. It never fetches a web page. The three general web references GVP, AVO and AVO1931 were inspected manually. Their recorded hashes identify the historical snapshots only.

```sh
python -m benchmarks.aniakchak_1931_sources --folder "$base" --review
python -m benchmarks.aniakchak_1931_sources --folder "$base" --extract
python -m benchmarks.aniakchak_1931_sources --folder "$base" --web
```

The MP164 path also needs GDAL `ogr2ogr` with OpenFileGDB and ZIP support, tested with 3.10.3. OOXML values and ZIP members are read directly. The [Spurr archive helper](../../../benchmarks/spurr_1992_archive_sources.py) supplies the shared GDAL and OOXML readers. The [Alaska conversion grid](../spurr-1992/us_noaa_alaska.tif) and [conversion code](../../../benchmarks/spurr_1992_geodesy.py) belong to the same repository. The [registered hash list](../../audits/aniakchak-1931/prefit.sha256) freezes the T1 field packet. No external network access is necessary to check its inputs and numerical design.

Retain a changed source in a separate folder and report the differing record, date, locator and effect before replacing a transcription. Do not run `--write` on the registered files. Digital field records are valuable for cross-checking, even when they reproduce the same specimen or a secondary datum conversion.
