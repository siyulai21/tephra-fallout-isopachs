# May 18, 1980 Mount St. Helens field records

[Scientific audit](../../../audits/mount-st-helens-1980/reinspection/README.md) · [Station and section cards](../../../audits/mount-st-helens-1980/reinspection/VISUAL-CHECK.md) · [Parent survey archive](../README.md) · [Search record](../../../audits/mount-st-helens-1980/reinspection/SEARCH.md)

## Primary report

P. W. Lipman and D. R. Mullineaux, eds. (1981), *The 1980 eruptions of Mount St. Helens, Washington*, [USGS Professional Paper 1250](https://doi.org/10.3133/pp1250). The [page manifest](scans.csv) identifies the native image, one-based PDF page, printed page, image object, dimensions and SHA-256 for each excerpt. The [retrieval ledger](survey-sources.csv) preserves the complete report's source URL, exact byte count and SHA-256 along with the other location checks. Sources were inspected on 13 December 2026, Pacific time.

| Authors | Printed pages | Evidence used |
| --- | --- | --- |
| R. L. Christiansen and D. W. Peterson | [18](pp1250-p18.jpeg) | Clock convention for the volume |
| J. G. Rosenbaum and R. B. Waitt, Jr. | [53](pp1250-p53.png), [54](pp1250-p54.jpeg), [55](pp1250-p55.png), [64](pp1250-p64.png), [65](pp1250-p65.png), [66](pp1250-p66.png) | Eyewitness methods, Fig. 35, Table 5, reported depths and timing |
| N. L. Nehring and D. A. Johnston | [252](pp1250-p252.png) | Table 20 chemical aliquot IDs, collection dates, field notes and survey sections |
| D. M. Harris, W. I. Rose, Jr., R. Roe and M. R. Thompson | [331](pp1250-p331.png) | Table 34 radar intensity calculations |
| J. G. Moore and T. W. Sisson | [422](pp1250-p422.png), [423](pp1250-p423.jpeg), [427](pp1250-p427.png), [428](pp1250-p428.png) | Survey scope, Fig. 244 stations, Fig. 247 columns and Fig. 248 contour-derived comparison |
| R. B. Waitt, Jr. | [442](pp1250-p442.png), [443](pp1250-p443.png), [445](pp1250-p445.png), [446](pp1250-p446.jpeg), [448](pp1250-p448.jpeg) | Fig. 259 profiles, A3 recognition and timing, Fig. 261 locations, Randle readings |
| A. M. Sarna-Wojcicki, S. Shipley, R. B. Waitt, Jr., D. Dzurisin and S. H. Wood | [577](pp1250-p577.png), [581](pp1250-p581.png), [583](pp1250-p583.png), [584](pp1250-p584.png), [585](pp1250-p585.png), [586](pp1250-p586.png), [587](pp1250-p587.png), [588](pp1250-p588.jpeg), [589](pp1250-p589.jpeg), [590](pp1250-p590.png), [592](pp1250-p592.png), [595](pp1250-p595.jpeg), [596](pp1250-p596.png), [600](pp1250-p600.jpeg) | Field methods, Figs. 336–341, layer profiles, duration, subsequent events, bulk and equivalent volumes, Tables 66–67 |
| R. B. Waitt, Jr. and D. Dzurisin | [601](pp1250-p601.png), [603](pp1250-p603.jpeg), [604](pp1250-p604.jpeg), [605](pp1250-p605.jpeg), [606](pp1250-p606.jpeg), [607](pp1250-p607.png), [608](pp1250-p608.jpeg), [609](pp1250-p609.png), [610](pp1250-p610.png), [611](pp1250-p611.jpeg), [612](pp1250-p612.jpeg), [613](pp1250-p613.png), [614](pp1250-p614.jpeg), [615](pp1250-p615.png) | Figs. 355 and 359, phase maps and attribution, field variability, delayed canopy shedding, downwind profiles |
| A. M. Sarna-Wojcicki, C. E. Meyer, M. J. Woodward and P. J. Lamothe | [672](pp1250-p672.png), [673](pp1250-p673.png) | Table 80 and Moscow ash strata |
| R. L. Schuster | [715](pp1250-p715.jpeg) | Municipal estimates and impacts |
| L. P. Gough and colleagues | [761](pp1250-p761.png), [762](pp1250-p762.png), [763](pp1250-p763.png), [765](pp1250-p765.png), [771](pp1250-p771.png), [776](pp1250-p776.png) | Fig. 447 and Table 108, agricultural transect, field and weather conditions |

The [original report](https://pubs.usgs.gov/pp/1250/report.pdf) was read through the [15 August 2025 public archive capture](https://web.archive.org/web/20250815174420id_/https://pubs.usgs.gov/pp/1250/report.pdf). Its 261,760,655 bytes have SHA-256 `99be5e89f4e70ab532056f0cbacf536feda91379c4ddf3a74c690feb80789147` and MD5 `0081809279a1f49594a01b94b93eb479`. The latter agrees with the [archived USGS digest](https://web.archive.org/web/20240416131939id_/https://pubs.usgs.gov/pp/1250/report.pdf.md5). The selected USGS images allow offline replay without the whole book.

Each selected page contains one raster image. PyMuPDF 1.26.6 returned JPEG bytes for the color scans and encoded the one-bit scans as PNG. These are the complete native arrays. Extraction used no page render, rotation, enhancement, resampling or redrawing. To compare a separately acquired report with this archive, run this check from the repository root with that PyMuPDF version.

```python
import csv
from hashlib import sha256
from pathlib import Path

import pymupdf

folder = Path("data/sources/mount-st-helens-1980/reinspection")
report = Path("report.pdf")
with (folder / "survey-sources.csv").open(encoding="utf8") as stream:
    record = next(r for r in csv.DictReader(stream) if r["doi"] == "10.3133/pp1250")
assert sha256(report.read_bytes()).hexdigest() == record["sha256"]
with pymupdf.open(report) as pdf, (folder / "scans.csv").open(encoding="utf8") as stream:
    for scan in csv.DictReader(stream):
        image, = pdf[int(scan["pdf_page"]) - 1].get_images()
        assert image[0] == int(scan["xref"])
        raw = pdf.extract_image(image[0])["image"]
        assert sha256(raw).hexdigest() == scan["sha256"]
        assert raw == (folder / scan["filename"]).read_bytes()
```

## What is transcribed and what is interpreted

Pixel coordinates are native scan indices. The upper-left pixel center is (0, 0), x increases right and y increases down. Add 0.5 to each coordinate for use with a raster edge origin. Contact and tick ranges include both end pixels. Distances between pixel centers use ordinary subtraction. Preserve the source tables before rebuilding the derived ledgers.

| File | Meaning |
| --- | --- |
| [controls.csv](controls.csv) | Labelled graticule ticks in signed arcminutes. Only the printed axis at each tick is constrained. |
| [markers.csv](markers.csv) | Candidate station centers in Figs. 244, 261 and 355. The numbered rings on Fig. 244 use their printed IDs. Other IDs are local review numbers. |
| [profiles.json](profiles.json) | Horizontal anchors in section pixels and corresponding profile traces in map pixels. The anchors for the bend on Fig. 359 A–A′ divide it into two segments. |
| [scales.csv](scales.csv) | Printed vertical bars and internal checks in cm, horizontal bars in km, endpoint strokes, and locations on the scan. |
| [contacts.csv](contacts.csv) | First reading of top and base strokes, including the full width of each selected stroke and the layer identification. The card anchor for an unresolved entry gives a viewing location. |
| [independent-contacts.csv](independent-contacts.csv) | Separate reading from the original report, with its own scales, contact centers and cautions. The first reader's contact table was withheld for this reading. |
| [decisions.csv](decisions.csv) | Reconciled assignments, qualifications, alternative locations and neighboring records. The first marker in a held row is only a candidate. |
| [phase-ticks.csv](phase-ticks.csv) | Common corners and independent frame ticks for the test of relative placement of colored symbols across five maps. |
| [aliquots.csv](aliquots.csv) | Every May 18 aliquot in Table 20, plus two checks from Washington Report of Investigations 24. Ages, field conditions and locations are distinct from bed thicknesses. |
| [ritzville-controls.csv](ritzville-controls.csv) | Graticule and county-boundary controls for the external agricultural transect. |
| [ritzville-sites.csv](ritzville-sites.csv) | Field centers, symbols and ash depths cross-read from Fig. 447 and Table 108. These records remain outside the fitting samples. |
| [observer-sites.csv](observer-sites.csv) | Fig. 35 mapped symbols, Table 5 localities, movement and qualifications, including unmapped groups. |
| [observer-depths.csv](observer-depths.csv) | Local eyewitness estimates with the original units and windows. The second 22N entry describes compaction. |
| [observer-controls.csv](observer-controls.csv) | Fig. 35 geographic symbols and reference IDs for the terrain checks. |
| [durant-chronology.csv](durant-chronology.csv) | Durant et al. (2009), Table 3, including printed zone and geographic coordinates. A = Harris et al. p. 331, B = Sarna-Wojcicki et al. p. 587, C = Hooper et al. (1980). |
| [time-aliquots.csv](time-aliquots.csv) | USGS PP 1397, Table 3 time windows and selected oxide contents, linked to Appendix A sample IDs. All values are weight percent. Preserve the two readings where they disagree. |
| [skille-1983.csv](skille-1983.csv) | IWRRI 198320, Table 3, all 26 paired local summaries in mm. Lake and river cores and terrestrial floodplain observations are kept separate from the 1980 event survey. |

The drawings of Figs. 259 and 359 do not number each vertical log. IDs such as 359-B5 use the printed profile letter and count columns from the unprimed end to the primed end. This convention distinguishes station 259-A3 from the air-fall layer also called A3.

The [Idaho linkage supplement](wood/README.md) preserves two additional Open-File Report plates, the order of all 66 Wood marks across four related maps, independent station readings and fixed place references. Its signatures and replay are separate from this edition’s two principal inputs.

The [loading supplement](loading/README.md) preserves p. 582 on the Missoula calibration and the [Commission table entries](loading/commission.csv) for the May 18 event. The arithmetic checks use separate hashes and leave the principal inputs unchanged.

## Geographic checks

The [names extract](observer-gnis.txt) contains eleven complete records of the USGS Geographic Names Information System Washington file, selected by the feature IDs in the observer controls. The [elevation extract](observer-elevation.csv.gz) contains every cell at or above 3,000 m in the 2025-08-13 edition of USGS 3DEP tile n47w122 at one arcsecond. Both source files and the 3DEP metadata have hashes in the source ledger. See the [observer checks](../../../audits/mount-st-helens-1980/reinspection/OBSERVERS.md) for geodesic and terrain sensitivities and exact extraction commands.

The [Washington section extract](washington-sections.geojson) is the Bureau of Land Management National PLSS First Division query for the recorded section IDs, plus §7 adjoining Mossyrock. The PLSS prefix WA33 denotes Washington, Willamette meridian. A section can have several features. Section 30 in township 11 N, range 8 E is classed as unsurveyed protracted. Its mapped outline carries extra uncertainty. The [Idaho sign extract](idaho-us95.geojson) was developed and provided by the **Idaho Transportation Department**. It is the active US-95 *Mile Post Sign One-Mile* layer, signs 220 through 473, including both travel directions where available.

The [Washington county extract](washington-counties.geojson) is a US Census Bureau TIGERweb query for six counties. Modern administrative boundaries are approximations to the historical cartography. The [registration audit](../../../audits/mount-st-helens-1980/reinspection/GEOMETRY.md#agricultural-transect) checks the map against independent bends and the scale bar.

All three GeoJSON responses use longitude, latitude in WGS84. The [retrieval ledger](survey-sources.csv) preserves the full query URLs and original returned bytes' hashes. A later service response can differ. These are location checks only. No dataset alone identifies a 1980 sampling site. The unmodified [IAVCEI station file](../MSH80_location-thickness.txt) and [Cutler resurvey workbook](../Cutler-thickness.xlsx) retain their original attribution and checksums in the [parent source record](../README.md).

## Additional publications

The USGS publication [Hinkley, ed. (1987), Professional Paper 1397](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) is archived in full as retrieved from the [public USGS report](https://doi.org/10.3133/pp1397) via the capture listed in the ledger. The [chronology](../../../audits/mount-st-helens-1980/reinspection/TIMING.md) distinguishes time-series aliquots and split analyses. Only depth measurements from attributable local airborne deposits can enter the thickness survey. The [Idaho reports](../../../audits/mount-st-helens-1980/reinspection/SEARCH.md#lake-coeur-dalene) retain their University of Idaho attribution and use conditions at the linked repositories. The transcription here contains numerical readings and factual locality labels. No Idaho report images are redistributed.
