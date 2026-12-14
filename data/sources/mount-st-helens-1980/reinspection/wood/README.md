# The Wood traverse on the USGS maps

[Position and identity review](../../../../audits/mount-st-helens-1980/reinspection/wood/README.md) · [Panel register](plates.csv) · [Initial readings](picks.csv) · [Second reading](second-reading.csv)

These public USGS maps provide an independent check on the *linkage* of 18 Idaho rows in the [digital survey](../../MSH80_location-thickness.txt). They do not contain individual station identifiers or point thicknesses. The four panels derive from one survey.

| Report | Plate | Original pixels | Pixel array in the report |
| --- | --- | --- | --- |
| [Sarna-Wojcicki et al. 1980](https://doi.org/10.3133/ofr801078) | Fig. 1, thickness | [PDF page 9](ofr80-1078-pdf9.png) | 4357 × 3281, XObject 48 |
| Same report | Fig. 2, mass per area | [PDF page 10](ofr80-1078-pdf10.png) | 4357 × 3281, XObject 54 |
| [Sarna-Wojcicki et al. 1981](https://doi.org/10.3133/pp1250) | Fig. 336, thickness | [p. 583](../pp1250-p583.png) | 3377 × 4463, XObject 2232 |
| Same report | Fig. 338, mass per area | [p. 585](../pp1250-p585.png) | 3394 × 4476, XObject 2240 |

For the earlier plates, the [archived Open-File Report](../../USGS-OFR-80-1078.pdf) has SHA-256 `55c9ba80d69b019ee95ee032606547b80d137340823502a31a53d021a432a602`. We extracted its two native black-and-white image objects with PyMuPDF 1.26.6 on 13 December 2026, Pacific time. The script below is optional. Replay uses the archived PNGs directly. The [PP 1250 archive](../README.md) documents the later scans.

```python
from pathlib import Path
import fitz

with fitz.open("../../USGS-OFR-80-1078.pdf") as report:
    for page, xref in [(9, 48), (10, 54)]:
        image = report.extract_image(xref)
        assert image["ext"] == "png"
        assert image["image"] == Path(f"ofr80-1078-pdf{page}.png").read_bytes()
```

## Symbol inventory

The coordinates refer to the full unrotated arrays above. Index zero is the center of the upper left pixel. Columns increase to the right and rows downwards. The four map windows in [plates.csv](plates.csv) delimit the Idaho station sequence being tested. The right and lower boundaries are exclusive. The windows include every plausible station mark on that traverse. Nearby town squares, lettering, contour labels and state lines are excluded. Other traverses are outside the comparison. The independent paper-specific IDs W01 onward count north from the southern end of each sequence. W01 on a mass map therefore lies north of W01 on a thickness map.

The primary picks are manual center readings of these symbols. Dots are solid on the earlier thickness map. Open circles indicate observation stations on the other maps. Fig. 336 distinguishes a light dusting (+) from no ash observed (×). There are three + signs and no × signs on this traverse. Nearby state boundaries and contours can hide part of a circle. A [second reader](second-reading.csv) examined all four unannotated plates through two sites north of Moscow without the primary coordinate list. The reader already knew the disputed station order. We retained the original readings. An automated check of local ink contrast is recorded separately in the [mark ledger](../../../../audits/mount-st-helens-1980/reinspection/wood/marks.csv).

## Place-name checks

The two extracts preserve USGS Geographic Names Information System domestic place records, with no relocation to a road, building, or present-day population center. Source place points are in NAD83. We treat their decimal degrees as WGS84 for these kilometre-scale tests.

| State | Extract and feature IDs | Archive as retrieved on 13 December 2026 | SHA-256 of ZIP |
| --- | --- | --- | --- |
| Idaho | [Three rows](gnis-idaho.txt), 379485, 398345, 400006 | [DomesticNames_ID_Text.zip](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_ID_Text.zip), 1,310,315 bytes | `d07cdee5989d217bafd1b4b8cebe51e01ddf518895971905c9d13dc6b4311098` |
| Montana | [One row](gnis-montana.txt), 786083 | [DomesticNames_MT_Text.zip](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_MT_Text.zip), 1,516,013 bytes | `867f7ad0f89e35e76f6bb952b1ff69742a767a61817ab7909199950b6d3a9e56` |

For each ZIP, select the header and listed IDs from `Text/DomesticNames_STATE.txt` in original order, removing the UTF-8 BOM and using LF line endings. The current US-95 milepost and survey data are the same [records used in the parent audit](../README.md#geographic-checks). The [crosswalk](../../../../audits/mount-st-helens-1980/reinspection/wood-comparison.csv) preserves both nearest sign and same-number sign, which can be different. These comparison records do not establish the original field locations.
