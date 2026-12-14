# Survey calibration and compilation metadata

[Arithmetic checks](../../../../audits/mount-st-helens-1980/reinspection/loading/README.md) · [Survey sources](../README.md) · [Source hashes](../../../../audits/mount-st-helens-1980/reinspection/loading/provenance.json)

## Missoula

Sarna-Wojcicki and colleagues, [USGS Professional Paper 1250](https://doi.org/10.3133/pp1250), printed p. [582](pp1250-p582.png), continued on pp. [583](../pp1250-p583.png)–[584](../pp1250-p584.png). The first of these pages describes the three thicknesses and associated masses. The other pages give the conversion and a warning about the thin measured layer. Earlier [Open-File Report 80-1078](../../USGS-OFR-80-1078.pdf) gives the local mean.

The supplement uses the full report in the [source ledger](../survey-sources.csv). The image is the original 3,377 × 4,463 pixel PNG from PDF page 607, image object 2228. To reproduce in PyMuPDF 1.26.6, with the ledger edition in `pp1250_full.pdf`, run

```python
from pathlib import Path
import fitz

with fitz.open("pp1250_full.pdf") as doc:
    xref = doc[606].get_images()[0][0]
    assert xref == 2228
    picture = doc.extract_image(xref)
    assert picture["ext"] == "png"
    Path("pp1250-p582.png").write_bytes(picture["image"])
```

The [127 mark positions](montana-marks.csv) use the [same native plates and scales](../wood/plates.csv) as the Idaho supplement. Coordinates count right and down from the upper left. Each sequence runs north to south. The early figures contain filled dots and open circles, respectively. In the later figures each station uses an open circle. Town squares are excluded, including Butte at roughly (2339, 1328) and (2351, 2694) in Figs. 336 and 338. Positions are visual readings to the nearest pixel, with additional uncertainty where strokes merge.

The [USGS GNIS extract](gnis-montana.txt) contains the header and complete rows for feature IDs 780689 and 787504. In the [Montana state file](../wood/README.md) identified there by zip digest `867f7ad0f89e35e76f6bb952b1ff69742a767a61817ab7909199950b6d3a9e56`, select those IDs from `Text/DomesticNames_MT.txt` in original order, use UTF-8 and end each line with LF. The [registered positions](../../../../audits/mount-st-helens-1980/reinspection/loading/montana.json) are town reference points for a proximity check.

## Commission table

[commission.csv](commission.csv) transcribes numerical metadata and a file label from the [IAVCEI Commission on Tephra Hazard Modelling input table](https://web.archive.org/web/20241004051636id_/https://www.ct.ingv.it/iavcei/results.htm). The table was last modified 15 July 2013. The archived copy is dated 4 October 2024. Checked on 13 December 2026 Pacific time. The byte count and SHA-256 refer to the HTML response at the unmodified archive URL in the CSV. A replay with a navigation header, rewritten links or another timestamp may differ.

Read the column headed *Mt. St. Helens (USA), 18 May 1980*, the sixth cell including the row heading. In that column the accumulation link labeled *thickness file* points to `data/MSH/MSH80_location-thickness.txt`. The [local copy](../../MSH80_location-thickness.txt) retains its original layout. See the [parent archive](../../README.md) for attribution. The table names A. Sarna-Wojcicki and Durant as contacts.

Read the superscript in the volume cell as an exponent and those on the row titles as footnotes. The entry 1.4 × 10³ is in millions of cubic metres. Footnote 2 defines total bulk deposit volumes. The density entry is 450 kg/m³ and footnote 3 specifies uncompacted density. The volume and density rows do not identify geographic domains or independent errors. Keep this distinction when comparing estimates.

The column groups six references, without a one-to-one key to individual numbers. Compare the [archived bibliography](https://web.archive.org/web/20241108203619id_/https://www.ct.ingv.it/iavcei/reference1.htm).

- [Sarna-Wojcicki et al. (1981)](https://doi.org/10.3133/pp1250), air-fall ejecta.
- [Carey and Sigurdsson (1982)](https://doi.org/10.1029/JB087iB08p07061), particle aggregation.
- [Sorem (1982)](https://doi.org/10.1016/0377-0273%2882%2990019-1), ash clusters.
- [Carey et al. (1990)](https://doi.org/10.1016/0377-0273%2890%2990047-J), changes in transport and deposition.
- [Holasek and Self (1995)](https://doi.org/10.1029/94JB03137), satellite observations.
- [Durant et al. (2009)](https://doi.org/10.1029/2008JB005756), distal deposition.

These links support tracing the compilation. They do not imply that all six papers report either value. The [volume comparison](../../../../audits/mount-st-helens-1980/reinspection/VOLUME-CHECK.md) distinguishes these metadata from article-specific estimates.
