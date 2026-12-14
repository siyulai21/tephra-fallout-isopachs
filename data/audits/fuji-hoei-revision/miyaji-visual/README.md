# Check a printed reading on Miyaji’s 1984 maps

**The 83 printed Ho-Ia thicknesses are 83 leads to check.** The [candidate edition](../opening-candidate/README.md) uses 23 of them as additional observations. It treats 41 as probable repeats, 13 as unresolved clusters, three as possible reassignments and three as phase conflicts. The figures describe several different quantities. A local total in panel **A** refers to the surviving 1707 sequence. A depth in panel **B** describes the basal bed correlated to the later **Unit A**. The letters on the panels carry no stratigraphic meaning.

[Original article](https://doi.org/10.18940/kazanc.29.1_17) · [Publisher PDF](https://www.jstage.jst.go.jp/article/kazanc/29/1/29_KJ00003269885/_pdf/-char/ja) · [Station audit](../miyaji-review/README.md) · [Registration](../station-registration/README.md) · [Regional checks](../regional-registration/README.md) · [All 470 candidates](register.csv) · [Locality decisions](../opening-candidate/localities.csv)

## Find a mark

Choose a panel and follow the ID to the publisher scan. A viewer may ignore the zoom or page fragment. The panel’s grid, page number, full scan coordinates and [native crop manifest](../../../sources/fuji-hoei-revision/miyaji-visual/native-windows.csv) then locate the reading independently of PDF viewer scaling. All circles on these new diagrams locate **candidates**, including screen failures. They do not reproduce the symbols in the paper.

| ID and page | Field | Screened | Interpreted | Independently checked |
|---|---|---:|---:|---:|
| [R · Fig. 1, p. 18](R.md) | Regional Ho-Ia in cm, presence, or other units only | 25 | 25 | 13 |
| [A · Fig. 4A, p. 21](A.md) | Whole preserved 1707 deposit in cm, including >450 | 55 | 44 | — |
| [B · Fig. 4B, p. 21](B.md) | Local Ho-Ia in cm | 85 | 75 | 75 |
| [M · Fig. 5A, p. 22](M.md) | Maximum pumice long axis in mm | 68 | 57 | — |
| [L · Fig. 5B, p. 22](L.md) | Maximum lithic long axis in mm | 71 | 61 | — |
| [D · Fig. 5C, p. 22](D.md) | Median grain size in φ | 52 | 45 | — |
| [V · Fig. 6, p. 23](V.md) | Regional maximum pumice long axis in mm | 14 | 14 | — |
| [T · Fig. 10A, p. 25](T.md) | Apparent pumice density in g/cm³ | 34 | 25 | 8 |
| [U · Fig. 10B, p. 25](U.md) | Pulverized pumice density in g/cm³ | 34 | 23 | — |
| [P · Fig. 10C, p. 25](P.md) | Pumice porosity in percent | 32 | 23 | — |
| **Total** | All printed quantities | **470** | **392** | **96** |

First and Second are initial readings where recorded. Review is the retained transcription after comparing the marks. A leading `!` marks an apparent artifact in the first pass. A question mark preserves doubt. The second readings in R and B include independent positions. T covers eight difficult numerals only. The second pass missed one regional cross, recovered at Kasumigaura. No independent full second inventory is available for the remaining panels. Blank reviewed values give 78 screen failures such as degree symbols, broken numerals, dashes and serif fragments. These marks remain visible for challenge. See the [full search and linkage record](../EVIDENCE.md).

**Additional A** denotes a measured addition in the 98-site candidate. **Likely repeat** points to another archived record used at the site. **Disputed** groups possible aliases, assignment conflicts and reinterpreted beds. **Other evidence** includes whole deposits, particle properties, a cross indicating presence and open circles denoting other units alone. None of those open circles provides a detection threshold. **Screen only** marks an unconfirmed station. Colour describes the source decision, independently of any fitted thickness. The register keeps both the candidate ID and the comparison ID when they differ. Linked marks are proposed correspondences across panels. The whole-sequence reprint key points to [the 1988 inset](../../../sources/fuji-holocene/history/miyaji-hoei-total.csv) through the [1984–1988 crosswalk](../../../sources/fuji-hoei-revision/miyaji-1984/links.csv).

### Read these first

* [B065](B.md#b065) and [B067](B.md#b067) are just 9.37 scan pixels apart. A low crossbar favours **45 cm** over 65 at B065. At B067 both readers saw **50 cm**. The original candidate associated this value with MK-2. A later [preregistered geometry check](../makuiwa-assignment/README.md) found MK-1 and MK-3 much closer than MK-2. **Keep B067 unresolved**. The candidate’s original rationale is preserved alongside this warning. [Implications of the later field interpretation](../baba-2022/README.md)
* [B075](B.md#b075) has a broken numeral. Compare [A047](A.md#a047) and the [later survey](../nihon-review/README.md). The basal choice is 1 cm, with 2 cm plausible. The [42 mm pumice](M.md#m054) is a long axis and cannot supply a bed minimum. At [D050](D.md#d050) retain both −4.8 and −4.3 φ.
* [A024](A.md#a024) has **245 cm** in the 1984 print. The 1988 reprint appears to say 265. A single exposure with two transcriptions cannot supply two independent thicknesses.
* [T009](T.md#t009) and [T011](T.md#t011) give apparent particle densities inconsistent with the other two panels. The [mass–volume arithmetic](../miyaji-review/particle-density.csv) favours 0.68 and 0.82 respectively if porosity, pulverized density and linkage are reliable. Preserve the literal readings 0.63 and 0.32. These particle properties do not establish bulk deposit density.

## Replay

The public diagrams are constructed from numeric picks. Publisher pixels stay in the reader’s local inspection directory. Start from the repository root with the project environment active. [Code](../../../../benchmarks/pacific_hoei_plates.py) · [Receipt](receipt.json) · [Tests](../../../../tests/test_pacific_hoei_plates.py)

```sh
python -m benchmarks.pacific_hoei_plates --verify
python -m pytest -q tests/test_pacific_hoei_plates.py
```

For the native-image review, use the linked publisher edition and Poppler’s `pdfimages` executable. Replace `/path/to/Miyaji1984.pdf` with your local file.

```sh
python -m benchmarks.pacific_hoei_plates --verify \
  --paper /path/to/Miyaji1984.pdf --local results/miyaji-1984-reading
```

Open `results/miyaji-1984-reading/index.html` locally. Inspect the plain pages first for an independent pass. Select a labelled panel, click an ID, then compare the unmarked native window and its threefold nearest-neighbour enlargement. Short red pointers sit **outside** the window. The label switch hides all overlays on the parent panel. The reading remains concealed until selected. Do not commit or republish the publisher scans.

The program verifies the PDF and raw bytes of the five embedded page images, reruns the connected-component screen and checks manual points against local ink. It then verifies every 169 × 105 pixel window. Coordinates refer to centres on the full native image, counted from zero at top left. Nearest integer with ties to even centres the crop. The grids use 200 × 180 pixel cells measured from the listed panel origin. SVG centres add half a pixel to align centre and corner conventions. Label position has no role in registration. A hashed image and an exact replay can establish what was inspected. They cannot certify the reading or remove uncertainty about the identity and stratigraphy of a field section.
