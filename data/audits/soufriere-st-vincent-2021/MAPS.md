# Reading and positioning the 2021 St Vincent field evidence

[Field audit](README.md) · [All figures, reading cards and station lookup](figures/README.md) · [Original images and credits](../../sources/soufriere-st-vincent-2021/README.md) · [Prefit decisions](PROTOCOL.md)

The most consequential map check is the inland **4 mm** in [Cole Figure 10a, card D7](figures/C10a.svg). It supports interpreting the 4 **cm** in Table S1 row 28 as a likely decimal or unit mistake. The evidence for changing the position of row 73 is much weaker. We leave its two positive thicknesses in the evidence ledger, outside the principal fits. Both judgements have separate alternatives.

## How to read the plates

Use the [station lookup](figures/README.md) or [pixel register](figures/index.csv) to move between the numbered overviews and the unmarked enlargements. The two digits or letters after `S` in a station ID index rows in Constantinescu et al. Table S1. Other codes identify additional, ambiguous or overlapping marks. A card indicates a possible association. The [U1 ledger](u1/localities.csv) and [U2 ledger](u2/localities.csv) record treatment of each observation.

| Plate | What to read | Evidence recorded |
|---|---|---|
| [F1](figures/F1-map.svg) | Constantinescu et al. Fig. 1. Orange thickness sites, red grain samples and green section location. | 69 marks including groups. [Native JPEG](../../sources/soufriere-st-vincent-2021/constantinescu-figure1.jpeg) |
| [C2](figures/C2-map.svg) | Cole et al. Fig. 2. Yellow station locators and nine drawn sections. | 66 marks including groups. [Native JPEG](../../sources/soufriere-st-vincent-2021/cole-figure2.jpeg) |
| [C10](figures/C10-map.svg) | Cole et al. Fig. 10a–e. Purple or black station marks with depth labels in **mm**, reproduced on Expert 1's central isopach interpretation. | 304 mark or overprint candidates. [Native JPEG](../../sources/soufriere-st-vincent-2021/cole-figure10.jpeg) |
| [S2](figures/S2-map.svg) | Constantinescu supplement Fig. S2, U1 above U2. Station colours and depth bars in **cm**. | 154 coordinate checks at 77 positions, including background. [Native PNG](../../sources/soufriere-st-vincent-2021/constantinescu-s2.png) |

C10a shows U1, b U2, c U3, d the later U4–7 group and e the total. The lower right panel f contains a distal **interpretation**. We found no individual layer depths there. Neither contours nor their labels contribute stations. The same applies to ridge lines, place names, overprinted numerals and graticule ticks. A line crossing a dot or two marks sharing one number can prevent a reading even where the dot itself is clear.

Native positions use integer pixel centres starting from the upper left. Right is positive `x` and down is positive `y`. When rendering an open ring or a marginal pointer, add half a pixel to both coordinates to move from centre indices to SVG edge coordinates. Each card enlarges **64 × 34** original pixels fivefold, with marginal ticks in red. The original PNG or the decoded native JPEG crop is encoded losslessly, with no sharpening, colour correction or spelling repair. Some viewers smooth enlarged pixels. The numbered overviews use a separate point overlay. Zoom the original for nearby details covered by a tag. Red dashed rings P73 on both locator plates are the projected printed coordinates of row 73, without any associated digitized dot.

The [locator transcript](../../sources/soufriere-st-vincent-2021/locator-marks.csv), [profile picks](../../sources/soufriere-st-vincent-2021/cole-sections.csv) and [Figure 10 transcript](../../sources/soufriere-st-vincent-2021/cole-figure10.csv) record source positions, ties and qualifications. A colour name in `pick` indicates a colour-centre pick. `visual` identifies a manual estimate such as a partially obscured centre. Pixel precision in these files aids reproduction. It does not specify field or reading uncertainty.

## Review record

The North Atlantic research agent first read the station labels by panel and re-examined the native pixels at larger scales on **14 December 2026 UTC**. The visual passes are a self-check by one reader. The table and neighbouring panels could inform the reread. In particular a numerical agreement across the two passes or with Table S1 does not constitute independent measurement. The director separately read the inland group around 28 without consulting its S1 value and independently checked the expected position of 73 on both locator maps. The [nine numerical disagreements](map-disputes.csv) between the early panels and single-site S1 assignments deserve particular scrutiny. Additional ambiguous assignments are in the full transcript.

| Panel | Total | Clear | Tentative | Obscured | Blank | Group | Different on second pass, including new |
|---|---:|---:|---:|---:|---:|---:|---:|
| [a](figures/C10a.svg) | 58 | 38 | 17 | 0 | 1 | 2 | 8 |
| [b](figures/C10b.svg) | 58 | 43 | 12 | 0 | 1 | 2 | 4 |
| [c](figures/C10c.svg) | 58 | 32 | 13 | 6 | 5 | 2 | 9 |
| [d](figures/C10d.svg) | 65 | 22 | 23 | 8 | 10 | 2 | 23 |
| [e](figures/C10e.svg) | 65 | 26 | 27 | 9 | 1 | 2 | 23 |

- `initial_mm` and `reread_mm` preserve both readings, including changed confidence. `new` designates 19 additional candidates identified during review. They have only one pass. `?` indicates unresolved characters or attribution. A trailing question mark indicates a tentative value. `-` indicates no readable value. `0` is literal. Slashes retain multiple readings or labels in one cluster. The numbers on a slash-separated card are **not additive**.
- `clear` applies to reading the numeral. An assignment to a specific table row can still be wrong. `tentative` includes both weak numerals and weak associations. `obscured` includes mark-versus-contour uncertainty. `blank` retains marks without an associated number. `cluster` preserves overprinted evidence under a group identifier.
- `NC` represents the close northern pair 53–54. `CP` retains the crowded proximal chain with potential contributions from 58–61, 63–65 and 69–70. C2 resolves several subgroups. No single label in the chain supplies a new independent thickness. `XA` has printed early zeros and a possible total of 5 mm. `XB` near Calliaqua is unquantified. `XC` may correspond to C2-XW or a shared label with 4. Do not use the 10 and 40 mm twice. `XD` through `XJ` occur only in d and e, sometimes as possible intersections with contours. The western and northwest positions in C2 help identify places for further work. Absence of a corresponding a or b label gives no early-layer zero.
- Colour patches in S2, locator geometry and the drawn columns have separate quantitative checks below. Only the Figure 10 numeral transcript records two full passes. No independent second reading is claimed for the entire set.

## Geometric checks

The [control register](../../sources/soufriere-st-vincent-2021/cole-map-controls.csv) and [registration residuals](registration.csv) use the tabulated WGS84 UTM 20N positions. Fit a separate two-dimensional affine transform from metres to source pixels in every Cole panel. Solve by least squares after subtracting 690000 E, 1470000 N. Position checks use other station correspondences held outside the solve. These controls rely on visual identification and share the survey. They measure alignment consistency, not absolute survey accuracy. The independent geographic comparisons are limited to the stations with identifiable aliases in [other records](survey-overlap.csv).

| Panel | m per pixel along principal axes | Anchor count | Check count | Check RMS / max, m | Marks outside anchor hull |
|---|---:|---:|---:|---:|---:|
| C2 | 29.29–29.32 | 22 | 30 | 14.2 / 42.5 | 18 |
| C10a | 68.93–69.67 | 15 | 12 | 56.6 / 105.4 | 20 |
| C10b | 64.74–65.04 | 15 | 19 | 47.0 / 90.0 | 20 |
| C10c | 76.69–77.42 | 13 | 12 | 48.3 / 82.3 | 14 |
| C10d | 77.96–78.45 | 15 | 23 | 34.6 / 69.1 | 15 |
| C10e | 76.04–76.46 | 15 | 24 | 30.8 / 58.9 | 15 |

[Transform parameters](registration.json) include the scale, residual distribution and list of extrapolations for each plate. [Panel matches](panel-matches.csv) include position, nearest and second-nearest distances, candidate tie and coverage by the control hull. A nearest neighbour alone is insufficient for assignment. In particular, nearly coincident grain sites can make it impossible to resolve two symbols even at perfect registration.

For F1, use its own graticule, fitting each axis separately at two-arcminute increments. An alternating-tick check gives maximum residuals of 0.175 px east–west and 0.225 px north–south. Nevertheless F1 and S1 differ systematically. Among the 66 single `S` picks, 41 have easting offsets between −472 and −279 m, with median **−443 m** and median northing offset **+8 m**. The other 25 have easting offsets −84 to +11 m, median −11 m, and median northing offset +10 m. The descriptive split at −100 m falls in a large gap. A global shift would harm the latter group.

After freezing the inputs, we tested a datum explanation and additional registration perturbations using [station comparisons](locator-comparison.csv) and [locator tests](locator-tests.json). Treating St Vincent 1945 geographic coordinates (EPSG:4607) as WGS84 longitude and latitude would displace these positions roughly 331 m west **and 159 m south**. The median residual in the western group remains 201 m. C2–S1 offsets for 32 of those stations have a median of 8.7 m. Sites 3, 11, 15 and 20 in that group have Horwell or Frey positions agreeing with S1 to about 1 m. This supports keeping S1. The cause of the displaced F1 group remains unresolved.

## Why change 28

[Figure 10a D7](figures/C10a.svg) · [b D7](figures/C10b.svg) · [c D7](figures/C10c.svg) · [d D7](figures/C10d.svg) · [e D7](figures/C10e.svg) · [S2 upper D7](figures/S21.svg)

- The inland C10a mark at (301.8, 373.5) lies 65 m from S1-28 under that panel's calibration. The next S1 station is 1.22 km away. The placements in b through e give offsets 44, 37, 24 and 35 m. Neither 28 nor 73 was an anchor. Under all single-anchor deletions in C2 and C10, 28 stays closest to its proposed marks, with maximum mismatch 85 m after rounding up and the next candidate always farther than 1.14 km. All six picks are within the anchor hulls.
- Both readers found **4, 12 and 20 mm** at the inland point in a, b and e. The two coastal neighbours carry separate 5s in a. Panel c has a plausible 3 mm at the inland point. The 2 mm in d may belong to row 8. Do not assign it twice or require a component sum to close. A total of 20 mm can coexist with 4 mm of U1 and 12 mm of U2. The supplied 40 mm of U1 alone already exceeds that total.
- S2's colour gives about **4.02 cm**, and the corresponding inversion input uses **60 kg/m²**. Both support the numerical value in S1. The loading equals the assumed conversion of 4 cm. Neither establishes a second field reading. A wrong map value, a different visit or preservation loss between observations could explain the contradiction. We use 0.4 cm conditional on the shared-station interpretation, preserve the literal 4 cm, and test the printed value and omission individually. No U2 change follows.

## Why hold 73

[F1 B18](figures/F1.svg) · [C2 C17](figures/C2.svg) · [S2 upper A19](figures/S21.svg) · [S2 lower A19](figures/S22.svg)

The S1 coordinate 694377 E, 1467140 N projects to F1 (589.75, 474.92) and C2 (267.44, 470.77). The closest digitized marks are 3.70 and 3.44 km away. In contrast S2 has two **separate** patches at that coordinate. Their colours correspond to about 2.46 and 10.04 cm, close to S1's 2.5 and 10 cm. This supports use of the coordinate in the compiled dataset. A missing station on two earlier locators remains possible.

A single changed digit or any one transposition within either printed UTM field yields 150 distinct alternative pairs. The closest of those to either map's marks, 690377 E, 1467140 N, is still 801 m from F1-S21 and 857 m from C2-S21, both already assigned. This diagnostic cannot exclude a compound keying error or a position copied from a different record.

Two C2 candidates suggest the same general area about 6 km north. C2-XN agrees with the printed easting within a metre at map registration precision. C2-XS differs by about 70 m but lies 40 m from F1-X73, versus 200 m for C2-XN. The two C2 marks are 239 m apart. Each stays within 2 m of its mapped position under all single-anchor deletions, much smaller than this separation. That stability concerns registration alone. The true station association remains unknown. Compare the printed position and both explicitly conditional placements near 694380 E, 1473260 N and 694310 E, 1473030 N. They are mutually exclusive.

## Other disputed readings and drawn profiles

- **7 and 27** have apparent U2 labels 12 and 10 mm, against S1's 10 and 12 mm. **11 and 16** read 65 and 55 mm of U1 and 30 and 20 mm of U2, also reversed from the table. At **23 and 24** even the order is uncertain. We list the upper then lower labels without resolving which belongs to which touching point. **29** has a tentative 5 mm in a against 4 mm in S1. **48** may carry 35 mm in b, with 40 mm nearby. Preserve the table order and test alternatives. No arithmetic contradiction comparable to 28 resolves these cases.
- [Nine profile cards](figures/profiles.svg) use the separate 5 cm bars in C2. The top group spans 160 px, the bottom 116 px. Scale the vertical differences, including the two plausible total tops where clasts protrude. [Section comparisons](section-comparison.csv) are **diagnostics**. Rounded calculated heights do not imply 0.1 mm precision in the field. An undrawn basal layer can be too thin to resolve.
- The figure's locality numbers and Table S1 row numbers differ. Section 32 on the east side is closest in context to the 40/46 group. S1-32 is on the west. Dark View Falls is numbered 37 on Fig. 2 and 38 in the Fig. 3 caption. S1-38 is on the opposite side of the island. The section drawing, photo total and S1 thicknesses need not be from a single profile. At Sandy Bay, the profile numbered 15 and the Frey school locality favour S1-15 despite the nearby printed locator number. Sections 652 and 602 are retained with their own labels. Their identities cannot be inferred by trimming a digit. Do not duplicate observations from drawings.

## Colour bar test

The upper S2 bar has labelled ticks 50 to 0 cm. The lower has 20 to 2.5 cm, and extending its fitted line to the lower edge gives about 0.29 cm. A forced zero would distort this calibration. We register column position from S1 rows 1 and 9 in the lower plot and northing from two numeric ticks per plot. At each centre take the closest Euclidean RGB on the corresponding colour bar and average tied heights. The [colour register](colour-check.csv) records each colour distance, position, patch size and ambiguity. A coloured patch requires channel range above 9. Eight-connected components with 95–110 pixels and a single projected centre are classified as separate. Other coloured patches at projected centres are flagged touching. Background has no interpreted thickness.

There are 25 separate U1 readings and 33 separate U2 readings, all within 0.11 and 0.06 cm respectively of S1 at reported precision. Isolated centroid checks excluding the two calibration sites have RMS discrepancies of 42–43 m, about one pixel. Overlapping sites are much less reliable. U1 zeros 23 and 70 and U2 zero 69 land on coloured clusters. In [upper S2 C19](figures/S21.svg) the patch at **75** is close to 50 cm, far above 5 cm in S1 and the 23 cm maximum in its column. The patch touches its neighbour. We retain S1, with no additional observation from colour. S2's consistency elsewhere and its use of the printed values at 28 and 73 are reasons to treat it as evidence of the data edition.

## Replay

Run from the repository root after installing the project dependencies.

```sh
python -m benchmarks.st_vincent_panels
python -m benchmarks.st_vincent_evidence
python -m benchmarks.st_vincent_identity
python -m benchmarks.st_vincent_cards
```

The commands check the published artifacts. Add `--write` to regenerate them. The [source procedure](../../sources/soufriere-st-vincent-2021/README.md) checks the original PDFs and supplementary files in a separate cache. The colour, section, identity and visual diagnostics never enter the model as independent observations.
