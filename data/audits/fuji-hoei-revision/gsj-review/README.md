# Fuji 1707 field logs and the basal white pumice

The Geological Survey of Japan logs contain more than one thickness concept. The depth increment of the whole Hōei sequence can include all or part of several phases. A pale bed at its base may include both the opening white pumice and darker material from the transition into the next phase. The [2011 reconstruction](../nihon-review/README.md) equates A with Ho-Ia and describes that transition as gradational.

This review identifies **nine candidate depths and seven alternatives** before comparison against other surveys. The counts are profiles to investigate. They make no claim that every candidate is an independent site. Blank entries carry no zero thickness, detection limit or local absence.

[GSJ original files and permissions](../../../sources/fuji-holocene/README.md) · [Profile inventory](sites.csv) · [Bed and facies ledger](observations.csv) · [Basal interpretations](../../../sources/fuji-hoei-revision/gsj-logs/basal-review.csv) · [Integrity checks](provenance.json) · [Code](../../../../benchmarks/pacific_hoei_gsj.py)

## Coverage and original units

The [OFR 732 register](../../../sources/fuji-holocene/gsj_openfile_732_2.xlsx) lists 62 profiles. The [stratigraphic catalogue](../../../sources/fuji-holocene/gsj_openfile_732_1.xlsx), row 3, links `Ho`, Hōei, S-25 and AD 1707. The [logs](../../../sources/fuji-holocene/gsj_openfile_732_3.xlsx) give cumulative depth, individual bed, unit name, total unit thickness, facies and maximum particle diameter in columns A through F. Depth and diameter have the same cm unit. A size in column F never substitutes for thickness in B. For example, at 200330-3 the listed maximum is 3.2 cm for a 2 cm white bed.

* Cross-check each profile’s coordinates and code against the register. Scan every populated cell below the header for Hōei names, the year and alternate unit codes. Of 65 hits, 63 identify Hōei units at 31 stations. The other two describe **admixture in soil**, at 011202-3 and 191212-2. Leave both soil depths out of both the A and the whole-deposit series. Of 62 profiles, 29 make no explicit Hōei claim.
* The earlier [OFR 601](../../../sources/fuji-holocene/gsj_openfile_601.xlsx) gives matched locations for all 22 older logs. Sixteen repeat Hōei mentions in 45 rows, one in soil. All overlapping A, B and D entries agree after matching rows. The station code 031029-4 became 031030-4. Repeated editions supply no new independent measurement. None of the 110 matched mentions has analytical entries after column F.
* At 011202-1 the 62 cm thickness excludes 8 cm of overlying hyperconcentrated flood sediment and 2 cm of soil. At 030227-2 the slump involving S-22 and S-23 **underlies** Hōei. At 200329-2 the lower two facies rows have no separate thickness entry, so retain the 78 cm whole sequence once and the white pumice as present.
* [Other table hits](other-tables.csv) cover the non-profile workbooks. OFR 702 Table 1, the 233-station survey, has no Hōei thickness and diameter pair. Both `Ho` fields in Table 3 are **holmium** between Dy and Er. OFR 626 and 691 use 宝永 in a Hōei crater-rim place name and in descriptions referring to the crater wall. Those are geographic references to exposures of other units.
* Both log editions carry one [cumulative-depth conflict](kamitakatsuka-check.csv) at 031029-2. In 732, worksheet XML sheet28, A6 = 155 and the literal A7 = 180 imply 25 cm while B7 gives 15. A8 adds B8 = 10 to produce 190. D5 explicitly adds B5, B7, B8 and B6 for a total of 180. In 601, sheet17, the same issue occurs one row lower. Prefer 180 for the whole-deposit inventory and preserve 190 as an alternative. The white bed is 10 by either reading. A duplicated inconsistency cannot identify which original field entry was wrong.

## Which basal beds are identifiable?

Five sites have especially clear physical separation. The logs distinguish white from black pumice within Ho-I at 011130-1, 16 cm, and white below dark andesitic pumice at 031029-2, 031029-3 and 031030-4, respectively 10, 8 and 12 cm. The white layer beneath dark scoria at 031101-1 is 17 cm and the later chart independently agrees with the arithmetic. The Tarōbō log describes impact-fractured bombs. Test its removal when estimating dispersed fallout.

At 200330-3 a 2 cm white bed overlies soil and underlies dark grey scoria. At 011203-1 all 8 cm of Ho-1 are called white pumice, with dense black Ho-2 next above. The latter has no resolved black Ho-1 bed. This permits a broader assignment than in the detailed A/B logs. By comparison, 011202-1 and -2 explicitly describe **mixed white and black** pumice in the 4 and 2 cm Ho-I depths. Keep these combined measurements separate.

Three single pale grey beds with no independent colour or contact control, at 020418-3 and 020804-2 and -5, remain alternatives. A fourth, 020804-1, has separate evidence from a later diagram at the same site. The 201005-1 facies note describes coarse basal pumice lapilli with a parenthetic `6cm` and no colour. F5 records a 3.2 cm maximum. The parenthesis may refer to bed thickness or the grain size of a different component. Preserve 6 cm as a test only.

## Seven published section scales

Compare [Yamamoto et al. 2011](https://doi.org/10.9795/bullgsj.62.405), pp. 408–410 and Table A3 on p. 422, with [Yamamoto et al. 2020](https://doi.org/10.9795/bullgsj.71.517), pp. 521, 525–531. [Earlier station coordinates](../../../sources/fuji-hoei-revision/gsj-logs/locations-2011.csv) use **DD.MMSS**, so 35.2145 means 35°21′45″N. Of seven place comparisons, six fall within 101 m of their [GSJ counterparts](location-checks.csv). Loc. 6 at Maboroshinotaki lies 833 m from Maboroshinotaki-shita. Keep those places distinct. Figure 4 of 2011 depicts a break through Hōei at six sites and a small undivided cap at Loc. 13. Figure A4 of the same paper gives debris-flow gravel and sand above the uppermost lava at the JMA-V28 borehole. Neither figure isolates A.

[Native contacts and scale readings](../../../sources/fuji-hoei-revision/gsj-logs/sections.csv) use centrelines of horizontal strokes on the *lithology column*. On 2020 pp. 526 and 530, the adjacent text dividers terminate at different heights. Use the two nearby major ticks, 50 cm apart, to calculate [graphical depths](section-scales.csv). The number of decimals helps reproduce the measurement. The section symbols, choice of contacts and field heterogeneity set much larger uncertainties. An upper black rectangle often depicts only the bottom part of a much thicker unit. Never treat its drawn depth as the measured overburden.

| Log | White layer scaled from figure | Independent arithmetic and decision |
|---|---|---|
| 011130-1 | 16.04 cm in 2011, 16.03 in 2020 | In 2020 the black text is 236 cm. Subtraction from 252 gives 16, equal to B7. |
| 031101-1 | 16.05 cm | 409 − 392 = 17. Use the direct B12 reading of 17. |
| 020804-1 | 8.58 cm | The 2020 diagram explicitly labels **white** pumice. The 9 cm pale grey B8 bed at the same coordinates has the corresponding position beneath black scoria and above scoriaceous soil. Retain a test without this correlation. |
| 031031-4 | 7.34 cm | Figure 7 shows white at the bottom of a 50 cm sequence. OFR 732 calls all 50 black scoria. Nearby KML #39 at 56 m gives 25 A and 25 B. The two 50 cm amounts need not represent the same interval. Treat the graphical 7 as an alternative. |
| 090913-2 | 11.95 cm in 2011, 8.69 in 2020 | Both workbooks give 340 cm and basal pumice. In 2020 Figure 8 the black scoria is labelled 330. Infer 10 by subtraction, with alternative graphical readings of 12 and 9 and a test by omission. |

At 090913-2 the 2011 figure reports maximum clasts of 7.2 cm white and 6.2 cm black. These equal the Dainichidō pair in OFR 732. The 2020 figure retains the white 7.2. The corresponding 090913-2 workbook cells give no maximum for the Hōei row. It remains possible that a label was reused. The independent log total and presence of basal pumice merit consideration even with that uncertainty.

The [Kobayashi et al. (2007) paper](https://doi.org/10.9795/bullgsj.57.409), §2.1.2 and Figs. 4, 6–8, separately identifies Hōei at Tarōbō and at the eastern sections. The field sketches include breaks, an undivided unit or an unscaled contact. None provides a white subunit depth. The [KML and 1984 proximity checks](neighbours.csv) retain the nearest three of each and all within 1 km. These distances rank comparisons. Identity requires locality and stratigraphic evidence.

## Interpretation of the contour-volume check

[OFR 702 Table 2](../../../sources/fuji-holocene/gsj_openfile_702_2.xlsx) uses the whole Hōei sequence. Recalculate the five [Legros lower estimates](whole-volume.csv) from `3.69 × area in km² × cm / 100000`. The largest, **1.109659 km³ bulk**, occurs at 16 cm. AH17–19 then correspond to 0.443864 km³ dense rock and 1.110 × 10¹² kg, using the workbook’s 1 and 2.5 g/cm³. These calculations cannot validate a fit of the first white layer or recover unobserved offshore thicknesses.

## Replay

From the project root with the project environment active, run

```sh
python -m benchmarks.pacific_hoei_gsj --verify
python -m pytest -q tests/test_pacific_hoei_gsj.py
```

For an optional native figure check, obtain the [2011 paper](https://www.jstage.jst.go.jp/article/bullgsj/62/11-12/62_405/_pdf) and [2020 paper](https://www.jstage.jst.go.jp/article/bullgsj/71/6/71_517/_pdf). Use the complete PDF checksums in the receipt. Truncated PDF downloads can render early pages. The replay uses Poppler `pdfimages` and checks the paper digest, size and SHA-256 of each 8-bit greyscale image, and horizontal contacts and ticks. Run

```sh
python -m benchmarks.pacific_hoei_visual --ya11 2011.pdf --ya20 2020.pdf --out /tmp/hoei-checks
```

Output crops stay local. The optional check verifies geometry. Interpretation still requires looking at the printed facies and axes.
