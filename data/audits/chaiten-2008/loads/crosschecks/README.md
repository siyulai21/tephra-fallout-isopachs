# Cross-checks on the 2016 particle data

The [proximal inversion](../README.md) asks whether grain-size data independently resolve two missing section values. Three additional checks show why station names, tabulated loads and anonymous values need separate treatment. None of the readings on this page adds a thickness to the survey. All refer to [Alfano et al. (2016)](https://doi.org/10.1007/s00445-016-1040-5), A16, A16-S1 and A16-S2 in the [source register](../../../../sources/chaiten-2008/originals.csv).

## A duplicated cumulative sequence

Use the same particle sizes and 2,140 kg/m³ fragment density as in the [proximal check](../README.md#recovering-the-anonymous-columns). The manuscript gives a distal bulk density of **997 kg/m³**. The [increments](distal-increments.csv) in the 42 distal SM2 columns Y–BN recover that total within 0.00003 kg/m³ at 41 stations. The reconstituted medians and sorting values agree to better than 0.00001 φ with those columns. The [mass balance](mass-balance.csv) fails for **AC, linked to 09-14**, with a total of 1,142.125 kg/m³.

All eleven cells in `AC9:AC19` contain a formula. The [archived CSV](cumulative-anomaly.csv) records only the literal text of each `f` element. The earlier audit described ten cells as numerical matches because this text was empty. In the original A16-S2 worksheet XML, AC9 defines the range and the expression `AA9+AC8`. Each of the ten following cells has a shared `f` element with the same group index and no expression of its own. The [shared-formula convention](https://learn.microsoft.com/en-us/dotnet/api/documentformat.openxml.spreadsheet.cellformula) applies the same relative references in each row. AC19 thus adds AA19 to AC18.

Independently check the numbers saved in the worksheet. Treat blank AC8 as zero. In rows 9 through 19 the number in AC equals the number in AA on the same row plus AC on the preceding row. All [11 numerical differences](duplicate-check.csv) are zero in binary64. Column AA already holds cumulative counts for 09-09. Column AC therefore accumulates **another site's cumulative counts**. Formula structure and saved values support the same explanation. Neither tells us who introduced it or which version was used elsewhere.

Do not repair the missing distribution by differencing twice. This would recover AA. The two Watt sites are distinct and both have separate entries of **0.5 mm** in [Appendix G](../../../../sources/chaiten-2008/Watt-G.csv). These thicknesses remain usable. The particle distribution for 09-14 is unresolved in this workbook. No change to the assigned thickness or to the other columns follows from that inconsistency.

## Do the plotted medians agree with the register?

The [scatter coordinates](scatter.csv) are the centres of the 22 proximal circles and 42 distal cross backgrounds in Fig. 5a, manuscript p. 50. The abscissa is log distance. Calibrate it and the linear ordinate with 19 isolated proximal pairs consistent with the size data and the distance register. These are selected controls. Their residuals are descriptive. The 42 distal markers are then tested in native drawing order against the workbook sequence without using their coordinates or values to reset either scale. Their largest absolute discrepancies are 0.697 km and 0.0016 φ. [All comparisons](scatter-check.csv) use [the recovered axes](registration.json).

No proximal marker reaches the F23 bulk median of +1.2 φ. The three unpaired proximal paths give approximately the following values.

| PDF path | km | Median φ |
|---|---:|---:|
| 24 | 10.552 | −1.518 |
| 25 | 7.941 | −2.340 |
| 26 | 6.272 | −1.917 |

Path 24 lies at the range expected for F23's alternate SM1.A coordinate and the median expected for F43. The three stations left over from the control set are F23, F43 and F13. These also have anomalous entries in the proximal SM1.A loading column. These coincidences do not identify a unique correction. The three scatter marks supply no defensible station position or amount.

## Are there more distal field records?

Fig. 7a–c on manuscript p. 52 has [42 point paths in each panel](distal-panels.csv). We use an affine fit to the 42 same-source Watt stations, starting from the plotted vent and a rough geographic scale, iterating minimum-distance one-to-one matching and affine least squares until stable. Only positions enter this step. All final matches are also individually nearest. The maximum residual is 0.193 pt and the largest leave-one-out residual is 0.217 pt at the final assignments. All three panels retain the same path order and differ only by translations to 0.001 pt. These are manuscript points in the display orientation as in [the reading guide](../README.md#from-a-pdf-symbol-to-the-printed-value).

We extract [station text](distal-labels.csv) by character coordinates because some adjacent decimal numbers appear as a single PDF word. The text centre is the decimal point. Each panel gets a minimum-total-distance matching of symbols to centres. All 42 medians in 7a agree with the identified register, a useful check on the geometric links. Panels 7b and 7c each have only **41** recoverable component labels for 42 points. The [geometric proposals](figure7.csv) for the latter two are recorded for reproducibility only. Neighbouring sites lack unambiguous leaders.

The [label inventory](load-inventory.csv) compares unlabeled multisets. Convert each of the 41 valid particle columns to weight fractions. Multiply each by Watt thickness in mm × 0.997 for a predicted kg/m². Test rounding directly to 0.1 and via 0.01. The coarse ash multiset agrees exactly with direct rounding. This alone cannot identify which site lacks a printed label. Neither rule accounts for all fine ash labels. At 30-04 the valid column yields about 1.75 kg/m² of fine ash. Both rules predict 1.8, above every printed value. The printed 1.3 does not arise in either expected multiset. A missing station or uncertain label assignment could change apparent discrepancies. We do not displace field measurements using these secondary labels.

## Reproduce

```sh
python -m benchmarks.andes_chaiten_grains --verify
python -m pytest -q tests/test_andes_chaiten_loads.py tests/test_chaiten_shared_formulas.py
```

The default verification checks the numerical files in this repository. With lawful access to just the registered A16-S2 workbook, run the following from the full checkout. This read-only check needs standard Python, verifies the file hash, group membership, relative references and definition, and does no spreadsheet evaluation. It skips the PDF extraction and the numerical comparison. The synthetic test keeps the saved numbers unchanged while removing a formula, and separately changes the numbers with all formulas present.

```sh
python -BS -m benchmarks.andes_chaiten_grains --originals "$ORIGINALS" --workbook-only --verify
```

Optional source extraction follows the [external file procedure](../../../../sources/chaiten-2008/README.md#repeat-the-source-extraction). It checks all three SHA-256 identifiers. The [checksums](SHA256SUMS) cover the five numerical source snapshots and the six derived products excluding the checksum list itself.

```sh
"$PDF_PYTHON" -m benchmarks.andes_chaiten_grains --originals "$ORIGINALS" --verify
```
