# Replaying the sieve audit

[Findings](README.md) · [Study design](PLAN.md) · [Sample links](SAMPLES.md) · [Input sources](../../../sources/aniakchak-1931-t1/sources.csv)

The default arithmetic and audit checks run from the repository root with Python 3.10 or later and the standard library. No private directory or network access is needed.

```sh
python -S -m benchmarks.aniakchak_1931_sieve
python -m pytest -q tests/test_aniakchak_1931_sieve.py
```

By default the first command verifies the archived tables and plot byte for byte. Passing `--write` regenerates derived files only. Tests also pin the source readings and the plan. The following optional checks use the unmodified local source files N03 and MP164 named in the source register. Substitute their paths as appropriate.

```sh
python -S -m benchmarks.aniakchak_1931_sieve_sources --raw uaf1090.pdf
python -S -m benchmarks.aniakchak_1931_sieve_field --mp164 mp164.zip
python -m benchmarks.aniakchak_1931_sieve_sources --raw uaf1090.pdf --overlay results/appendix-b-review
```

* Use Poppler `pdftotext` and `pdfimages` (review used 25.03.0), and GDAL `ogr2ogr` for the archive. The PDF and ZIP checks verify their digests first. The PDF step extracts 71 JPEG streams to temporary storage. Allow about 100 MB. A text extraction change merits review against the scan. Unchanged raster and reading hashes can still support the arithmetic if text positions differ between Poppler versions.
* The optional local overlays additionally need Pillow and DejaVu Sans Mono. Supply an unused output directory under ignored `results/`. Do not commit thesis fragments. Each panel compares four pages. Black shows the scan, blue the text candidates, with % signs and stray underscores suppressed for display only. Read from the top down for ID, total and pan, φ95/84, φ16/5, median/sorting and F. The paired columns below are grams and cumulative wt%, with a separate pan strip at bottom. Check clipped glyphs directly in the full-page scan before changing a reading.
* The archive check reads the MP164 FileGDB sample table, including records outside the 1931 name filter, for `ANI-`, `AC-0` and `Aniakchak_Site_` prefixes. It compares the matching labels and four controls (45B, 76, 76_bomb, 77) to [archive.csv](archive.csv). The extracted layer and first “cm thick” or “mm thick” tokens are search aids. The SHA-256 for each description is over the unmodified decoded UTF-8 string. The standard replay uses the existing [MP164 extract](../../../sources/aniakchak-1931-t1/checks/mp164-samples.csv) and the source sections, without GDAL.

## Evidence trail

The [extraction](../../../../benchmarks/aniakchak_1931_sieve_sources.py) uses the OCR heading “Grain” (a split heading on p. 182) as its local anchor. [Text candidates](text-layer.csv) retain anchor centers in PDF points from top left, PDF page and exposure. The [raster list](plates.csv) gives the original JPEG dimensions, resolution and hashes. Use the [overlay generator](../../../../benchmarks/aniakchak_1931_sieve_readings.py) for visual checking. Each PDF page is the printed page plus 14.

[Visual changes](visual.csv) record all 16 differences from the candidates after a comparison on all pages. Twelve concern sample IDs on pp. 169, 170, 174, 176, 177, 182, 192, 195, 199, 207, 224 and 225. On p. 207 a vertical rule appeared as an extra character in the final cumulative percentage. The original scans have visible minus signs missing in three φ16 values on pp. 210, 232 and 233. No predictions from mass conservation or interpolation were used to change the readings.

The [first visual table](readings.csv) was fixed before the full numerical check (SHA-256 `2c5c68b6371c0103141b876bcffd10da07a3caa569639110d87fc9aace85890b`). A second reader familiar with the squared-fraction hypothesis recorded [independent readings](independent.csv) before seeing that table. All six IDs and 66 numerical fields agree. Knowledge of the hypothesis and the two motivating examples limits claims of blindness. Post-calculation review of three conflicting percentiles left the table unchanged.

* `total` is W in grams. For i = 0…18, `g{i}` is the mass retained at the sieve labelled −5 + i/2 φ. `g19` is the >4φ pan. `c{i}` is cumulative wt% from the coarsest through that row. Zeros remain printed zeros. All 3,479 requested numerical entries were legible. No dashes, censored or illegible values were encountered in those fields.
* Both layouts report the pan under NA, the “not accounted for” component category explained on p. 163. NA here names a category, and all 71 pan entries are numerical. `wide` indicates the 37 sheets with component counts, `narrow` the remaining 34. Particle counts, type percentages and graphs are outside the mass test.
* `bulk_pan` and `F` are percentage points, with the printed % sign retained on F. `phi5`, `phi16`, `md`, `phi84`, `phi95` and `sigma` are in φ. [Field links](appendixA.csv) report layer context in cm including subintervals and explicitly distinguish uncertainty. Use [field.csv](field.csv) for one row per sieve table. Page 218 has two field candidates.
* The [field script](../../../../benchmarks/aniakchak_1931_sieve_field.py) joins these records and compares the [Table 7 reading](table7.csv). The table was separately read on p. 53, PDF p. 67. Site 16 is distinguishable from the Main Crater sequence even though both report height in cm.

## Calculation conventions

[Mass rules](../../../../benchmarks/aniakchak_1931_sieve_mass.py) · [Quantiles](../../../../benchmarks/aniakchak_1931_sieve_quantiles.py) · [Report](../../../../benchmarks/aniakchak_1931_sieve.py) · [Figure](../../../../benchmarks/aniakchak_1931_sieve_figure.py)

Use exact rational arithmetic through scoring. The reported diameter ratio 2^(−Δφ) is evaluated at 30 decimal digits. Derived files display nine decimal places for replay. These do not indicate physical precision. A match uses half a printed unit inclusive, plus 10⁻¹⁰ in that unit. An interval match separately allows every mass within 0.0005 g, truncated at zero. The [sign test](signs.csv) allows rounding of each of the four quantiles as well as σ. Marginal compatibility is necessary but does not require a simultaneous solution across fields. Flags 1 and 0 mean true and false. Blank derived entries denote unsupported, unbounded or inapplicable cases, distinguished by the surrounding fields.

1. In [curves.csv](curves.csv), `raw` divides each mass by its indicated denominator D = S or W. `squared` assigns (P/D)² to the pan and distributes the balance over C. `expanded` weights each retained m/D by (1 + P/D) and the pan by P/D times its direct fraction. `retained` sets pan mass to zero and divides by C. The last rule closes at 4φ. No denominator was unusable. The two S formulas for the squared rule coincide algebraically. The W versions coincide here because W = S.
2. `miss_indices` lists all failed cumulative rows by zero-based index. `matches_to_3_5` covers the first 18. Signed worst and other errors are prediction minus printed value. A shared cell admits at least one common rounded display for both predictions regardless of what was reported. Worst-case ties in summary tables show the earliest page.
3. [Required weights](required.csv) use the stated bulk percentage and its half-place bounds. `relative` is the multiplier on P holding C fixed. `subtract_g` and `hypothetical_wet_pct` express the same hypothetical reduction in grams and as a percentage of P. A positive measured P with a rounded zero pan share leaves no finite nominal total holding P fixed. The interval has a lower end and no finite upper end.
4. In [passing.csv](passing.csv), the first included bin is 11 for passing 1 mm. Indices 10 and 12 are challenges. The `printed` rule subtracts the preceding cumulative from 100. Direct and squared S bounds keep the shared numerator and denominator terms together. For retained passing mass a, retained excluded mass b and pan P, the normalized fraction is 1 − b(a+b+2P)/(a+b+P)². It increases with a and P and decreases with b.
5. In [quantiles.csv](quantiles.csv), `closed` requires both bounding sieve coordinates, retaining zero-mass classes. The first class reaching the target and the immediately preceding class set the slope. A crossing in index 0 gives φ ≤ −5 and a crossing in 19 gives φ > 4. `agrees_with_limit` tests only this direction allowing display rounding. `clip` sets these crossings to −5 or 4, `extend` adds half a φ interval at each end. [Sorting](sorting.csv) is unsupported when any required percentile lacks support in that mode.
6. [Scores](scores.csv) count all comparisons and exclusions. [Paired values](paired.csv) compare transformed minus direct on shared closed support, `pp` denoting percentage points. [Shifts](shifts.csv) describe the unweighted pages within each exposure or omission scenario. Exposure groups partition the census. Omission controls overlap with each other and with those groups.
