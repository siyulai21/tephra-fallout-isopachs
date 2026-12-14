# Rebuild the Calbuco source comparison

[Findings and decisions](README.md) · [Source links and attribution](../sources/) · [Hashes and counts](checks.json)

**Contains data supplied by UKRI.** BGS accession 114389, [Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/). The Mingari et al. [v1 release](https://doi.org/10.5281/zenodo.7259531) is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This comparison adds crosswalks, interpretation codes and conditional alternatives to the [earlier field audit](https://github.com/siyulai21/tephra-fallout-isopachs/tree/479240bc6a9e87ee67720184470edac6363d5cc6/data/audits/calbuco-2015). The manuscript discussion of [Mingari v2](https://doi.org/10.5281/zenodo.7877915) is an additional source check. All numerical ledger tables use the v1 ZIP.

## Three levels of verification

Use the project Python environment from the repository root. The [reference revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/0ef741655d4c8aaa22c4eac8b5e1ed29d64ee564/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources) identifies the two external workbooks. No raw workbook is included here. The scripts do not execute the deposited code or spreadsheet formulas, download material, change the survey or make a fit.

1. **Receipt only.** Run `python -m benchmarks.wrapped_angular.calibration_calbuco_study --receipt`. This checks the public files against the recorded hashes, without reinterpreting the data.
2. **Public replay.** Use the following commands to verify the decisions given the recorded source classifications. This checks legacy row membership, recomputes all numerical candidate values from v1 endpoints, rebuilds position diagnostics at 163 targets, and checks the old pair distances and conditional contrast arithmetic. It cannot verify that transcriptions of omitted material, signed readings, source dates, original coordinates or alternative interpretations are faithful. See the [public checks](../../../../../benchmarks/wrapped_angular/calibration_calbuco_public.py).
3. **External source replay.** Add `--workbooks "$WORKBOOKS"` to `--verify` with an external directory containing authorized copies named `s3.xlsx` and `locations-grains.xlsx`. See the [source instructions](../sources/). The script checks both SHA-256 values before interpreting the XML. It then rebuilds all eight tables and the receipt from the source inputs and compares every byte. `--output NEW_DIRECTORY` instead of `--verify` writes only the derived tables and receipt to a fresh directory and requires the workbooks.

~~~bash
python -m pytest -q tests/test_calibration_calbuco_ledger.py
python -m benchmarks.wrapped_angular.calibration_calbuco_study --verify
~~~

If the earlier data have been revised, supply a directory with the five historical inputs. Three tests requiring that exact legacy tree skip when the files have changed. The CLI takes this explicit path in either replay mode.

~~~bash
rev=479240bc6a9e87ee67720184470edac6363d5cc6
prior=$(mktemp -d)
git archive "$rev" data/inputs/calbuco-2015-two-pulses-observations.csv \
  data/audits/calbuco-2015/localities.csv data/audits/calbuco-2015/near-pairs.csv \
  data/sources/calbuco-2015/calbuco2015.zip data/sources/calbuco-2015/Reckziegel-T2.csv \
  | tar -x -C "$prior"
python -m benchmarks.wrapped_angular.calibration_calbuco_study --prior-root "$prior" --verify
~~~

[CLI](../../../../../benchmarks/wrapped_angular/calibration_calbuco_study.py) · [Tests](../../../../../tests/test_calibration_calbuco_ledger.py)

## Interpreting the tables

* [Stations](stations.csv). All 163 S3 row references. Physical worksheet and CSV row numbers include headers and start at 1. Group the stated measurement dates into 27–29 April, 30 April, the unspecific 27–30 April window and June–July. `prior_kind` and `input_row` are empty for rows without their own earlier quantitative reading. `deposit_row` locates the compiler midpoint, `legacy_row` the earlier `localities.csv`.
* [Companion](companion.csv). All 147 location rows. Compare original D and preserved E to S3 after dividing mm by ten. Interpret the principal numeric part of F in cm where written and otherwise in the mm column unit. Preserve the distinction between the main range and any parenthetic extreme. Identify separately approximation, uncertainty, contamination, accumulation and original estimates. `f_vs_s3` compares the interpreted endpoints and signs. Mixed wording has the code `mixed`. `d_vs_s3` and `e_vs_s3` use `boundary` when a number equals a signed threshold. A matching endpoint does not turn a range into a point. An empty comparison means no linked S3 station. `grain_row` points to the second sheet. Compare its ID, coordinates, D–F, d50, d90 and remarks with the corresponding location entry.
* [Sensitivity](decisions.csv). One decision per S3 row. `measurement` gives a point or estimate in cm. `interval` uses both cm endpoints. `upper` and `lower` each use only one. `omit` never supplies a model endpoint. Flags include remarks that might concern the collected sample alone. [Alternatives](alternatives.csv) lists two mutually exclusive hypotheses per selected site. A weak lower for CAL028–030 assumes at minimum that the first value carries the greater-than sign. This is unresolved. Do not enter both alternatives for a station.
* [Other locations](map-only.csv). Thirty-one extra map IDs and broad geographic and evidence classifications. The WGS84 initial bearing and distance from the vent determine `prior_gap` and `beyond_prior`. These compare with the largest unsampled bearing gap and the maximum vent distance of the earlier 205. “Particle size” refers to d50 and d90 in I–J. MP and ML are blank here. Mode columns are not used. “Location only” signifies that the examined fields supply no thickness or particle-size measurement. The actual search effort is unknown.
* [Position diagnostics](support.csv). Each group uses all 163 feed locations as targets. `prior` is the previous 205, `extra` adds Cz.18 and CAL002, and `sensitivity` uses the candidate 183. Drop each target's own evidence ID before evaluating support. `member` records membership before that deletion. Use archived feed coordinates throughout. Hull distance is the unsigned planar distance to the boundary of the convex hull in WGS84 Lambert azimuthal equal-area coordinates centered at 72.618° W, 41.330° S. Status gives the side, with a 1 cm proximity tolerance. All other distances are WGS84 geodesic. Angles are clockwise from north at the vent. The annular window spans one half to twice the target distance, inclusive. The sector count also requires a bearing difference of at most 22.5°. These descriptive diagnostics use neither fitted residuals nor a presumed inspection probability.
* [Close pairs](close.csv). Reconstruct the earlier 150 m screen from all 262 records with coordinates. Check earlier rounded distances. Repeat using S3 locations and all 31 extra positions. Other records keep the earlier coordinates. Retain the union of qualifying pairs, including linked records.
* [Opposed limits](opposites.csv). Compare all upper and lower combinations at S3 coordinates. The dimensionless bound is the lower threshold divided by the upper threshold, conditional on exact local readings. Divide its natural log by the separation in km. The idealization leaves time, support and recording uncertainty unresolved.

## Source controls

The [reader](../../../../../benchmarks/wrapped_angular/calibration_calbuco_sources.py) uses XML shared strings and numeric cells at the pinned column addresses. It checks all ten stored coordinate formula results for EJ locations against the degree, minute and second numerals in their text. No external calculation is invoked. Blank entries, literal dashes, zero, signed values and unsigned positive points are distinct. The dash in `>0.1-0.3` separates numbers. No stand-alone dash occurs in these S3 or companion D–F fields. [Reading logic](../../../../../benchmarks/wrapped_angular/calibration_calbuco_readings.py)

The [station join](../../../../../benchmarks/wrapped_angular/calibration_calbuco_ledger.py) compares exact case-sensitive labels after trimming outer whitespace. Eighteen S3 labels have a trailing space. Before interpreting values it requires a unique nearest S3 station within 1 m as an independent position check. Among 163 feed rows the maximum nearest distance is 0.69971 m and the minimum second distance 17.63950 m. For the 116 linked map rows these extrema are 0.60321 and 17.91405 m. The closest remaining map location is 96.50298 m from S3. One location-only zero match remains a possible alias. Printed digits and conversion precision do not establish location accuracy.

[Position calculations](../../../../../benchmarks/wrapped_angular/calibration_calbuco_positions.py) use the WGS84 ellipsoid. The legacy feed order, orientation of endpoint columns and derived midpoint values are checked for both original CSVs in the v1 ZIP. For the separate c1–c24 control, the test reads geographical latitude from the column headed Longitude and vice versa. Match to C1–C45 by both coordinates within 0.0001° per axis, then verify the measured values. The printed model column is excluded.

In additional inspection checks, separate XML extraction reproduced the 163 decisions and 30 alternatives. An independent read-only data-only load with openpyxl 3.1.5 agreed with the working extraction on 1,036 numeric cells, 816 text cells and 419 blanks across the selected source and response columns. A spreadsheet extension warning concerned unsupported metadata. No workbook was saved by that reader. These checks do not authenticate observation surfaces or processing outside the supplied files.
