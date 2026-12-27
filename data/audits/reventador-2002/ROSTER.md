# El Reventador fit roster

The [design](DESIGN.md) precedes the following list. The [registry](../../datasets.json) pairs the [reported survey](../../inputs/reventador-2002-survey-reported.csv) with the [fitting table](../../inputs/reventador-2002-survey-observations.csv). Both reproduce the 68 accepted rows from [the survey builder](../../../benchmarks/reventador.py), SHA-256 `56e9dbcdcd5e7f9776d864a22c07cc1b522f86519c72792e7f90779775b960dd`. The 65 measurements, two upper limits and one interval require no minimum conversion. Use the same output bytes for both tables.

| Runs | Inputs |
| --- | --- |
| principal | 65 A1 positives, S14–15 as upper limits and the SEQU facility interval. Full release. |
| raw, loose, rain | Same 67 A1 rows without SEQU, one column per run. |
| raw-west, loose-west, rain-west | Same three columns without the three near-source, non-author reports. |
| printed-loose, printed-rain | Same 67 rows. Test 0.6773 on fully wet raw depth, then Table 1 note e on the unrounded result for the rain version. Preserve A1 elsewhere. |
| late, no-S2, no-distance, no-limits, no-peak, no-last | From principal omit respectively all first-day records including SEQU, S2, S36 and S68 together, S14 and S15, S53, or S48–69. |
| ice | Add the 4 cm interval at ANT to the principal. Deliberately incompatible timing. |

Use the 12 fixed inspection locations S1, S2, S3, S4, S5, S8, S14, S36, S53, S68, SEQU and ANT. Evaluate contours at 3, 10, 20 and 40 mm. Preserve absent crossings. The 15 paired alternatives need median integration and point checks only. Do not treat them as 15 additional validations.
