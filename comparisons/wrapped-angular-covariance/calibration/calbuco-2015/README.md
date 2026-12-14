# Calbuco 2015 · the observation signs lost between tables

**Eight fitted depths are thresholds in the original table.** Three other fitted intervals have a leading greater-than sign whose scope is unclear. Two stations previously excluded as ambiguous 1 cm depths have explicit upper bounds. The [205-site fit](../../../../eruptions/calbuco-2015/README.md) predates this comparison.

[Source locations, licence and hashes](sources/) · [Field audit](../../../../data/audits/calbuco-2015/README.md) · [Fixed numerical test](qualifiers/PLAN.md) · [Independent source check](../../../../benchmarks/calbuco_thresholds.py)

## Four different samples

| Purpose | Observations and interpretation |
|---|---|
| [Archived principal](../../../../data/audits/calbuco-2015/) | 205 numerical stations. Ranges remain ranges. Eight readings entered at face value have single thresholds in the original table. |
| [Six qualifier comparisons](qualifiers/) | Hold the survey fixed at 205 to isolate upper and lower bounds, then add two excluded upper bounds for 207. The [independent controls](qualifiers/CONTROLS.md) test the event law and the small change of prior from adding sites. |
| [Companion workbook](ledger/) | 183 candidate stations after additional judgments on preservation and ambiguous entries. This is one exclusion scenario. It combines several choices and cannot isolate a sign effect. |
| [Mingari et al. validation](compiler/) | The second software release forms 204 midpoints from its own feeds and exclusions. Its input and purpose differ from all three above. |

For an unsampled site a thickness measurement is usually unknown. Holding coordinates fixed, could changing its thickness change which *other* stations train a predictor? Under the [published selection rule](compiler/PLAN.md) at 50%, the answer is yes for at least **21 of 102** validation stations, even when those stations must remain in validation. This rules out interpreting this selection as based only on location. It gives no estimate of the size or sign of a change in forecast error.

A [second calculation](../../../../benchmarks/calbuco_membership.py) uses the original public station feeds, spherical chord geometry and the two order statistics bracketing the split. It compares all 408 half/double cases and the 22 individual examples including forced station exchanges. From a full checkout run

~~~sh
python -IS benchmarks/calbuco_membership.py
~~~

The calculation shares the mathematical selection rule and station bytes. The [full replay](compiler/REPLAY.md) also tests the original greedy procedure, scores near ties and other split sizes. These replays reconstruct the mathematical rule. They do not establish the exact historical ordering of ties or rerun atmospheric forecasts.

## A reproducible source comparison

[Van Eaton et al. (2016)](https://doi.org/10.1002/2016GL068076) measured the deposit from the two main pulses on 22–23 April. Their Table S3 and the companion locations and grain-size workbook are preserved under [UKRI accession 114389](sources/manifest.json). **Contains data supplied by UKRI.** The [Mingari et al. feed](https://doi.org/10.5281/zenodo.7259531) is available under CC BY 4.0. We inspected Table S3 column D, reported in centimetres. Columns D–F of the companion map worksheet use millimetres as their headings and contain notes with explicit units. Read the note before converting.

The [original ZIP](../../../../data/sources/calbuco-2015/calbuco2015.zip) has 163 rows in `POST_DATA/grl54177.csv`. All 163 labels agree with the corresponding source rows after trimming spaces. The same member is closest by coordinate in every case. A local tangent-plane check puts all offsets below 0.71 m and every runner-up beyond 17 m. This verifies the **crosswalk**, without establishing the accuracy of either position on the ground.

| Table S3 rows | Stations | Original reading in cm | In the 205-site edition |
|---|---|---|---|
| 11, 23, 48, 53 | Cz.9, Cz.n.a.2, CAL039, CAL044 | >3, >1, >1.5, >1 | Treated as measured at the thresholds |
| 19, 21, 22, 32 | Cz.17, Cz.19, Cz.n.a.1, CAL022 | <1, <0.01, <0.01, <0.05 | Treated as measured at the thresholds |
| 20, 27 | Cz.18, CAL002 | <1, <1 | Excluded from fitting |
| 38–40 | CAL028, CAL029, CAL030 | >0.1–0.3, >0.1–0.4, >0.1–0.5 | Used as closed intervals |
| 61 | CAL052 | 0.1 | Used as 0.1–0.2 |

CAL052 is the sole disagreement in the numbers after removing the leading signs. The signed intervals could reflect local variability or preservation limits. The symbols do not by themselves define the observation likelihood. Nor does a point below a limit mean zero. Do not translate a missing station or a printed zero into a bound on this evidence.

From this edition with standard Python run

```sh
python -IS benchmarks/calbuco_thresholds.py
```

The default check reads the [source manifest](sources/manifest.json), authenticates the ZIP and fitted table, and compares the 14 recorded exceptions with the public feed. It does **not** reread the workbook. For an independent source comparison, point `WORKBOOKS` to an external folder containing the authorized original as `s3.xlsx`.

```sh
python -IS benchmarks/calbuco_thresholds.py --workbooks "$WORKBOOKS"
```

This option authenticates the workbook bytes and checks the original labels, coordinates, signed values and ranges for all 163 records. The station-order check is independent of the proximity check. Neither mode regenerates the input, interprets the companion worksheet or fits a model. If the principal edition changes, recover the public feed and fitted table at the [input revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/479240bc6a9e87ee67720184470edac6363d5cc6) before replaying.

## Which interpretation changes?

A [previous sensitivity](../../../../data/audits/calbuco-2015/SENSITIVITY.md) added Cz.18 and CAL002 as 1 cm points and raised the global median-map integral by 41.61%. The original reports cannot justify that scenario as a measured-depth correction. It remains useful as a stress test of the legacy table.

[Restoring the eight signs](qualifiers/README.md) reduced the integral of the median map by 1.16%. Adding the other two as limits reduced it another 0.08%. Seven smooth-field interquartile bands still fall on the opposite side from their reported limits. Check the [paired assignments](qualifiers/pair/PLAN.md) and decide which beds support primary thickness at all. For example, the two companion worksheets both describe CAL087 as non-primary. For CAL093, 0.11–0.12 cm in S3 conflicts with 11–12 mm in the other file. The two tabs reuse observations. They do not give two independent votes. Preserve the alternatives and review their effects before replacing any field release. The survey also leaves a 239° azimuthal gap, so the total is sensitive to how fallout is inferred outside the observed sector.
