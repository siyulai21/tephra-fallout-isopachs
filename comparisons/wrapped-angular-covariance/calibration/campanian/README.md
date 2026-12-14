# Which Campanian records underlie the large distal errors?

**Eighteen of 20 high misses are anonymous entries in a compilation.** The other two are named archaeological records, both from the same citation group. Only one is a reading at a particular excavation wall. All 21 distal measurements, including the single observation inside the forecast interval, come from one geographic fold.

[Prior findings and protocol](PLAN.md) · [Source classifications](SOURCES.md) · [Decisions by evidence ID](records.csv) · [Historical survey comparison](../distal/) · [Shared component correction](../component-fraction/)

We knew the 20 high misses before designing this follow-up. Even a large arbitrary subset of the 21 measurements would necessarily preserve that direction. The question was how many misses could be traced to identifiable records, and what those records represent. We [fixed the source decisions](https://github.com/siyulai21/tephra-fallout-isopachs/commit/2a53a8e2040a3a58758c5167fcb807b1fffaa514) before joining them to individual validation outcomes. This is a retrospective audit of an existing historical edition.

![Among three named records the Borshchevo wall and Kostenki mean are high misses, while the Black Sea core is covered. All eighteen anonymous Russian entries are high misses.](distal.png)

We retained the original forecasts, training masks and measured thicknesses. A reading is distal if it lies farther from the vent than any retained training observation in its fold. A high miss lies above the 97.5th percentile of its **bed reading** forecast. A low miss lies below the 2.5th percentile. A negative log ratio means the forecast median is too thin. Membership in the interval depends on the full distribution.

## Where the evidence comes from

| Historical measurements | All | Distal | High | Low | Covered | Distal mean log ratio |
|---|---:|---:|---:|---:|---:|---:|
| All in this audit | 142 | 21 | 20 | 0 | 1 | −4.999 |
| Anonymous compiler entries | 78 | 18 | 18 | 0 | 0 | −5.273 |
| Named records | 64 | 3 | 2 | 0 | 1 | −3.353 |
| Named records meeting the narrower bed criterion | 59 | 2 | 1 | 0 | 1 | −2.645 |
| Land sections meeting that criterion | 2 | 1 | 1 | 0 | 0 | −6.896 |

The final two rows are subsets. The [complete table](groups.csv) includes unoccupied groups. The two explicitly summed phase records and one spliced two-unit bed contributed no distal measurements. Neither did the 30 Engwell marine entries or 13 POS513 marine cores. The 121 measurements within the training radii across all four folds had six high and eight low misses. They do not supply matched controls for distance, preservation or geography.

### The three named readings

The record IDs link to the [original locality ledger and sources](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/data/audits/Campanian-Ignimbrite/occurrence-review/localities.csv). Values below are rounded from the [same historical forecasts](../distal/reports.csv.gz), linked by the [row crosswalk](crosswalk.csv). Fold 3 has maximum training radius 1,562.36 km.

| Evidence ID | Context | Radius (km) | Report (cm) | Bed median (cm) | Forecast CDF at report | Interval |
|---|---|---:|---:|---:|---:|---|
| P06-B5 | Borshchevo 5 wall X218–Y46 | 2,241.31 | 12 | 0.01214 | 0.999620 | Above |
| P06-K14 | Kostenki 14 section mean | 2,237.89 | 1.4 | 0.01187 | 0.988288 | Above |
| BSC_721 | Visible Black Sea bed | 1,878.15 | 0.1 | 0.49869 | 0.111905 | Within |

* **Borshchevo 5** has a local assessment. Lisitsyn's [excavation section, Fig. 3](https://www.researchgate.net/publication/288265110_Cultural_layers_of_Kostenki14_and_Borschevo5_sites_connected_with_layers_with_tephra) records contacts at 2.70 and 2.82 m in unit 6b. The 12 cm reading excludes thin lenses and penetrating frost tails. Other exposures vary, from local thinning below 1 cm to an excavation maximum of 25 cm. The position approximates a shared archaeological parcel within about 1 km. See the [historical audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/data/audits/Campanian-Ignimbrite/occurrence-review/README.md#L30), [glass study](https://doi.org/10.1016/j.jvolgeores.2007.10.007) and [field account](https://doi.org/10.1016/j.jhevol.2008.08.018). Preservation of a recognizable bed does not establish its equivalence to undisturbed primary fallout. The other qualifying land section, Urluia, was inside the training radius in its own test fold.
* **Kostenki 14** is an inherited mean across exposed sections at Markina Gora. [Pyle et al., section 2](https://doi.org/10.1016/j.quascirev.2006.06.008) also appears in the Borshchevo record. Averaging several sections changes the target. The threshold miss here cannot be interpreted as a separate observation of the same kind as a single wall.
* **BSC_721** uses the visible bed once. The [Black Sea review](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4/data/audits/Campanian-Ignimbrite/black-sea) distinguishes the visible thickness from redistributed shoulders in shard counts. Its interval contains the reported reading even though the forecast median is higher.

### What survives the citation check?

The 18 anonymous high misses are S2-Russia01 through S2-Russia16, S2-Russia18 and S2-Russia19. They share [a compilation](https://doi.org/10.1038/srep21220). A geographic code does not establish a field setting. The [full citation rule](SOURCES.md#repeated-references) links 114 of the 142 source records, including these 18. The remaining distal records occupy two other citation groups. These memberships indicate overlaps in references and cannot establish independence of field crews, errors or deposits.

Each row below removes one component from the **test summary** only. The component label is the lowest evidence ID in the group and need not be a distal reading. The three columns count high misses over remaining measurements.

| Omitted component | All distal | Named distal | Narrower named beds |
|---|---:|---:|---:|
| ENG-DED-8708, including the compiler entries | 2 / 3 | 2 / 3 | 1 / 2 |
| P06-B5, the two archaeological records | 18 / 19 | 0 / 1 | 0 / 1 |
| BSC_721 | 20 / 20 | 2 / 2 | 1 / 1 |
| Any of the other ten components individually | 20 / 21 | 2 / 3 | 1 / 2 |

These are all 39 [single omissions](deletions.csv), with identical inactive cases grouped for display. The minimum remaining high count is two overall after omitting the compilation group. It is zero among named records and narrower beds after omitting the archaeological group. Each minimum is unique. Treating each row as an independent replication would hide this concentration.

The geographic prediction fails at a traceable land wall as well as at anonymous entries. The available evidence cannot tell us how often this happens across regions or whether the failure results from transport, training coverage or the kind of thickness preserved. The next discriminating test is to recover the original fold's forecast upper endpoint and check its sensitivity to the alternative Borshchevo readings and position. Other exposures at this excavation must not be counted as independent tests of the same forecast.

## Verify

Follow [the source-only replay](SOURCES.md#replay-without-forecasts) first to define `raw`. The [join](../../../../benchmarks/wrapped_angular/calibration_campanian_join.py) uses the standard library and replays both original source identities. The [chart](../../../../benchmarks/wrapped_angular/calibration_campanian_plot.py) uses Matplotlib.

~~~bash
out=comparisons/wrapped-angular-covariance/calibration/campanian
python -S -m benchmarks.wrapped_angular.calibration_campanian_join --root "$raw" --output "$out" --verify
python -m pytest -q tests/test_calibration_campanian_*.py
python -m benchmarks.wrapped_angular.calibration_campanian_plot --root "$raw" --output "$out"
~~~

For a new numerical reconstruction omit `--verify` and specify an empty output directory. The [receipt](receipt.json) records the earlier hashes and the new numerical outputs. All 142 measurement identities, 84 summary cells and 39 deletions reconciled. No tail classification changed after a $10^{-9}$ outward CDF allowance. The four suppressed aliases remained excluded. The audit relies on the earlier evaluations of the primary sources. It introduces no new field observations.
