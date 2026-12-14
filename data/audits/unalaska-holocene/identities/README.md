# Can the glass analyses identify the sampled layers?

[Source and edition](../../../sources/unalaska-holocene/README.md) · [All analytical links](spots.csv) · [Pairs requiring review](pairs.csv) · [Disputed horizons](horizons.csv) · [Checks and sensitivity](checks.json)

**Four analyses carry conflicting sample identifiers.** A further 25 pairs have exactly the same reported chemistry, even including the original total. This check identifies records that could distort a correlation before their chemistry is compared to eruption reference samples. No layer is attributed here. Preserve the original values, sample names and spreadsheet rows.

## A single letter separates two beds

In [Larsen et al. (2026)](https://doi.org/10.14509/32059), [station](../../../sources/unalaska-holocene/stations.csv) row 100 describes a peat site also known as 13MKJRS309. [Layer](../../../sources/unalaska-holocene/layers.csv) row 1399 starts the section with order increasing from the top. Row numbers here and in the tables are native worksheet numbers, including the gap at row 1398. Compare the [sample register](../../../sources/unalaska-holocene/samples.csv) with the [spot analyses](../../../sources/unalaska-holocene/epma.csv).

| Register row | Field label | Lab number | Horizon and layer thickness | Spot rows with both identifiers | Normalized SiO₂, wt% |
|---|---|---|---|---|---|
| 274 | 15mkjrs504g | AT-3634 | Layer 17, row 1415, 0.6 cm medium-fine ash | 1712–1723 | 53.31–53.89 |
| 263 | 15mkjrs504ag | AT-3627 | Layer 65, row 1463, 0–0.3 cm yellow fine sand with dark base | 1728–1756 | 61.98–69.63 |
| In conflict | 15mkjrs504g | AT-3627 | Two different horizons | 1724–1727 | 53.97–54.58 |

The four analyses are closer in silica to the first bed, yet exceed every reported point in that group. The second bed has nine points from the **same session** as the disputed four. Their 62.54–69.63 wt% range is separated from all four. This weakens an explanation based solely on a session shift. All nine come from the same named specimen. They cannot establish the composition of an entire horizon. Multiple glass populations, selection, source mixing or a transcription error remain possible. Conditions and standards for this 2016 session are missing from these workbooks. The ranges are descriptive and were examined after noticing the conflict.

Keep all four rows unresolved. Assigning them by silica and then using their compositions as independent evidence for that correlation would be circular. Seek the laboratory mount, spot log and original section labels for 2016_2, including the link between AT-3627 and the field suffix. Resolve this before adding any of the disputed spots to a reference group.

Another field string, `16MAKJV-117-03`, has 17 spot rows under AT-6026 and two under AT-6028, all in method 2022_4. Neither lab number appears in this sample register. Multiple splits or a reused name could produce this pattern. It supplies no measured depth at a new location.

## A different problem with point identity

For each pair of [electron microprobe analyses](../../../sources/unalaska-holocene/epma-dictionary.csv) compare both of the following.

1. The normalized point key uses field and lab identifiers, date, method, population, group and point. Apply the identifier rules below and ignore case and whitespace in the other key fields. The population may be blank. The key is an inspection aid. Point numbers can restart.
2. The chemical vector comprises **all** reported components from SiO₂ through Cl and the original analytical total. Compare precise decimal values. Retain absent chlorine as absent. Do not round values or substitute zeros.

Of 19 pairs with the same point key, **11 differ in chemistry**. Of 25 pairs matching on chemistry, **17 differ in point key**. The intersection contains eight pairs. In this extract all 25 chemical pairs also match component by component as original cell strings. The 50 rows are all in method 2024_2 at station 23MKJFL566. They form three consecutive repeated blocks in the same order. Rows 976–988 recur at 993–1005, 1010–1014 recur at 1025–1029, and 1030–1036 recur at 1037–1043. A repeated export is a plausible explanation. See the [complete pair list](pairs.csv) for differing fields. One example of the reverse problem is rows 214 and 215. Their full point keys agree but their silica values are 60.52 and 61.63 wt%.

The literal point key without normalization finds 18 pairs including seven chemistry matches. Rows 978 and 995 differ only in trailing space on their lab number. Dropping the population field from the normalized key instead increases the point pairs to 22. Three additional collisions involve rows 1739–1741 versus 1751–1753 under AT-3627. Point numbering alone cannot resolve the disputed analyses. The group label `1-1` and point sequence 1–8 also continue across lab numbers at 2038–2045 and 2061–2068.

### Sensitivity to counting a vector twice

Within each affected field specimen, give each distinct vector one vote by retaining its earliest numbered row. Compare its unweighted silica mean with the original row mean. This is an exploratory sensitivity check. A repeated vector could be a repeated export, a rewritten grouping, or two measurements with the same stored result. Original analytical files and a spot-to-grain crosswalk are needed to deduce the number of independent grains.

| Specimen | Layers row | All rows | Distinct vectors | All rows mean, wt% | One per vector, wt% |
|---|---|---:|---:|---:|---:|
| 23MKJFL566C | 1953 | 30 | 17 | 56.937 | 56.717 |
| 23MKJFL566D | 1952 | 24 | 19 | 58.356 | 58.803 |
| 23MKJFL566E | 1950 | 19 | 12 | 57.051 | 58.487 |

In E all seven repeated vectors were labelled p1. The apparent share of p2 rises from 5/19 to 5/12 under the sensitivity. This changes the relative influence of the two populations even though their observed compositions are unaltered. The report (p. 3) describes discarding the fraction below 63 µm, examining size fractions for glass and generally mounting the modal size fraction. These are proportions of selected analyses. Neither is a population fraction for the eruption.

The C and D layer descriptions both mention a match to Akutan 1600. Only D has that label in the unofficial guess column. C is a 7–8 cm interval immediately beneath the 3 cm D layer. The sample description in register row 422 even allows a very thin intervening soil, which would be evidence of a break in deposition. Their descriptions already incorporate analytical judgment. Do not sum them, treat them as independent locations, or count their labels as blind checks of a chemical assignment. Check contact, unit and sample identity first.

## Record linkage and coverage

Use the [offline audit](../../../../benchmarks/unalaska_lineage.py) after the source checks. All 2,288 spots are retained, including unmatched rows. The report gives 126 samples on p. 3. Counting normalized strings yields 128 field names, 127 distinct nonempty lab numbers or 130 combinations including blanks. These counts alone cannot recover the number of physical specimens.

- Exactly 1,043 records match both original strings on a register row. Remove whitespace, ignore case, and normalize the optional hyphen immediately following AT. Preserve field punctuation and all leading zeros. Now 2,047 spots match on both keys. The remaining 241 include four contradictions, 31 with only an AT match, 61 with only a field match, 102 with neither match and 43 with no AT number. Empty values never link.
- Removing field hyphens as a **separate** sensitivity reconciles 31 more rows, all associated with 24MKJFL582 A, D or E. Both variants require unique register keys. The comparison retains names such as `117-008` and `117-08` as distinct. Inspect the original sample description before combining records. One sample can span several layers.
- In [spots.csv](spots.csv) the layer numbers point to exact normalized tokens in comma-separated `stratlayer_sample` cells, by the field string or by the independently registered lab number. Empty results mean no matching token. Numbers identify worksheet rows, not layer order. A route through an unregistered field label is possible. Neither route validates a physical correlation.
- Check both ID and serial date against the [analytical conditions](../../../sources/unalaska-holocene/analytical-conditions.csv) and [standards](../../../sources/unalaska-holocene/epma-standards.csv). The method is absent for 58 and 175 spot records respectively. A further 27 and 11 have a listed method but no row matching both method and day. This checks availability in this edition. Sharing a method across days can be legitimate. A matching date by itself says nothing about instrument stability.

The report describes a unique method link to each analytical session (p. 2). All 16 date disagreements for 2023_3 in the conditions table concern AT-3627. The analyses give day 44981 and the condition row gives 45040. Standards rows 317–361 on 45040 use 2024_3 and 2024_4, despite the day falling in April 2023. Eleven 2022_1 analyses give 44862 where the conditions table has 44820. Preserve both fields as written. Do not force a link by editing a year.

## Reproduction

From the repository root, run the following offline. The first command checks the source digests and rebuilds all four outputs in memory. Add `--write` only when intentionally regenerating the audit.

~~~sh
python -S -m benchmarks.unalaska_lineage
python -m pytest -q tests/test_unalaska_lineage.py
~~~

A separate read of the ZIP using openpyxl 3.1.5 confirmed the native row conflict, 2,288 analytical entries and 25 repeated chemical pairs. The archived [source reader](../../../../benchmarks/unalaska_holocene_sources.py) reads workbook XML directly, including gaps and original numerical text. Both readings use the same upstream edition. A new database release needs its own audit, including withdrawn identifiers and reassigned rows.
