# What does a Chaitén “total” include?

The strongest evidence for the 69 named proximal stations is [F. Alfano's thesis](https://doi.org/10.13097/archive-ouverte/unige:18489), *Morphology and microtextures of tephra particles*, Appendix A3, pp. 82–87. The heading in Tables A3.3–6 gives cm. [Alfano et al. (2011)](https://doi.org/10.1007/s00445-010-0428-x) supplies scaled logs, descriptions and additional plotted sites. These are related products of the same fieldwork. They let us check transcription, assignments and phase coverage. Treating the map as an independent validation survey would count the field effort twice.

[All 69 stations](../proximal.csv) · [Position comparison](../polar/README.md) · [Printed cells](../../../sources/chaiten-2008/Alfano-thesis-cells.csv) · [Independent reading](../../../sources/chaiten-2008/Alfano-thesis-check.txt) · [Earlier edition](../revisions/README.md)

## Record the observations before resolving conflicts

The 69 names in Tables A3.1–2 match the names heading A3.3–6 by ID. Table order varies. Match the printed names, then join the [location map](../visual-check/A1.md), [A–M](../visual-check/A4a.md), [α](../visual-check/A4b.md), [β](../visual-check/A4c.md) and [composite map](../visual-check/A5c.md) by their own symbols. The thesis Fig. 3.5 legend and the journal Fig. 5 differ on units. We read Fig. 5 in **cm**. Named northern sums and the correspondence between Argentine estimates in mm and the plotted values after division by ten both support the journal units.

There are 520 printed cells, including 95 blank cells. Each merged cell records a **single** value for the indicated span. The log retains the rule coordinates, intervening layer names, column and printed reading, including inequality and trace marks. A second reader used the rendered table pages independently. The two readings agree on all 425 nonempty entries in station order, including 30 greater-than entries, three less-than entries and three traces. The check normalizes decimal format and `t` for trace. It verifies values and order, without independently interpreting every cell span.

Combine disjoint terms exactly once in decimal cm. The printed blank convention is a missing layer. A whole blank column alone yields no quantitative observation. A positive measured remainder with an unquantified trace or a greater-than term gives a minimum. A less-than component contributes from zero up to its stated limit and adds the corresponding uncertainty to a positive remainder. Preserve the operator in the cell list. The model uses the positive endpoints of the resulting range. For a phase cutoff, if a merged cell straddles the cutoff use the fully identified subtotal as a lower limit. There is no inferred thickness for the unseparated fraction.

| Example | Evidence | Interpretation |
|---|---|---|
| RA03 | 5.9 cm plus E <0.1 | 5.9 to <6.0 cm, despite a 7.5 cm label |
| CH72 | 5 cm plus traces in β | 5 cm minimum |
| D16 | 3.5 cm plus >2.5 in β | 6 cm minimum |
| F18 | Reconciled sum 17.5 cm plus traces in θ | 17.5 cm minimum |
| F25 | 3 cm in ο with <0.5 in β | 3 to <3.5 cm |
| F29 | 4.0 in ο and 0.1 in β | 4.1 cm, with the conspicuous upper ash tested against omission and β alone |
| F22, F23 | Whole columns blank | No quantitative section |
| F26, F30 | Whole columns blank but two explicit map labels | Retain the mapped 3.5 and 0.1 cm with omission as a check |

[The field ledger](../localities.csv) keeps original column sums as `AC-` and proposed corrections as `AR-`. Corrected rows supplement the source record. Each site enters the principal exactly once.

## Two testable corrections

### RA06, a factor of ten in B

Table A3.3 prints 3.0 cm for B. On either side A and C read 2.5 and 0.5 cm. [Journal Fig. 2d](../visual-check/A2.md) gives three local bar heights of 26.7201, 3.2290 and 5.3820 PDF points respectively. The ratios 2.5 × 3.2290 / 26.7201 and 0.5 × 3.2290 / 5.3820 predict **0.30211 and 0.29998 cm** for B. This comparison cancels the overall drawing scale. Changing 3.0 to 0.3 cm also reproduces the 13.0 cm Fig. 5c label for the A–J subtotal and the 14.6 cm Fig. 4a label for A–M. We use >18.1 cm after including the >3.5 cm N–O cap. [Local rulers and subtotals](../ra06-local-scale.csv) record the calculation.

There is evidence against perfect agreement. The journal prose gives 17 cm for the maximum A–J at RA06 and the complete drawn outline corresponds to about 15.8 cm. Neither reading recovers the literal >20.8 cm column. The decimal correction has two local rulers and two separate subtotal matches in its favour. Preserve the literal reading, the prose and the log. Test the literal B and omission.

### Northern α, a shift across station headings

Read the α row of A3.5 in table order. It starts with 2.5, 5.0 and “Traces” under F09, F10 and F11. F14 is blank. The ten **numerical** entries in this row, left to right, are exactly the sequence of values at the ten plotted assignments in journal Fig. 4b. They start at F11 and end at F14. We assign those ten values as plotted, preserve the trace in the original record and leave its reassigned station unknown. Fig. 4b alone cannot place it. We do not infer a zero or put an extra trace at an invented position.

| Station | Printed α | Assigned α | Literal total | Reconciled total | Fig. 5c |
|---|---:|---:|---:|---:|---:|
| F09 | 2.5 | — | 26.7 | 24.2 | 24.2 |
| F10 | 5.0 | — | 29.0 | 24.0 | 24.0 |
| F11 | trace | 2.5 | >21.7 | 24.2 | 24.2 |
| F42 | 3.0 | 5.0 | 20.5 | 22.5 | 22.5 |
| F12 | 3.0 | 3.0 | 26.5 | 26.5 | 26.5 |
| F13 | 4.0 | 3.0 | 18.0 | 17.0 | 17.0 |
| F19 | 4.0 | 4.0 | 19.2 | 19.2 | 19.1 |
| F18 | 2.8 | 4.0 | >16.3 | >17.5 | 17.5 |
| F17 | 2.0 | 2.8 | 16.2 | 17.0 | 17.0 |
| F16 | 1.5 | 2.0 | 14.5 to <15.0 | 15.0 to <15.5 | 17.5 |
| F15 | 1.1 | 1.5 | 17.0 | 17.4 | 17.5 |
| F14 | — | 1.1 | 11.7 | 12.8 | 12.8 |

Eight reconciled finite totals match Fig. 5c exactly. Two more agree within 0.1 cm. F18 has a trace and a matching lower endpoint. The clearest disagreement is F16, where the map has one 17.5 label for several symbols. The drawn top-to-base thickness is 15.39 cm and the formerly ambiguous ρ cell is <0.5 cm. Both support the lower range at this station. Two checks on the source assignment are the α-only literal alternative and the complete literal-table alternative.

## Subtotals, whole beds and upper ash

In the southeast, 29 of the 30 section sums are minima, many because of the cap. Fig. 5c recovers A–J at RA05, RA06 and RA07 (7.3, 13.0 and 18.0 cm) and A–M at several other sites, including RM03 and RM07–14. At RM15–20 the plotted values agree with the subtotals excluding the entire merged J–O or similar package. This also drops some early ash. RA08 is an exception. Fig. 5c gives 14.4, Fig. 4a gives 14.6, and A3.3 gives 15.5 through M plus 2.5 and >2.0 above, for >20.0 cm. Keep the larger documented section minimum. Never infer an upper ceiling from a smaller map number. RM13's text maximum of about 16 cm is consistent with the >16.3 cm section within the prose precision. Its map value, 14.3 cm, matches A–M.

In the north, some map labels are closer to complete thickness including the upper ash. At F12 the text gives 26 cm and the table and map give 26.5. At D19 the text and the table agree on 23 cm and the map gives 22. There is no single scale factor or universal cap subtraction. [The stratigraphic comparison](comparison.csv) uses the 5 cm published rulers and 79 [picked contact segments](../../../sources/chaiten-2008/Alfano-contacts.csv). The two rulers give 11.6782 and 11.6014 PDF points per cm. Whole thickness uses the top and basal contacts, distinguishable from the height of the exterior outline. The number of displayed decimal places allows reconstruction of the geometry. Actual field precision is lower.

![Comparison of drawn sections and corresponding mapped thicknesses](comparison.svg)

With a separately drawn upper package and a mapped number, all six southern examples are closer after removing the upper package. The median absolute discrepancy drops from 3.812 to 0.487 cm. All eight northern examples favour the complete drawing, with median discrepancies of 0.285 cm complete and 2.653 cm below the upper package. F04's advantage after allowing for stroke width is only 0.002 cm. Grouped packages such as I–O, J–O and λ–ν–ο cross time boundaries and are excluded from this contrast. These are descriptive, selected comparisons of the same publication. The drawing is too schematic to replace the tables. [Checksums](SHA256SUMS) preserve the log comparison.

The chronology in thesis §3.3.3 and the journal discussion links the northern layers above β with activity between 7 May 2008 and January 2009, including dome-collapse fallout. Reworking is particularly plausible in the upper southern N–O and northern ο–ρ deposits. Full columns retain these preserved layers without adding an erosion correction. The paired phase comparison keeps identical geographic support, with 61 positive early readings from A–M or α+β and the 210 Argentine stations. The latter were visited on different dates and cannot be restricted bed by bed. This comparison tests sensitivity to the Chilean layers. It cannot isolate a single eruption date or quantify reworked fractions.

[Back to the survey](../README.md) · [Reproduce the contact and cell checks](../../../sources/chaiten-2008/README.md)
