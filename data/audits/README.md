# Source audits and selection decisions

[Data guide](../README.md) · [Accepted CSVs](../eruptions/README.md) · [Reports](../../eruptions/README.md)

When a survey appears to publish its site data only on a map, document the search for the original tables before extracting values or coordinates. The audit protocol covers registration, bounds, duplicate surveys, numbered maps, visual review and reproducible fitting decisions. [Map digitization audit](../../docs/methods/map-digitization.md)

- The Mazama principal input includes 300 localities and 29 fitted intervals. The audit identifies the disposition of all 71 Buckland primary records and links each reported range to its field evidence. [Mazama principal audit](Mazama/principal-ranges/README.md)
- [Pinatubo 1991, Layer C](Pinatubo-1991/reaudit/README.md) links 235 accepted sites and 151 marine archive queries to field descriptions, source plates and original station records.
- [Sakurajima Satsuma (P14)](Sakurajima-Satsuma/README.md) traces 57 accepted observations to field descriptions, native workbooks and a marine core, with measurement coverage by distance and bearing.
- [Ilopango total TBJ airfall](Ilopango-TBJ/field-logs/README.md) reconciles the two Steen-McIntyre field reports, the modern unit workbook and the mapped fallout records at 168 fitted localities.
- [Ilopango TBJ Unit G, earlier edition](Ilopango-TBJ/reaudit/README.md) reconciles 116 accepted localities with the original workbook, field survey maps, lake and marine cores, and excavated sections.
- [B-Tm](B-Tm/README.md) combines two phases of 946 CE fallout in a 150-locality principal dataset. The field audit traces the Sun and Miyamoto sections, both compiler tables, peatland and marine archives, and earlier exclusions. The earlier 71-locality release includes the three calibrated cryptotephra bounds.
- [Minoan](Minoan/README.md): the complete published table, combined-fallout arithmetic, incomplete-core bounds and conflicting-row sensitivities.
- [YTT](YTT/README.md): all 88 reviewed source records, the principal 46-record selection, separate sensitivity inputs and [selection history](YTT/history/README.md).
- [Aso-4](Aso-4/README.md): Table S2 lineage, two cruise-coordinate corrections, source-qualified bounds, unresolved primary-source conflicts and marine transport limitations.

The original eruption CSVs retain supplied flags. Aso-4 and B-Tm now have separately named reviewed inputs. Mazama uses its source-qualified selection; Tambora retains its supplied flags. An audit records evidence and unresolved qualifications. It does not imply that modeling removes preservation or measurement uncertainty.

Source locations reflect their acquisition history: the supplied YTT workbook remains with its audit, while the downloaded Minoan workbook is under [sources/](../sources/README.md). Accepted model inputs are listed separately in [eruptions/](../eruptions/README.md).

The [Bunmei and An-ei audit](Sakurajima-historical/README.md) reconciles historical Sakurajima field stations, excavation records, logged outcrops, a marine core and documentary observations.

The [Laacher See review](Laacher-See/second-review/README.md) traces 649 records to 149 accepted observations. The [Campanian Ignimbrite review](Campanian-Ignimbrite/second-review/README.md) reconciles 236 records and accepts 194 observations, including a measured Black Sea bed. Both regional models and the wrapped angular covariance field have been refitted. Geographic holdouts for the directional, spherical-mixture and nested families use these same observations. [Matched study](../../comparisons/wrapped-angular-covariance/crosswind/README.md)
