# Which Reclus R1 reports can constrain primary thickness?

Reviewed 2026-12-15 UTC at `111106d0bc3ba4a0577fd86c62d65c49a9c8124e`.

> A plausible correlation does not identify a core. Check a depth-specific sample and contact order. If the logs are missing, test how much a documented alternate chronology could change the correlation.

## Evidence

[Laboratory records and site counts](../../../data/audits/andes-boom/README.md) · [Eleven named records](../../../data/audits/reclus-r1/stern/README.md) · [Sediment basins](../../../data/audits/reclus-r1/stern/BASINS.md) · [Del Carlo sections](../../../data/audits/reclus-r1/del-carlo/README.md) · [River names](../../../data/audits/reclus-r1/rivers/README.md)

Begin with the three open land records in the Stern audit. Keep the sediment cores, a poorly located bog and three shelters separate. At Río Tres Brazos the printed positions are within 365 m of the named river in two modern datasets. A later compilation puts them at least 9.5 km away. Place names do not establish an outcrop identity. [Dated contacts](../../../data/audits/reclus-r1/ages/CONTACTS.md) and [order checks](../../../data/audits/reclus-r1/ages/README.md) challenge a single age across the records. The [two shelter bone assays](../../../data/audits/reclus-r1/herraduras/README.md) differ by 1,445 radiocarbon years. Neither has a secure ordering relative to fallout.

The [map and graph](../../../data/audits/reclus-r1/area/README.md) disagree by factors of 2.4–4.1 in area. [Filling the complete mapped polygons to their labels](../../../data/audits/reclus-r1/volume-check/README.md) gives 4.972 or 5.015 km³ depending on the trace. That calculation tests the drawing. Do not use it as a calibration target for field measurements.

The [R1 source records](../../../data/sources/reclus-r1/), [R1 calculations](../../../data/audits/reclus-r1/) and [BOOM screening tables](../../../data/audits/andes-boom/) are part of this check. In particular, verify the positions of Beta-470869 and Beta-470870 around the inherited entry in [M21 Table 1](../../../data/sources/reclus-r1/benitez/M21-T1.csv) before comparing the [S11 dated contacts](../../../data/sources/reclus-r1/age-contacts.csv). Retain both the table and prose uncertainties for the same underlying peat. Check the code for [core depths](../../../benchmarks/andes_reclus_benitez_core.py), [site positions](../../../benchmarks/andes_reclus_benitez.py), [assay identities](../../../benchmarks/andes_reclus_contacts.py), [age limits](../../../benchmarks/andes_reclus_ages.py) and [polygon volumes](../../../benchmarks/andes_reclus_drawing.py) when those comparisons change.

## Next test

Identify the exact cores and horizons behind the modern and historical Benítez readings.

Use the [23 cm lacustrine bed review](../../../data/audits/reclus-r1/benitez/README.md) and [source ledger](../../../data/sources/reclus-r1/benitez/README.md). Trace PS0302, PS0403 and the modern hole identifiers to original logs, surveyed positions, dated material and a shard analysis tied to a specific depth. Test the lower and upper correlations separately. Seek an independently measured reversal or a distinctly different composition. Do not count an inherited age as a new observation.

## Decision

A demonstrated difference in depth, composition or contact order can separate horizons. A shared place name, plausible age or the same thickness cannot establish equivalence. Keep the candidate core beds separate while that remains unresolved. If the original logs are inaccessible, test the placements of the land sections against primary field sketches or reconstruct the contact ordering under another justified dating assumption. Preserve the rejected alternatives. The [intake workflow](../../NEW_ERUPTION.md) governs any new catalogue case.

## Recovery

The 14 December scientific review at `4eb934adae6c197b47dd04b7cc0920c1c18bb520` predates this handover. The 15 December check found the ten original evidence files, underlying records and case programs unchanged. The added links above let `--changes` also flag edits to the tables and the calculations named above. The core identification remains open.

Seven designs previously listed under the Andes now have local study pages. Before repeating a measurement, read the original question for [Stern locations](../../../data/sources/reclus-r1/S11-CHECK.md), [basin identities](../../../data/sources/reclus-r1/S11-BASINS.md), [Del Carlo sections](../../../data/sources/reclus-r1/D18-CHECK.md), [contact ages](../../../data/sources/reclus-r1/AGE-CHECK.md), [Dos Herraduras](../../../data/sources/reclus-r1/DH-CHECK.md), [Benítez](../../../data/sources/reclus-r1/BENITEZ-CHECK.md) or [enclosed areas](../../../data/audits/reclus-r1/area/PLAN.md). The linked audits above give the outcomes and limitations.

With a bare checkout run `python -IS benchmarks/andes_reclus_drawing.py --exact` for six rational area contributions. A quick independent check is to sum the three fractions per trace and test whether the 5 km³ comparison survives a change of trace. With dependencies run `python -m pytest -q tests/test_andes_reclus_*.py tests/test_andes_boom.py`. Read the linked article editions and map-control tables before redigitizing. No released field fit is pending recovery from this study.
