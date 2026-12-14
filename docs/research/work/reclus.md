# Which Reclus R1 reports can constrain primary thickness?

Reviewed 2026-12-14 UTC at `4eb934adae6c197b47dd04b7cc0920c1c18bb520`.

> A plausible correlation does not identify a core. Check a depth-specific sample and contact order. If the logs are missing, test how much a documented alternate chronology could change the correlation.

## Evidence

[Laboratory records and site counts](../../../data/audits/andes-boom/README.md) · [Eleven named records](../../../data/audits/reclus-r1/stern/README.md) · [Sediment basins](../../../data/audits/reclus-r1/stern/BASINS.md) · [Del Carlo sections](../../../data/audits/reclus-r1/del-carlo/README.md) · [River names](../../../data/audits/reclus-r1/rivers/README.md)

Begin with the three open land records in the Stern audit. Keep the sediment cores, a poorly located bog and three shelters separate. At Río Tres Brazos the printed positions are within 365 m of the named river in two modern datasets. A later compilation puts them at least 9.5 km away. Place names do not establish an outcrop identity. [Dated contacts](../../../data/audits/reclus-r1/ages/CONTACTS.md) and [order checks](../../../data/audits/reclus-r1/ages/README.md) challenge a single age across the records. The [two shelter bone assays](../../../data/audits/reclus-r1/herraduras/README.md) differ by 1,445 radiocarbon years. Neither has a secure ordering relative to fallout.

The [map and graph](../../../data/audits/reclus-r1/area/README.md) disagree by factors of 2.4–4.1 in area. [Filling the complete mapped polygons to their labels](../../../data/audits/reclus-r1/volume-check/README.md) gives 4.972 or 5.015 km³ depending on the trace. That calculation tests the drawing. Do not use it as a calibration target for field measurements.

## Next test

Identify the exact cores and horizons behind the modern and historical Benítez readings.

Use the [23 cm lacustrine bed review](../../../data/audits/reclus-r1/benitez/README.md) and [source ledger](../../../data/sources/reclus-r1/benitez/README.md). Trace PS0302, PS0403 and the modern hole identifiers to original logs, surveyed positions, dated material and a shard analysis tied to a specific depth. Test the lower and upper correlations separately. Seek an independently measured reversal or a distinctly different composition. Do not count an inherited age as a new observation.

## Decision

A demonstrated difference in depth, composition or contact order can separate horizons. A shared place name, plausible age or the same thickness cannot establish equivalence. Keep the candidate core beds separate while that remains unresolved. If the original logs are inaccessible, test the placements of the land sections against primary field sketches or reconstruct the contact ordering under another justified dating assumption. Preserve the rejected alternatives. The [intake workflow](../../NEW_ERUPTION.md) governs any new catalogue case.

## Recovery

With a bare checkout run `python -IS benchmarks/andes_reclus_drawing.py --exact` for six rational area contributions. A quick independent check is to sum the three fractions per trace and test whether the 5 km³ comparison survives a change of trace. With dependencies run `python -m pytest -q tests/test_andes_reclus_*.py tests/test_andes_boom.py`. Read the linked article editions and map-control tables before redigitizing. No released field fit is pending recovery from this study.
