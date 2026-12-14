# Which forecast tests can sparse Alaskan surveys support?

Reviewed 2026-12-14 UTC at `5b1f02d94c63dee4c7f6940b4e0e10a841ad4c85`.

## Evidence

[Field reconstruction roster](../FIELDS.md) · [Crater Peak June, August and September](../../../data/audits/spurr-1992/README.md) · [Fixed masks and forecast rules](../../../data/audits/spurr-1992/FORECAST-PLAN.md) · [Redoubt event audit](../../../data/audits/redoubt-2009/README.md) · [Aniakchak T1 prefit protocol](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e86ccf319455058f8f9499b52595e6a2e7630ddb/data/audits/aniakchak-1931/PROTOCOL.md)

Crater Peak has 12, 24 and 32 observations. Each gap exceeds 300°. The [actual training counts in nested masks](../../../data/audits/spurr-1992/SPLIT-DESIGN.md) fail the usual validation guard. Redoubt includes repeated mass aliquots and mixtures of events. Aniakchak has 37 T1 observations comprising 24 single readings, seven ranges and six minima. The [registered geometry comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e86ccf319455058f8f9499b52595e6a2e7630ddb/data/audits/aniakchak-1931/plan.csv) identifies a change of mode when using the generic vent.

## Next test

Check the June Crater Peak outer forecasts against the 12 separate one-location masks.

Verify locations 2 and 3, snow at 9 and 10, eligible training counts and mask identities. Compare each forecast type to its actual field constraint. Report buffer, angle and distance support. If those computations are unavailable, reconstruct the Aniakchak station-to-vent rays and reproduce the change in directional support.

## Decision

Keep the separate validation targets distinct. Success within a narrow swath cannot establish an off-axis volume. At Aniakchak use the registered common-mode control before attributing a change to vent displacement. If time is limited, pursue a primary section record for Redoubt 068, 130 or 131.

## Recovery

Check `python -IS benchmarks/field_candidates.py --case spurr-1992-june`. The outer validation identity is fixed even if the input file is copied elsewhere. Check the [June, August and September editions](../field-candidates.json) separately before extending a comparison.

Run `python -m pytest -q tests/test_spurr*.py`. At the Aniakchak protocol revision run `sha256sum -c data/audits/aniakchak-1931/prefit.sha256` to verify the 57 prefit files. Read the original mapped T1 thicknesses and alternative assignments before interpreting sensitivity. Keep T2 and undivided historical ash separate.
