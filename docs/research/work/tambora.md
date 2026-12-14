# Which 1815 Tambora depths represent fallout at identifiable sites?

Reviewed 2026-12-14 UTC at `98871f493eec1037e55cca5e7e81419dbfabe2b2`.

## Evidence

[Released survey](../../../eruptions/tambora/README.md) · [Supplied rows](../../../data/inputs/tambora-supplied-observations.csv)

The input has 26 fitted rows and two flagged pseudo-observations. A sequence match to [Kandlbauer and Sparks (2014), Table 1, p. 95](https://doi.org/10.1016/j.jvolgeores.2014.08.020) is a lead. The compilation mixes numerical readings, historical descriptions and marine deposits. The [legacy perturbations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/2241780ca45fcf119ec67396d12c49120d5dcbc2/data/audits/tambora-1815/legacy/PLAN.md) are a separate retrospective test. No source correction has entered the principal packet at this review.

## Next test

Reconcile Snellius station 167 against the cruise register and the original core description.

Read the station entry in [van Riel, cruise list](https://archive.org/details/1937-snellius-expedition-results-vol-i-ch-1-5), pp. 151–152, against [Neeb, sediment account](https://archive.org/details/1942-snellius-expedition-results-vol-v-part-3), pp. 89–94 and 237. Have another reader reconstruct the coordinate, recovered length, ash fraction and underlying contact. Check stations 174, 175 and 179 and the rest of the station group for omitted constraints.

## Decision

A cruise match can correct a coordinate without establishing an intact bed. A mixed length times an ash fraction is an equivalent thickness under assumptions. Keep that distinct from measured primary fallout, incomplete recovery, basin focusing and reworking. If cruise records are unavailable compare the Bima and Banjuwangi accounts in [Asiatic Journal II](https://archive.org/details/asiaticjournala01unkngoog), pp. 165–166, with later compilations. Check chronology, units and independence before adopting a range.

## Recovery

Run `sha256sum data/inputs/tambora-supplied-observations.csv` and compare with `76a07a260bdc4b6430b5c0034075a3be91f7c7f762f6d1f46d985fc9ae7883cf`. Record a row-level crosswalk including nonnumeric localities, earlier and competing positions, decision and locator before any proposed refit. Recheck the audit branch for new evidence.
