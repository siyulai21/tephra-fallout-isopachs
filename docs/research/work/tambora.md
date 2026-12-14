# Which 1815 Tambora depths represent fallout at identifiable sites?

Reviewed 2026-12-14 UTC at `0410624460a645d9ec723548c8d86e5e3dfd5b5b`.

> The modern compilation disagrees on both a core key and longitude. Another transcription of that compilation cannot resolve them. If a cruise record is unavailable, trace the bed attribution at Snellius 174 independently.

## Evidence

[Released survey](../../../eruptions/tambora/README.md) · [Page readings](../../../data/sources/tambora-1815/historical.csv) · [Source identities](../../../data/sources/tambora-1815/source-register.csv) · [Crosswalk](../../../data/audits/tambora-1815/supplied-crosswalk.csv) · [Decisions](../../../data/audits/tambora-1815/decisions.csv) · [Station evidence](../../../data/audits/tambora-1815/snellius.csv) · [Effects](../../../data/audits/tambora-1815/legacy/README.md)

The 26 original point values remain provisional. A secondary compilation explains the row order, with discrepancies in two coordinates and one non-detection. An independent station reading supports latitude 7°49.5′ S at Snellius 167. The four marine equivalents change the median-map integral by 12.62 km³ in one fixed comparison, 69% of it beyond sampling range. None of the 25 scenarios is an adopted correction. In [16 historical comparisons](../../../data/audits/tambora-1815/accounts/README.md) omitting the foot of Tambora and Batavia always lowered the integral, together by at most 1.51%. Omitting the foot alone lowered the vent median by 27–33%. The later Bima report raised the integral by about 8% compared with the compiled 10 cm. No model choice identifies the correct account.

## Next test

Resolve the identity of T84-27 and the three other modern cores against primary cruise and stratigraphic records.

Run `python -m benchmarks.verify_sources --case tambora`. Follow [Kandlbauer et al. (2013)](https://doi.org/10.1007/s00445-013-0708-3) back to the original marine collection. [Kandlbauer and Sparks (2014)](https://doi.org/10.1016/j.jvolgeores.2014.08.020), Table 1 p. 95, places T84-27 at 117.8° E. The prose says T83-27 and the supplied longitude is 118.8° E. Independently transcribe station key, vessel, date, location and datum, depth, recovery, contacts, measured bed and lithologic or chemical assignment for this core, T84-37, G6.5 and T84-42. Check for duplicate locations, incomplete bases and displaced material.

## Decision

Change the provenance only if the key and coordinate share an identifiable record. A precise position cannot establish a complete bed. Mark mixtures, reworking and uncertain source assignments separately. If access fails, test whether the 3 cm layer at Snellius 174 has independent support as 1815 fallout. Keep 175 and 179 as distinct equivalents and consider competing sources. A second alternative is to trace the text of the April–May 1815 *Java Government Gazette* nos. 166 and 169, especially Moressa and Bima, against the related ship narrative.

## Recovery

Run `python -S -m benchmarks.wrapped_angular.tambora_effects` from a clean checkout for the 25 stored profiles and their inputs. Use `python -S -m benchmarks.wrapped_angular.tambora_account_review` to check 14 additional profiles, two reused fits and all matched contrasts. No fit is needed. [Recovery details](../../../data/audits/tambora-1815/legacy/README.md#model-and-replay) and [reading instructions](../../../data/sources/tambora-1815/README.md) distinguish the public evidence from separately licensed scans. Keep a future survey revision separate from the original input, historical trials and provisional comparisons.
