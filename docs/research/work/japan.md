# Which Fuji localities preserve the opening Ho-Ia layer in 1707?

Reviewed 2026-12-14 UTC at `98871f493eec1037e55cca5e7e81419dbfabe2b2`.

## Evidence

[Accepted 1707 audit](../../../data/audits/fuji-1707/README.md) · [Hōei source reinspection](https://github.com/siyulai21/tephra-fallout-isopachs/blob/75d0b28adad11356e3cff905f000d57184ca986f/data/audits/fuji-hoei-revision/EVIDENCE.md) · [Other Fuji field records](../../../data/sources/fuji-holocene/README.md)

The incumbent 69 readings target the opening fallout. The newer reinspection challenges the identity of brown beds at MK-2, MK-4 and MK-5. Pumice color and individual clast chemistry overlap between successive layers. Age control, contacts, assemblage, position and section sequence matter. The S-18, S-22 and Ōsawa inputs describe three different deposits.

## Next test

Independently adjudicate MK-1 and MK-3 against the full measured sections before changing the Ho-Ia edition.

Start with Baba et al. (2022), pp. 356–357, 372–373 and 376. Trace original labels to the mapped stations and later sections. Check for repeated exposures and selective preservation. Independently check the opening position using relief and alternative crater locations. Freeze station assignment, omission and vent contrasts before fitting.

## Decision

A probable later layer does not supply a zero for the opening layer. Retain competing readings separately if the contacts are ambiguous. Document any revision together with the previous interpretation. If the original publication cannot be reacquired, verify the released Holocene maps against the numbered source marks and investigate one cross-survey duplicate.

## Recovery

At the reinspection revision run `python -m pytest -q tests/test_pacific_hoei*.py`. The evidence branch alone does not change the accepted registry. On the reviewed base run `python -m benchmarks.pacific_fuji_plates --verify` and `python -m pytest -q tests/test_pacific_fuji*.py`. Check for newer edition decisions before starting a study.
