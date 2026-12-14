# What can be traced to a named Campanian record?

[Question and prior exposure](PLAN.md) · [Decisions by evidence ID](records.csv) · [Reconstruction](../../../../benchmarks/wrapped_angular/calibration_campanian_sources.py)

This classification describes the evidence **in the historical edition**. It does not revise the catalogue. It uses the [fitting table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/data/inputs/campanian-ignimbrite-occurrence-review-fitting.csv) and the [occurrence ledger](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/data/audits/Campanian-Ignimbrite/occurrence-review/localities.csv). The latter gives the individual sources, alternatives and reasons for accepting each record. We did not revisit each original paper. Both files are pinned by SHA-256 in the reconstruction.

## Matching reports to provenance

The fitting table has 220 unique evidence IDs. Keep all 142 measurements with an empty lower-limit flag. The 55 flagged minima, 12 upper limits and 11 intervals answer different questions. This rule only defines the population. Class assignment takes three fields from the audit table, the ID, review group and assessment basis. The source review used qualitative account and citation text, with numbers in narrative fields masked during the targeted pass. No thickness threshold, location, forecast, forecast agreement or test fold enters a class.

The ledger has 280 unique IDs. Match each target by **ID**, then verify the selected row names itself as accepted. Matching on the accepted ID alone would yield 146 rows. Keep the four additional links as aliases only.

| Suppressed ID | Represented at | Why the distinction matters |
|---|---|---|
| S2-Italia41 | T1-LGdM | The same lake appears in two tables. |
| SP16-L1 | T1-LGdM | A basal component is already included in the lake total. |
| S2-Grecia10 | OH-Co1202 | The alternative anonymous location near Ohrid does not supply a second test observation. |
| S2-EstMed21 | ENG-V10-68 | The historical audit suppresses a possible duplicate in favour of the named core. |

These are the edition's administrative links. The last two need not be physically identical locations.

## Three separate distinctions

**Traceability.** The 78 anonymous S2 entries have only the compiler assessment in the ledger. Preserve their published status. Most are described as unimodal thicknesses, but that phrase does not establish a single depositional event. S2-Libia1 has provisional identity. No setting is inferred from an anonymous geographic code. The other 64 records have identifiable sites, sections or cores. Of these, 62 carry a local assessment and two rely on a catalogue or earlier audit. None of those labels measures the amount of fallout preserved.

**Quantity.** In 60 cases the ledger reports a bed at a named locality. Calling it a bed says nothing about its internal stratigraphy or mixing. Two selected readings explicitly combine phases, T1-MONTEN at a shelter and T1-LGdM at a lake. Secondary ash above the latter bed is excluded. OH-JO2004 is a two-unit bed in a splice of two holes. P06-K14 averages excavated sections. Keep all four as named evidence but distinguish the pooled quantities. For a second, narrower description, `site_bed=1` includes the 60 bed records except AEG-KC13, whose Chios Basin attribution relies on chronology and regional stratigraphy without an independent local glass match in this audit. This leaves 59 candidates. The absence of this particular caution on other rows does not certify how each correlation was made.

**Setting.** Assign a coarse depositional or sampling context only when the named record permits it. The classes sum to 142.

| Setting | Count | Reading and limitations |
|---|---:|---|
| Unknown | 78 | All anonymous compiler entries. The missing information cannot be recovered from the table name alone. |
| Offshore | 50 | The 30 Engwell marine and 13 POS513 entries plus BSC_721, ODP-964A, KL51, ION-M25-4-12, ENG-DED-8708, AEG-KC13 and MAR03-49-N13. This describes core context, without a palaeosalinity inference. |
| Lake | 9 | The San Gregorio Magno palaeolake, Monticchio, two Ohrid, two Prespa and three Marmara records. MD01-2430, MRS-CS18 and MRS-CS27 are assigned by the reported lacustrine facies, irrespective of the modern sea. |
| Other core | 1 | TP-2005 at Tenaghi Philippon. Keep its core-specific record apart without inferring precise depositional conditions here. |
| Land | 3 | P06-K14, P06-B5 and F13-URL. Only the latter two also meet the narrower bed criterion. |
| Shelter | 1 | T1-MONTEN can trap or redistribute ash. |

The `caution` column highlights one salient issue or source handling rule per record. It is **not exhaustive**. No record receives a preservation correction.

* Deposits sampled through water may include settling, focusing, compaction, bioturbation or redistribution. A discrete marine bed with logged contacts can contain mixed material. The Black Sea reading uses the visible bed once, excluding shard tails. ION-M25-4-12 also depends on a station-notation interpretation. ENG-DED-8708 has an approximate position and a nearby, differently interpreted deposit. The truncated top at a neighbouring Edremit Bay hole does not supply another reading at MAR03-49-N13.
* For eight T1 records in the Engwell marine group the selected quantity is the original logged total. An alternative phase sum exists in Martí Table 1. It is neither an extra observation nor the selected estimate. ENG-LC21 uses transcribed contacts despite conflicting transcriptions. Neither warning changes the traceability class.
* Lakes can focus fine particles. Nearby cores at one lake may be dependent. On land, frost disturbance affects the Borshchevo context and relief affects the Urluia quarry exposure. Neither reading is a verified measure of the thickness on an undisturbed horizontal surface.

## Repeated references

For a secondary concentration diagnostic take literal HTTP or HTTPS links on `doi.org` in each **primary** reference field. The [script](../../../../benchmarks/wrapped_angular/calibration_campanian_sources.py) matches the resolver without case sensitivity, reads to white space or a vertical bar, case-folds the token and strips final periods, commas and closing parentheses. It sorts distinct tokens lexicographically. No DOI lookup, fuzzy matching, bibliographic correction, suppression of contextual references or alias citation enters.

Connect reports sharing at least one such token. Take the transitive closure on **all 142** before splitting by location, traceability or outcome. A component's label is its smallest evidence ID in Python string order. Keep reports without a token as separate singletons, including ODP-964A and ION-M25-4-12. The 13 group sizes are 114, 13, 3, 2, 2 and eight singletons. Shared references to the Martí compilation and the Engwell study connect all 78 anonymous entries to 36 named records. This broad grouping can merge different expeditions and separate related crews, and a singleton can lack a parseable DOI. Treat it only as a sensitivity to recurrent citation.

## Replay without forecasts

From the repository root, run with the standard library alone. Removing `--verify` writes a new ledger only to a fresh path.

~~~bash
raw=$(mktemp -d)
git archive 61df518fd05b28c0ea04cea0beaa04af0586c3d4 \
    data/inputs/campanian-ignimbrite-occurrence-review-fitting.csv \
    data/audits/Campanian-Ignimbrite/occurrence-review/localities.csv | tar -x -C "$raw"
python -S -m benchmarks.wrapped_angular.calibration_campanian_sources \
    --root "$raw" --output comparisons/wrapped-angular-covariance/calibration/campanian/records.csv --verify
python -m pytest -q tests/test_calibration_campanian_sources.py
~~~

The CSV uses UTF-8, LF separators and evidence-ID order. Multiple aliases or DOI tokens use a vertical bar. The source-only checks rebuild the ledger from categorical metadata, verify the two input identities on replay and test duplicate rejection, citation ties and invariance to numerical and prediction fields.
