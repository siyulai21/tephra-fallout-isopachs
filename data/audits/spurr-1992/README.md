# Crater Peak, Mount Spurr, Alaska, 1992

[Site decisions](REVIEW.md) · [Photographs and archive positions](archives/README.md) · [Reconstruction of Figure 9](june/figure9/README.md) · [Forecast plan](FORECAST-PLAN.md)

Three eruptions left different deposits on different dates. The northward June survey, eastward August survey and northeastward September survey have separate inputs, site decisions and coverage checks. Each targets the total primary airborne fallout of that episode. Locations derive from the mapped vent in the Crater Peak crater, about 3.66 km from Mount Spurr's summit.

**The principal evidence comprises 68 site constraints.** The [156 sample lines](../../sources/spurr-1992/samples.csv) in McGimsey, Neal and Riley (2001), [USGS OFR 01-370](https://doi.org/10.3133/ofr01370), represent 117 numbered stations. Sixty-six stations supply usable depths or limits. Two additional contemporary accounts extend the June survey. The [field review](REVIEW.md) sets out the reasons for each class of decision. In particular, it distinguishes repeated samples from stations, ash beds from snow horizons, and measured depths from published loadings.

| Event, local date | Stations in OFR | Additional accepted places | Accepted | Points | Intervals | Upper limits | Radius span, km |
|---|---:|---:|---:|---:|---:|---:|---:|
| 27 June | 10 | 2 | 12 | 7 | 3 | 2 | 0.66–424.10 |
| 18 August | 51 | 0 | 24 | 14 | 9 | 1 | 3.93–171.65 |
| 16–17 September | 56 | 0 | 32 | 16 | 11 | 5 | 3.34–345.12 |

The two June limits express an interpretation of delayed observations in recrystallized snow. The six later limits are explicit inequalities in the source tables. The June point count includes a rounded named-place report. The event type describes the form of the evidence used in fitting. It does not certify precision or independence.

## Evidence by eruption

| Eruption | Inputs, cm | Site review | Integrity | Supplementary checks |
|---|---|---|---|---|
| June | [Reported](../../inputs/spurr-1992-june-mcgimsey-2001-reported.csv) · [Fitting](../../inputs/spurr-1992-june-mcgimsey-2001-fitting.csv) | [Localities](june/localities.csv) · [Archive](june/archive-sites.json) | [Provenance](june/provenance.json) | [Coverage](june/coverage.csv) · [Alternative inputs](june/sensitivity.csv) |
| August | [Reported](../../inputs/spurr-1992-august-mcgimsey-2001-reported.csv) · [Fitting](../../inputs/spurr-1992-august-mcgimsey-2001-fitting.csv) | [Localities](august/localities.csv) · [Archive](august/archive-sites.json) | [Provenance](august/provenance.json) | [Coverage](august/coverage.csv) · [Alternative inputs](august/sensitivity.csv) |
| September | [Reported](../../inputs/spurr-1992-september-mcgimsey-2001-reported.csv) · [Fitting](../../inputs/spurr-1992-september-mcgimsey-2001-fitting.csv) | [Localities](september/localities.csv) · [Archive](september/archive-sites.json) | [Provenance](september/provenance.json) | [Coverage](september/coverage.csv) · [Alternative inputs](september/sensitivity.csv) |

The reported and fitting files contain the same accepted evidence in each case. The complete, unfiltered observations remain in the [source transcription](../../sources/spurr-1992/samples.csv) and [sample checks](sample-checks.csv). IDs end in the numbered station, prefixed by `J`, `A` or `S` for the event. `CP92-J-FL` and `CP92-J-MHS` are the two named June places. Join sample lines by table number, PDF page and data row. Consult the [original sources](../../sources/spurr-1992/) for full comments, headings and footnotes.

- [Field review](REVIEW.md) covers site selection, units, preservation, deposition processes, duplicate reports and published estimates.
- [Original plates and enlargements](plates/) cover all numbered sites, including unmeasured and disputed ones. [Symbols](../../sources/spurr-1992/markers.csv), [registration](plate-registration.csv), [station coordinates](station-positions.csv) and [vent](vent.json) preserve the data behind the map checks.
- [Neighbouring sites](neighbours.csv), [named places](place-checks.csv), [terrain](terrain.csv) and [seismometers](seismic-controls.csv) check alternative interpretations of locations.
- [Source search](SEARCH.md) records observations outside the tables, overlaps, unresolved attributions and priorities for further work.
- [Validation design](SPLIT-DESIGN.md) separates geographical support from numerical feasibility. The [forecast plan](FORECAST-PLAN.md) records the subsequent modeling decisions. No held-out forecasts enter these field choices.

## What the surveys can test

[Accepted sites](design/geometry.csv) occupy angular spans of only 21°, 43° and 38° respectively. Cross-track edges are weakly sampled, and many distal samples have a mass measurement but no depth. August's reported secondary maximum in mass loading extends far beyond its last usable thickness observation. No fitted isopach, model volume or successful along-track forecast on its own establishes the missing edges or tails. The published bulk and dense-rock volumes have different derivations and share evidence with this collection.

## Offline replay

Run from the repository root with the project environment active. No network connection, private file or model fit is required.

```sh
python -m benchmarks.spurr_1992 --verify
python -m benchmarks.spurr_1992_design --verify
python -m benchmarks.spurr_1992_support --verify
python -m pytest -q tests/test_spurr_1992.py
```

[The field replay](../../../benchmarks/spurr_1992.py) checks source hashes, assembles station evidence, checks geodetic transforms and regenerates every principal CSV and all alternatives in memory. The [sensitivity definitions](../../../benchmarks/spurr_1992_sensitivity.py) identify the affected evidence and whether a change concerns location, depth, grouping or inclusion. The alternative hashes describe input scenarios. No refit is implied. To write the corresponding files and the three candidate registry entries into an ignored working directory, run

```sh
python -m benchmarks.spurr_1992 --verify \
  --sensitivity-dir results/spurr-1992/sensitivity \
  --registry-out results/spurr-1992/registry.json
```

The [geographic design replay](../../../benchmarks/spurr_1992_design.py) enumerates candidate splits. [An independent implementation](../../../benchmarks/spurr_1992_support.py) checks support and interval-width effects. The [source instructions](../../sources/spurr-1992/README.md#geodetic-context-and-replay) cover optional re-extraction of PDF drawings, Bulletin excerpts and elevation data.
