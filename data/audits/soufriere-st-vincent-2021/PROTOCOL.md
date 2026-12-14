# St Vincent 2021 decision record before fitting

This record concerns two separate early fallout units on St Vincent. No fitted result or posterior residual was used to select the source readings, locations or tests. The comparisons below are sensitivity analyses of an already inspected survey. They cannot establish prospective skill. Keep these source decisions fixed when inspecting any fits, and treat a new source edition as a separate investigation.

[U1 candidates](u1/localities.csv) · [U2 candidates](u2/localities.csv) · [U1 alternate inputs](u1/scenarios.json) · [U2 alternate inputs](u2/scenarios.json) · [Machine replay](../../../benchmarks/st_vincent_scenarios.py)

## Target and field support

- U1 is basal lapilli-rich primary fallout assigned to the 9–10 April 2021 initial sequence. U2 is the overlying ash-rich primary fallout assigned to the 10 April sequence starting at about 09:35 UTC. Correlation by sampled bed takes precedence over a hard clock cutoff. Do not assign each distal airborne or surface report to the unit active at the instant of observation.
- Measure each as local bulk thickness in cm of the assigned unit in the field. The target is primary fallout, using the preserved unit as proxy. Burial by later units can protect an early bed. Erosion, water, fine ash infiltration, compaction, surface type and missed contacts can alter it. There is no site-specific correction for these effects. Never add younger units, pyroclastic density-current deposits, lahars or a second aliquot of a unit. The cases share geography and source work. They are dependent observations of one eruption.
- Use the PEST vent from the public inversion inputs, 696856 E and 1474557 N in WGS84 UTM 20N. This lies in the explosive crater region conditional on the terrain registration. The two post-explosion radar alternatives test sensitivity to the origin, which can represent direction differently at close stations. Do not use the effusive dome, crater rim or volcano cartoon as the point source.
- No negative constraint follows from omitted islands, contour limits, synthetic zero loads, satellite or METAR silence, or inability to identify one layer. Table S1 has unexplained zeros, positive depths, and separate Barbados mass-only entries. It gives no local search or retention threshold. Preserve printed zeros at their actual locations for inspection. Keep additional unresolved marks and reports separate from these zeros.
- Use a single observation at each accepted position. Reported or inferred loadings do not provide repeated measurements. The sole departure from the numerical S1 depths is U1 at 28. A conditional map reading is explicitly tagged in that input.

## Locked editions

| Unit | Candidate ledger | Positive depths in S1 | In fitting | Archive probes | Input SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| U1 | 84 | 64 | 59 | 21 | `af169dd87ff302ed2d5b785449445986e72648ac4d8564a8cc5448e442235fa2` |
| U2 | 83 | 76 | 71 | 8 | `8ab420a61b4602bd0c600b541b7aeebca0f125256419a6ba6e740f2355f10406` |

Each ledger contains the 79 printed positions. In each case four possible grain repeats are linked to their accepted neighbour and excluded from the separate archive probes. At 73 the printed location remains an archive probe regardless of the alternative map hypotheses. The additional unfitted records are the western inland mark, Ratho Mill, the ambiguous western cluster and the early Rabacca sample. U1 also documents the Argyle activation report at an approximate airport location.

U1 spans 1.004–11.381 km, U2 spans 1.123–14.946 km. From the fixed origin both have **no accepted station across a 115.18° arc**, clockwise from 263.59° to 18.77°. Each has one due-south sector station and none in the northwest sector. Use the [U1](u1/radial-support.csv) and [U2](u2/radial-support.csv) distance-by-bearing counts alongside any reconstructed area or volume. Both abundance and absence of measurements are strongly conditioned on island shape, accessibility, recognition of an early unit and preservation. The furthest out-of-sample extrapolation in the principal editions includes the entire medial-to-distal gap to Barbados.

## Decision tests

Change only the fields specified, even if an alternative improves a later fit. The JSON inventories give the exact station lists, counts, bearings and CSV digests. A number alone refers to the sample number in Constantinescu et al. Table S1.

| Concern | Principal | Alternative input or inputs |
| --- | --- | --- |
| U1 at 28 | 0.4 cm. Separate 4 mm inland label in Cole Fig. 10a. A reported 4 cm would exceed the 20 mm Fig. 10e total before any other layer. | `28-as-printed` restores 4 cm. `28-omit` removes the datum. |
| U1 at 29 | 0.4 cm in S1. Ambiguous 5 mm near town text. | `29-map` assigns 0.5 cm. |
| U2 at 48 | 4 cm in S1. Several labels in the same cluster. | `48-map` assigns 3.5 cm. |
| U2 at 71–77 | Preserve S1 and PEST measured loadings at the reported bulk density. | `71-77-csv` takes the alternative inversion CSVs literally at the same density. All retained values in the group divided by ten. |
| Close opposing assignments | Follow Table S1. The paired Fig. 10 labels may be displaced. | `swap-7-27` in U2, `swap-11-16` and `swap-23-24` separately in both. At U1 23–24 move the single positive and leave the zero unfitted. |
| 73 | Omit. No verified field mark at the stated position. | `73-print` restores the coordinate. `73-c2-xn` and `73-c2-xs` each restore one observation at one alternative rounded Fig. 2 location. |
| Grain-site repeats | Retain 36, 37, 40, 41 and link 43, 44, 46, 47. | `repeat` admits all four starred positions separately at their own S1 values. |
| Western shore | Keep 4 and 76 flagged and unshifted. | `coast` removes both. |
| Surface and rain | Keep the published depths at overlapping Horwell localities. | `surfaces` omits 3 and any accepted rows at 20 and 32. |
| Late work, near-vent ambiguity | Use the full examined survey. | `outer` restricts to geodesic distances ≥4 km from PEST. This is a location contrast. Some accepted outer points could still be late, and the cited distances refer variously to vent, crater and rim. |
| Crater geometry | PEST centre. | `radar-3` and `radar-7` replace the origin with each rounded terrain match while keeping all field coordinates. |
| U2 at 78–79 | Preserve loading without conversion. | Four hypotheses below. |

The [Barbados audit](BARBADOS.md) addresses both temporal assignment and the conversion of loading. For each reported loading `M` in kg/m², a fraction `f` of the catch assigned to U2, retained share `r` of the cumulative U2 deposit and bulk density `ρ` in kg/m³, the **hypothetical** thickness in cm is `100 f M / (r ρ)`. Keep both printed locations, including the disputed coastal position. The assumed density and retained fractions have no local calibration.

| Input | Sites | f | r | Density | Thicknesses in cm |
| --- | --- | ---: | ---: | ---: | --- |
| `distal-78` | 78 only | 1 | 1 | 1,500 | 0.000467 |
| `distal-both` | 78 and 79 | 1 | 1 | 1,500 | 0.000467 and 0.0014 |
| `distal-density` | 78 and 79 | 1 | 1 | 750 | 0.000933 and 0.0028 |
| `distal-mixed` | 78 and 79 | 0.5 | 1 | 1,500 | 0.000233 and 0.0007 |

The twofold perturbations are deliberate stress tests. They are neither bounds nor probability statements. Halving density gives exactly the same inferred thickness as halving recovery at fixed density. The two cannot be distinguished from the loading alone. In particular a later, partly mixed or delayed ash catch can be dry without being a complete U2 inventory.

## Evaluation

Use the same release engine, point-site observation treatment, priors and continuation policy for each case and its alternatives. Resolve the *effective* spatial protocol for each design before checking the packet. Preserve failed checks, including a failed principal if encountered. No parameter tuning on these contrasts. For any fitted comparison report the whole-Earth integral of the posterior median thickness field, diagnostics and fixed-location median predictions. Distinguish these from a distribution for volume and from land-only accumulation. Include each of the 27 fixed S1 positions listed under `field_probes` in the manifests, including the printed 73 and both Barbados positions, whether fitted or held out. Use the original physical positions for probe evaluation even when the origin changes.

A separate whole-sequence investigation will consider traceable totals, including the timing and preservation of U3 through U7. Neither a missing layer nor the absence of a recognisable late layer in an early profile can be treated as a zero contribution by default. An exploratory whole-event result does not replace these designated unit targets.

```sh
python -m benchmarks.st_vincent_airfall
python -m benchmarks.st_vincent_scenarios --export results/st-vincent-scenarios
```

The first command verifies input bytes, evidence packets and effective observation counts. The second checks all alternative digests, parses each with the common observation reader and exports the exact tables without fitting. Add `--write` to regenerate the respective audit files.
