# Machine precision at the first station

**Pre-outcome amendment to the [protocol](PROTOCOL.md).** The geometry and artifact checks precede any new field comparison. In six of the 31 historical packets the first training radius recomputed from the identical survey and vent lies a tiny distance inside the saved first radius. This can yield a nonzero cubic offset even where addition to a binary64 mean rounds it away. Using the archived axis alone does not resolve this. The size and sign also depend on the runtime.

| Python | pyproj / PROJ | pandas | Smaller | Equal | Larger | Largest absolute difference in km |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 3.12.14 | 3.8.0 / 9.8.1 | 3.1.1 | 6 | 25 | 0 | 2.78 × 10⁻¹³ or less, Hudson |
| 3.11.18 | 3.7.2 / 9.5.1 | 3.1.2 | 18 | 0 | 13 | 5.16 × 10⁻¹² or less, Campanian Ignimbrite |

Both used NumPy 2.4.6. The axis differences are at most 2.23 × 10⁻¹⁶. This is a reproducibility issue measured in nanometres, separate from the uncertainties of the vent, map or actual observations. These checks cannot assign the difference to a particular library. Run `python -m benchmarks.pacific_dilution_alignment --all` for the [geometry check](../../../benchmarks/pacific_dilution_alignment.py) with the original source inputs and archived axis. The first runtime is used for the study.

Keep every original conditioning surface, packet and station coordinate unchanged. Let `r_saved` be the packet's radius and `r_min` the minimum over the training set using **exactly** the same operation as the current query, `np.linalg.norm(np.asarray(xy)*[1./axis, axis], axis=1)`. Retain the rejection limit `|r_min−r_saved|>10⁻⁸ km`. For the new adjustment only, set `r₀=min(r_saved,r_min)`. This changes no independent query coordinate and can only shrink the adjustment's disk. Use this effective radius consistently for its boundary values, integration limits, centre controls and ray profiles. Record both inputs and the signed difference. The original continuation always uses the saved radius. All three offsets must be exactly zero in floating point on **every** training station, including ties. A freshly fitted held-disk experiment uses its own training data to do the identical check.

No change to the masks, predictions being compared, weight definitions, thresholds or interpretation is intended. A difference exceeding the original tolerance remains a failed unit, even if its reported thickness is uninformative. No radius rounding or snapping of nearby nodes.
