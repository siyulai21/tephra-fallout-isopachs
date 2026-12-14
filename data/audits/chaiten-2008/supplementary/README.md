# Alternative Chaitén survey with the two recovered β amounts

[330 reported observations](beta-reported.csv) · [330 fitting rows](beta-fitting.csv) · [Candidate ledger](candidates.csv) · [Comparison identities](alternatives.csv) · [Survey retained for publication](../README.md)

Two locations in [Alfano et al. (2016)](https://doi.org/10.1007/s00445-016-1040-5) have quantitative evidence beyond the original thickness register. The reported composite preserves observations on different survey dates. The [load inversion](../loads/README.md) identifies **1.0 cm at F23** and **17.0 cm at F43**, conditional on the grain distributions, component labels and common conversion used for β. The paper assigns β to the climactic 6 May plume and identifies its 22 proximal samples as collected in January 2009. The synthetic distal points discussed on manuscript lines 688–704 cannot explain either proximal record.

## What would these values measure?

The two new values reproduce the arithmetic of a published study. They can support minima on the composite if the loads refer to the named station, the inferred amount represents a retained primary airfall component and the mass-to-thickness calculation is transferable. At F23 the authors discuss an unusual fine population and consider multiple transport processes. The [coordinate and metadata conflicts](../loads/README.md#geography-and-conditional-status) affect both candidates. The two reconstructions remain conditional. The principal archive retains the original occurrence records AC-F23 and AS-F43. No mass load is itself entered as thickness.

The nearest separately tabulated sections show why the qualifier matters.

| Recovered candidate | Next direct section | Distance from tabulated position | β at next section | Composite at next section |
|---|---|---:|---:|---:|
| F23, 1.0 cm | F24 | 935 m | 0.7 cm | 6.1 cm |
| F43, 17.0 cm | F09 | 355 m | 17.0 cm | 24.2 cm |

The [station comparison](../proximal.csv) shows additional layers at both neighbours. Even an accurately recovered β thickness could be much less than the full deposit. There is no basis for transferring a neighbour's ratio or overlying layers. The [reported-minimum convention](../../../../docs/methods/reported-minimum-fitting.md) fits a positive lower limit at its endpoint. Here that can pull the composite down even when its prediction already exceeds the inferred component. A change in the field integral under this convention cannot by itself identify a missing thickness.

## Prespecified contrasts

The [candidate ledger](candidates.csv) names each position and its reference, including the closest accepted centre and its thickness. All β coordinates are transformed from WGS84 UTM zone 18S. The two map alternatives for F43 use separate fits to 19 other stations. Each [registered position](../loads/positions.csv) represents an alternative location of the same sampling site.

| Survey | Change from the 328-site survey |
|---|---|
| `beta-direct` | Append the two β components as minima at the workbook coordinates, matching the thesis at F23 and SM1.A at F43. Keep all original 328 records in order. |
| `beta-F43-load-map` | Add both. Move only F43 to the registered Fig. 6d centre. |
| `beta-F23-paper` | Add both. Move only F23 to the SM1.A location. |
| `beta-F43-name-map` | Add both. Move only F43 to the registered Fig. 1b centre. |
| `beta-F23-only`, `beta-F43-only` | Add just the named workbook point. |
| `forest-extra` | A separate [vegetation-study challenge](../forest/README.md). Add VR1 as a broad 1–10 mm range at the map position under the specified assumptions. |
| `forest-instead` | Substitute that range at VR1 for TF01 and TF02 together. |

The comparison table gives the exact input hash of each experiment. The two archived comparison locations appear at the same coordinates as the additional β minima in the direct alternative. They must never be counted as additional observations on top of those minima.

## Field comparison

[Read the results and historical replay instructions](SENSITIVITY.md). These contrasts use the archived 328 observations before Chumildén and Lago Teo. The 330 rows in the β alternative add two inferred components and identify a different survey.

## Reproduce

From the repository root use the project interpreter. The first command regenerates just the inputs, checks both underlying studies and compares all stored bytes. Omitting `--verify` writes the inputs. [Checksums](SHA256SUMS) cover both CSVs, the candidate ledger and the comparison identities.

```sh
python -m benchmarks.andes_chaiten_supplementary --verify
python -m pytest -q tests/test_andes_chaiten_supplementary.py
```

For a field comparison, use the [pinned replay environment](SENSITIVITY.md#reproduce) with the same implementation and accelerated numerical backend that produced the signed 328-observation packet. Supply its directory, including `artifacts.json` and the fitted posterior. Cached results require matching survey, implementation, scorer and probe positions. The principal row additionally checks the signed packet. The other rows refit all sites, integrate the three pointwise quartiles over Earth and inspect the local quartiles at the same ten positions. Neither maps nor cross-validation folds nor coherent volume draws are regenerated for the alternatives.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -P -m benchmarks.andes_chaiten_supplementary --fields \
  --principal comparisons/wrapped-angular-covariance/chaiten-west/before \
  --output results/andes/chaiten-supplementary.csv
python -P -m benchmarks.andes_chaiten_supplementary --fields --verify \
  --output results/andes/chaiten-supplementary.csv
```
