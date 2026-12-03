# Run a reconstruction

Install from a checkout and choose an unused output directory.

```sh
python -m pip install .
tephra-isopachs methods
tephra-isopachs fit mazama --output results/mazama
tephra-isopachs volumes mazama --fit results/mazama
```

The fit command writes the posterior, maps, geographic holdouts and four volume calculations. The volumes command recalculates the volume alternatives from the signed fit. Open `results/mazama/README.md` for the report. The catalogue provides published outputs for all thirteen registered inputs. [Eruption catalogue](../eruptions/README.md) · [Files and interpretation](OUTPUTS.md)

Pass a CSV in place of the eruption name to use your own observations. Review the source deposit and any bounds before fitting. You can supply phase-specific geometry with `--source-geometry` and audited core observations with `--archives`. [Input schema](../data/README.md) · [Source geometry](methods/wrapped-volume.md) · [Archive records](methods/archive-evidence.md)
