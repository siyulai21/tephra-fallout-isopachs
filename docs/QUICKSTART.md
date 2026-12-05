# Run a reconstruction

Install from a checkout and choose an unused output directory.

```sh
python -m pip install .
tephra-isopachs methods
tephra-isopachs fit mazama --output results/mazama
tephra-isopachs volumes mazama --fit results/mazama
```

The fit command writes the posterior, maps, geographic holdouts and four volume calculations. The volumes command recalculates the volume alternatives from the signed fit. Open `results/mazama/README.md` for the report. The catalogue provides published outputs for all thirteen registered inputs. [Eruption catalogue](../eruptions/README.md) · [Files and interpretation](OUTPUTS.md)

Pass a CSV in place of the eruption name to use your own observations. Review the target fallout phases and any bounds before fitting. The same wrapped field uses every accepted row. Use `--archives` to attach an audited archive inventory and evaluate its recorded locations. [Input schema](../data/README.md) · [Archive records](methods/archive-evidence.md)
