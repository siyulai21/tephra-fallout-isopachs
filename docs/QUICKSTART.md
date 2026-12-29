# Run a reconstruction

Install from a checkout and choose an unused output directory. For the [current section fit](methods/section-evidence.md#reproduce), run `tephra-isopachs sections mazama --output results/mazama-sections` after installation. For catalogue publication follow the [one-pass instructions](../scripts/README.md#phase-layers-and-relief). The following optional standalone commands only replay a historical survey.

```sh
python -m pip install .
tephra-isopachs methods
tephra-isopachs fit mazama --output results/mazama
tephra-isopachs volumes mazama --fit results/mazama
```

The signed survey fit is **Steered Phase Shapes**. It writes the median grid, contour geometry, buffered geographic, quadrant and distal scores and a terminal exponential estimate alongside four sensitivity calculations. The volumes command recalculates the volume alternatives from the signed fit. Open `results/mazama/README.md` for the report. The catalogue links the published outputs for each registered eruption. [Eruption catalogue](../eruptions/README.md) · [Files and interpretation](OUTPUTS.md)

Pass a CSV in place of the eruption name to use your own observations. Review the target fallout phases and any bounds before fitting. The regional field uses every accepted row. Use `--archives` to attach an audited archive inventory and evaluate its recorded locations. [Input schema](../data/README.md) · [Archive records](methods/archive-evidence.md)

## Compare the two preferred models

Use the same data and a fresh directory. **Regional Reach** is the second choice. It uses Angular Reach with gap and flank thinning. The default applies [support-dependent flank thinning](methods/steered-single-field.md). Use `--model angular-reach+regional-flanks` to run the previous primary method.

```sh
tephra-isopachs fit mazama --model angular-reach+smooth-narrow --output results/mazama-smooth
tephra-isopachs review mazama --model angular-reach+smooth-narrow --output results/review
tephra-isopachs benchmark --case mazama --model steered-phase-shapes --model angular-reach+regional-flanks --reference eruptions --output results/paired.csv
```

The review compares the candidate against the published grid at three scales. Check [how to count sharp bends](ADDING_METHOD.md#quantifying-contour-shape) and read the field conflicts in `support.json`. For the historical edition use `fit --model wrapped-angular-covariance` in a separate directory. Only that edition provides a joint posterior. Use `--resume` with an unchanged input, model and engine.
