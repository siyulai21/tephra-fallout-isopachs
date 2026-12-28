# Tephra fallout reconstruction

How thick was the fallout, how far did it spread, and how much material fell? This repository builds a worldwide, primary-source catalogue of explosive volcanic eruptions, recovering field thickness observations and reconstructing isopachs and bulk fallout volumes independently of published contours.

Explore all eruptions in the **[interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/)** (whole-deposit and multiphase reconstructions, clickable field sections, arbitrary-point thickness queries, and CSV downloads).

| To explore | Start here |
|---|---|
| Interactive map, isopachs, volumes & per-eruption CSVs | [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/) · [Eruption catalogue](eruptions/README.md) |
| All accepted field observations in one table | [Master CSV](data/all-observations.csv) · [Field definitions](data/README.md#combined-observation-table) · [Citation](CITATION.cff) |
| Per-eruption input tables & phase registers | [Accepted datasets](data/inputs/README.md) |
| Reconstruction methods & observation rules | [Whole-deposit SPS](docs/methods/section-evidence.md) · [Joint phases](docs/methods/joint-sps.md) · [Minima & bounds](docs/methods/reported-minimum-fitting.md) · [Reading outputs](docs/OUTPUTS.md) |
| Cross-eruption volumes & prediction scores | [Comparisons](comparisons/README.md) |
| Add an eruption or contribute | [New eruption workflow](docs/NEW_ERUPTION.md) · [Contributing](CONTRIBUTING.md) |
| Research governance & session handovers | [Research plan](docs/research/PLAN.md) · [Session brief](docs/research/SESSION.md) · [Decisions](docs/research/DECISIONS.md) |

## Quick start

Requires Python 3.10+. See the [reconstruction guide](docs/QUICKSTART.md) for full details.

```sh
git clone --depth 1 https://github.com/siyulai21/tephra-fallout-isopachs.git
cd tephra-fallout-isopachs
python -m pip install .
tephra-isopachs methods
tephra-isopachs sections mazama --output results/mazama
```

## Offline relief grids & historical archives

Regional elevation grids load on demand (`python -m scripts.release_artifacts --relief`; see [scripts/README.md](scripts/README.md)). Retired models and historical replay archives are documented in [docs/methods/model-retirement.md](docs/methods/model-retirement.md).

### Restore the published files

Run `python scripts/release_artifacts.py` to retrieve the [three-scale atlas](https://github.com/siyulai21/tephra-fallout-isopachs/releases/download/atlas-sakurajima-p17/three-scale-atlas.pdf) and archived posterior files. See the [historical replay instructions](docs/methods/model-retirement.md#reproduce-or-retrieve-an-older-result) for earlier editions.
