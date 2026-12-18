# Tephra fallout reconstruction

How thick was the fallout, how far did it spread, and how much material fell? We are building a worldwide catalogue of explosive eruptions. For each event, we recover thickness observations and apply the repository’s standard methods to reconstruct isopachs and bulk volumes independently of published contours.

We aim to map primary airfall from every phase of each eruption. The [Millennium Eruption](eruptions/b-tm/README.md) estimate combines both phases. The [1707 Fuji](eruptions/fuji-1707/README.md) estimate covers only the opening fall.

[Tambora](eruptions/tambora/README.md) remains provisional. A [site-by-site review](data/audits/tambora-1815/README.md) identifies problems with the supplied depths and coordinates.

| To explore | Start here |
|---|---|
| Compare eruptions or open a case | [Eruption catalogue](eruptions/README.md) |
| Browse the mapped footprint and two closer views of each deposit | [Isopach atlas (PDF)](comparisons/wrapped-angular-covariance/three-scale-atlas.pdf) |
| Download site thicknesses and see which readings entered the fit | [Accepted datasets](data/inputs/README.md) |
| Compare volumes, geographic prediction and field sensitivities | [Cross-eruption results](comparisons/README.md) |
| Find thin beds and see which estimates depend most on extrapolation | [Survey extent and unsampled fallout](comparisons/survey-extent.md) |
| Fit a new eruption | [Intake and publication workflow](docs/NEW_ERUPTION.md) |
| Explore the goals or suggest a correction | [Research plan](docs/research/PLAN.md) · [Contributing](CONTRIBUTING.md) |
| Continue the research | [Session brief](docs/research/SESSION.md) · [Priorities and handovers](docs/research/README.md) · [Decisions and evidence](docs/research/DECISIONS.md) |

The wrapped angular covariance model fits a single thickness field to proximal and distal observations. Its principal volume integrates the median thickness over Earth. Three additional calculations extrapolate thinning with the square root of enclosed area using multi-segment exponential, power-law and Weibull fits. Each case shows the four volumes alongside the observation coverage and geological limitations. [Model](docs/methods/wrapped-angular-covariance.md) · [Reading the maps and volumes](docs/OUTPUTS.md)

**Reading the estimates.** The widest view shows the mapped footprint. Check the [named fallout units](comparisons/phase-fields/sources/README.md) to see which phases contribute to each volume. The geometric survey coverage, held-out field scores and numerical checks address different uncertainties. [Enco’s draw interval](eruptions/mocho-enco/README.md#volumes-and-geographic-prediction) fails a stability check and its upper tail includes physically impossible volumes.
