# Tephra fallout reconstruction

How thick was the fallout, how far did it spread, and how much material fell? Each eruption in this catalogue has an observation table, a map of estimated ash thickness and a comparison of bulk fallout volumes. [Tambora](eruptions/tambora/README.md) remains provisional. A [site-by-site review](data/audits/tambora-1815/README.md) identifies problems with the supplied depths and coordinates.

| To explore | Start here |
|---|---|
| Compare eruptions or open a case | [Eruption catalogue](eruptions/README.md) |
| Browse the full-deposit, proximal and intermediate maps together | [Isopach atlas (PDF)](comparisons/wrapped-angular-covariance/three-scale-atlas.pdf) |
| Download site thicknesses and see which readings entered the fit | [Accepted datasets](data/inputs/README.md) |
| Compare volumes, geographic prediction and field sensitivities | [Cross-eruption results](comparisons/README.md) |
| See which volume estimates depend most on extrapolation | [Survey extent and unsampled fallout](comparisons/survey-extent.md) |
| Fit a new eruption | [Intake and publication workflow](docs/NEW_ERUPTION.md) |
| Explore the goals or suggest a correction | [Research plan](docs/research/PLAN.md) · [Contributing](CONTRIBUTING.md) |
| Continue the research | [Session brief](docs/research/SESSION.md) · [Priorities and handovers](docs/research/README.md) · [Decisions and evidence](docs/research/DECISIONS.md) |

The wrapped angular covariance model fits a single thickness field to proximal and distal observations. Its principal volume integrates the median thickness over Earth. Three additional calculations extrapolate thinning with the square root of enclosed area using multi-segment exponential, power-law and Weibull fits. Each case shows the four volumes alongside the observation coverage and geological limitations. [Model](docs/methods/wrapped-angular-covariance.md) · [Reading the maps and volumes](docs/OUTPUTS.md)

**Reading the estimates.** Each map targets the fallout phases named in its case. The geometric survey coverage, held-out field scores and numerical checks address different uncertainties. [Enco’s draw interval](eruptions/mocho-enco/README.md#volumes-and-geographic-prediction) fails a stability check and its upper tail includes physically impossible volumes.
