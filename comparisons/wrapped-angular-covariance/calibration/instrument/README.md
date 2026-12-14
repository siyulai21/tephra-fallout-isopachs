# A sensor that saturates at 100 cm

**A known ceiling explains much of the volume error in these artificial deposits.** Fitting a saturated reading as a lower bound reduced absolute log error in all twelve comparisons with a point at 100 cm. A better total could conceal a worse distribution of ash. Overlap at 1 cm declined in nine comparisons. The ceiling tells us how the observation was made. An exposed portion of a bed generally leaves that question open.

[Design](PLAN.md) · [Paired scores](pairs.csv) · [Numerical uncertainty](UNCERTAINTY.md) · [Replay and recovery](RECOVERY.md) · [Larger experiment](../synthetic/RESULTS.md)

## What changed?

The [original challenge](../DESIGN.md) supplied four analytic deposits of 24, 45, 21 and 50 km³. Each has three layouts of 96 stations. The same layouts and noise recur across shapes. This **development study** followed inspection of the original 252 fits, including the poor capped results. The [follow-up plan](PLAN.md) fixed the primary comparison before these twelve new fits. Use equal weight per shape and layout. Treat the comparisons as twelve fixed checks with shared inputs.

All arms retain the 0.2 cm upper limits. Only high readings differ.

| Arm | What the model receives when the complete noisy reading reaches 100 cm |
|---|---|
| `capped` | A point at 100 cm |
| `event` | The event that the reading was at least 100 cm |
| `inspected` | The original noisy reading, even above 100 cm |

Each survey has 22–31 such readings. The solver sees the event flag and threshold in the second arm, with no hidden thickness. The event refers to a measurement including scatter, so it need not bound the smooth regional field at that station. All arms use the same `local-direction` solver, prior, locations, other observations and numerical settings. Replacing points by events also changes which components can survive numerical screening. The comparison measures the performance of the implemented policies.

## Volume, intervals and location

![Estimated volume divided by truth in all twelve blocks, with opposing inner and outer errors in the diffuse deposit](figure.png)

The point estimate integrates median thickness over the Earth. Divide it by the analytic total for each survey, then average the ratios. The interval comes from integrating each coherent simulated field separately. For the interval score, add the log width to 40 times the distance of log truth outside the interval, zero distance for an inclusion. Lower loss is better.

| Quantity | Capped point | Lower bound | Uncapped |
|---|---:|---:|---:|
| Mean estimated / true volume | 0.4851 | 0.9091 | 0.8032 |
| Mean signed log ratio | −0.7688 | −0.1167 | −0.2466 |
| **Mean absolute log ratio** | **0.7688** | **0.1890** | **0.2640** |
| Overestimates out of 12 | 0 | 3 | 2 |
| Analytic total inside empirical 95% interval | 2 | 12 | 12 |
| Mean log interval score | 10.6042 | 1.4178 | 1.0585 |
| Mean signed error outside station radius / total | −0.0963 | −0.0973 | −0.0960 |
| Mean 1 cm overlap | 0.8148 | 0.7949 | 0.8059 |
| Mean 32 cm overlap | 0.6249 | 0.7056 | 0.6992 |

The primary difference in mean absolute log error was **−0.579803** for event minus capped. Individual changes ranged from −1.3464 to −0.2657. Every event interval widened and ten interval scores improved. Against uncapped readings, six absolute log errors improved and six worsened. Eleven interval scores worsened. Both approaches always included the analytic volume, so the mean score increase of 0.3594 comes entirely from width. These inclusion counts describe the chosen fields. [Conditional simulation limits](UNCERTAINTY.md) keep some individual outcomes undecided.

Overlap is the area of intersection divided by the area of union of the true and fitted median footprints. The event-minus-capped changes average −0.0183, −0.0199, −0.0043 and +0.0807 at 0.5, 1, 8 and 32 cm respectively. Those averages use two independent grid scrambles. Five individual 1 cm changes **reverse sign** between grids. At 32 cm the same eleven improve on both. Keep each grid visible and test this sensitivity at finer resolution before interpreting small changes.

## How a good total hides a missed tail

The following checks were chosen **after** seeing the fits. Draw a circle through the farthest station. This partitions the physical equal-area disk and includes unsampled gaps inside. In the diffuse case with layout 333667, the lower-bound map gives 50.516 km³ for a true 50. It puts just 2.276 of the true 23.774 km³ outside that circle. An inner excess of 22.014 offsets an outer deficit of 21.498 km³.

Let $a,b$ be the signed inner and outer errors and $V$ the true total. Compare $|a+b|/V$ with $(|a|+|b|)/V$. In that example the first loss is **1.03%** and the second **87.02%**. For any maps reproducing those regional integrals, the latter is a lower bound on the integrated absolute thickness difference divided by total volume, by the triangle inequality within each region. The calculation takes numerical map integrals as given. A finer spatial partition may expose more cancellation.

| Mean relative loss | Capped point | Lower bound | Uncapped |
|---|---:|---:|---:|
| Absolute error in total | 0.5149 | 0.1719 | 0.2151 |
| Sum of absolute errors in two regions | 0.5288 | 0.3104 | 0.2318 |

The ranking of lower-bound and uncapped fits changes with the question. It also depends on which deposits matter. Their mean absolute log error difference of −0.07504 becomes +0.02611 without the diffuse field. Keeping layouts equally weighted and the three other fields in equal proportions, the sign changes when the diffuse field receives about 6.45% of the weight. This is a sensitivity calculation. It estimates no natural frequency. Against capped points, even the least favourable single-field omission retains a mean improvement of 0.4242.

Keep the catalogue convention unchanged. An instrument with an externally verified ceiling merits a separate observation code and independent evaluation. A natural minimum requires evidence for the process that hid the remainder. The [partial-section study](../../partial-exposure/README.md) examines that separate problem.

## Evidence and checks

- [Unit records](units.csv) keep survey identities, numerical qualifications, all reported estimates, true totals and regional errors. [Paired changes](pairs.csv) subtract the named comparator from the event result. [Summaries](contrasts.csv) count signs under both denominators. All 36 fits passed. The repeated point control contributes no new case.
- [Both numerical grids](resolution.csv) and [strict counts](counts.csv) support the [uncertainty checks](UNCERTAINTY.md). Use the original [supplemental archive](instrument.zip) and [reference archive](../synthetic/local-direction.zip) for the full [replay](RECOVERY.md).
- In an expanded text export, `python -IS benchmarks/wrapped_angular/instrument_audit.py` needs only [the unit records](units.csv) and [grid table](resolution.csv). It independently reconstructs the analytic tail using integer gamma survival on the finite disk, recalculates both regional losses, omits each shape in turn and compares grid signs. The complete repository also supplies the figure, archives and numerical verification.
- The [follow-up grid study](lattice/README.md) reproduces all original classifications and checks the 1 and 32 cm contrasts over sixteen new shifted grids. Every pair retains both mean directions. Seven individual cases change sign across pairs at 1 cm.
