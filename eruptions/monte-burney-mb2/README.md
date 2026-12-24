# Monte Burney MB2 · southern Patagonia, Chile

[Field audit](../../data/audits/monte-burney-mb2/README.md) · [Section ledger](../../data/audits/monte-burney-mb2/ledger.csv) · [Reported CSV](../../data/inputs/monte-burney-mb2-reported.csv) · [Fitting CSV](../../data/inputs/monte-burney-mb2-fitting.csv) · [Phase observations](../../data/inputs/monte-burney-mb2-phases.csv) · [Observation atlas](observations/README.md)

## Full primary MB2 fallout

The [4,216 +93/−193 yr BP eruption](https://doi.org/10.1038/s43247-022-00358-0) left one distinguishable event bed at each of 27 sections at 24 positions. The logs do not separate eruptive pulses. Each local thickness spans the whole observed MB2 bed. Sixteen sections have evidence for both contacts, and preservation is unresolved for eleven (40.7%). There are 23 measurements, two ranges and two lower bounds. Keep the 10 cm floors in fitting and score them as exceedances when withheld.

![Monte Burney MB2 transport-trend reconstruction at three scales](results/angular-reach+transport-trend/deposit.png)

## Angular Reach with transport trend

The median thickness field integrates to **12.184 km³** of bulk ash. Integrating the pointwise quartiles gives 5.930 and 27.716 km³. No joint volume interval is available. The 296° gap between the outermost bearings contains 36.7% of the median volume. The fractions outside the survey hull (93.1%) and beyond the farthest site (52.8%) overlap.

The exponential, power-law and Weibull continuations give 9.950, 1401.055 and 7.095 km³. Compare these estimates with the 2.8 ± 0.3 km³ fitted to the historical isopachs in [Kilian et al. 2003, Figs. 6–7](https://doi.org/10.4067/S0716-02082003000100002). A broad distal continuation is poorly constrained. The discrepancy makes this a conditional reconstruction, unsuitable for a precise eruption yield.

All 27 sections lie southeast, 42–333 km away. The displayed 2 cm contour fits the observed split, enclosing all 26 records reaching 2 cm and excluding the 1 cm at San Martín. Its southern and Pacific sides lack observations. The 4 cm contour misses Otway 110/3, Río Grande, Yartou, Lynch and the marine core. At the last site the median is 3.71 cm against 8 cm in the core. The 8 cm contour misses Sky-1 and the marine core while enclosing GC-2 (4 cm) and Chandler (6 cm).

The median peaks at only 10.17 cm and falls below both reported 10 cm floors at BA1 and LMP1. The near-vent deposit may be far thicker if the undated pumice belongs to MB2. The power-law extrapolation allocates 1,397 km³ to its distal continuation and diverges on an infinite plane. It is physically implausible here. Only one of seven distal measurements falls within the transport model’s nominal central 50% predictive interval, and one lies outside the 95% interval.

Four geographic folds give mean log loss 0.909 for 23 measured sections, with 100.0% coverage of nominal 95% intervals. Losses for the two exceedance events and the two ranges are 0.293 and 0.689 respectively. The seven distal measurements give loss 1.654 and coverage 85.7%. Means weight populated folds equally. Every pair at shared coordinates stays together. All sections occupy a single quadrant, so no quadrant split leaves a training set.

[Fit and scores](results/angular-reach+transport-trend/report.json) · [Folds](results/angular-reach+transport-trend/folds.csv) · [Support](results/angular-reach+transport-trend/support.json) · [Median grid](results/angular-reach+transport-trend/median-grid.npz) · [All volume methods](results/angular-reach+transport-trend/volume-methods/volume-methods.csv)
