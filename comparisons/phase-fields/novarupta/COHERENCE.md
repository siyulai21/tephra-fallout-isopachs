# Can these predictors come from one conditional deposit?

Post hoc method diagnostic. We have seen the main and sector scores at `5b75afa0e6b7754fa3d7c6ae84dcc930a1ba94ab`. This is a check on interpretation without further model selection.

Exact conditional means of the log thicknesses must satisfy

$$
\log\left(\exp m_W+\exp m_E+\exp m_H\right) \le m_T
$$

by conditional Jensen for log-sum-exp. Here $m$ denotes a conditional expectation of a **log**, with a common information set across targets. Each realization sums exactly in cm. Geometric means need not sum exactly. A reversed inequality is incompatible with that joint interpretation. Affine projections minimize prior squared error in a restricted class and might reverse it.

Keep the same settings, couplings, data and folds as the original [design](PLAN.md). Check the Layers predictor in two cases.

1. Predict the total and all three components simultaneously at each withheld location, including the gap. Count S70 once per comparison. The second occurrence of S5–8 tests a different exclusion.
2. Use the full training set. Check at each of the 13 isolated stations, using any observed layer exactly. In the distinct setting two such stations contribute no data. Report separately if the total falls below even the sum of observed layers.

Record log of sum of predicted component depths minus predicted log total. Classify a reversal only above 0.001 log and check all classifications and magnitudes with both original quadratures. Preserve marginal scores. Do not adjust projections retrospectively. Even no observed reversals would leave a general counterexample to seek. No claim about conditional distributions, areas or volume follows from passing this check.
