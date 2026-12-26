# Can nearby phase readings improve the predicted sum across a gap?

**Development protocol, 18 December 2026 UTC.** Start at `04f6e74ced389ae44879fe194860935b3f516462`. Written before computing these forecasts. The director has seen this survey, earlier individual unit studies, the Pollena comparison and the Pinatubo reversal. Separate readings of geometry and field evidence are in progress. A preliminary position check confirms the paired count. These data helped set the scales below. No independent validation claim.

## Evidence and support

Target the preserved early fallout **U1 + U2** of La Soufrière, St Vincent, April 2021, in cm at one section. Also predict log(U1/U2). This is a benchmark for combining different stratigraphic resolutions. Later units, co-PDC ash and the complete April deposit are outside this target. Check the consequence of interpreting an early subtotal more broadly using the dated samples. Keep the published [source decisions](../../../data/audits/soufriere-st-vincent-2021/PROTOCOL.md). No new registered survey or volume.

| File at the starting revision | SHA-256 |
|---|---|
| [Table S1](../../../data/sources/soufriere-st-vincent-2021/constantinescu-s1.csv) | `e9afd56537d64572baaffbc77a466ef829f012cf74d1ad1bd194dc4e53d67b7c` |
| [U1](../../../data/replay/soufriere-st-vincent-2021-u1-table-s1-observations.csv) | `af169dd87ff302ed2d5b785449445986e72648ac4d8564a8cc5448e442235fa2` |
| [U2](../../../data/replay/soufriere-st-vincent-2021-u2-table-s1-observations.csv) | `8ab420a61b4602bd0c600b541b7aeebca0f125256419a6ba6e740f2355f10406` |
| [Horwell Table 1](../../../data/sources/soufriere-st-vincent-2021/horwell-table1.csv) | `dcbbf23d073071e3881b4039a5c6a07048b8973be7875cbeb4af2a3384d7b869` |
| [Frey Table S1](../../../data/sources/soufriere-st-vincent-2021/frey-s1.csv) | `4148e1fff002f2144a5e7ed4a657b795f6e1a835748771c67175f11d99735c8a` |
| [Cole Fig. 2](../../../data/sources/soufriere-st-vincent-2021/cole-figure2.jpeg) | `8c82cf26234886e03014bfef7e1d29d6754b345caef310c603960ee4d6bf9f9f` |

Use only the 58 accepted positive pairs at identical S1 IDs. U1 at 28 is conditionally corrected to 0.4 cm. Use integer metres in WGS84 UTM 20N about (696856, 1474557). Link positions at Euclidean distance ≤1,000 m and withhold each connected component, keyed by its minimum ID (3, 7, 8, 9, 10, 11, 12, 15, 17, 24, 25, 26, 28, 36, 41, 51, 58, 68, 74). Exclude training within 1,000 and then 4,000 m inclusive of **any** test member. Keep targets identical across gaps. No test-site depth or ratio enters prediction. Verify membership and perturb held values.

Inside 5 km of the vent, retain either U1 alone, U2 alone or both. Elsewhere retain the sum alone. Compare each single-unit mask to dropping the proximal observations and to using the visible unit literally as the sum. Compare all to a sum-only fit everywhere. Include two information checks with all pairs revealed and with all pairs plus the original 14 singletons beyond each exclusion distance (U1 only at 69 and U2 only at 13 other sites). A missing companion stays unknown. This last exercise changes both coverage and selection.

## Two models matched on the sum

All logs natural. At position x in km let r be radius, h = log((1+r)/6), d = x/(1+r), R the Gaussian correlation exp(−distance²/(2ℓ²)), ℓ = 3 km. Define

- μ = log(6) − 1.5h and K = 1 + 0.55² hhᵀ + 0.8² ddᵀ + 0.65² R + 0.4² I.
- Z = log(U1/U2) Gaussian with mean m = log(0.5) − h and covariance L = 0.7² + 0.95² R + 0.65² I.

A scalar in a covariance is shared intercept variance. Diagonal variation represents distinct sections, with no invented instrument error. For A(z) = log(1+exp(z)), let a = E[A(Z)], b = E[logistic(Z)] and V = A(Z) − a − b(Z−m), componentwise. Let G = Cov(V). V has zero mean and zero covariance with Z by Gaussian integration by parts.

1. **Joint log phase fields.** Let X be Gaussian with mean μ and covariance K, independent of Z. Set log sum Y = X + V. Then log U2 = X − a − b(Z−m) and log U1 = log U2 + Z. Both are Gaussian.
2. **Spatial fractions.** Let X be Gaussian with mean μ and covariance K + G, independent of Z. Set Y = X. In both models log U2 = Y − A(Z) and log U1 = log U2 + Z. The fields add exactly in cm. Both laws have E[Y] = μ, Cov(Y) = K + G and Cov(Y,Z) = 0. Higher moments may differ.

When both readings are available recover X and Z and condition each process on those pairs first. At the remaining sites compute conditional means and covariances of each observable, Y and Z. Use Gaussian quadrature and the orthonormal Hermite expansion for nonlinear terms. For the remaining single readings and totals use the best affine predictor under these moments. A sum-only fit is common to both models. With all pairs revealed use the exact conditional expectation up to univariate integration. Do not call the general predictor a posterior or treat its squared errors as calibrated intervals.

## Decisions and checks

Use mean squared error on **log sum** within group, then weight the 19 groups equally. Report site-weighted results and changes after omitting each score group. Gain means reference loss minus proposed loss. Primary question per visible unit and model is whether adding named proximal depths improves over **both** omission and literal use by at least 0.02 at both gaps and stays positive after every one-group score deletion. Compare joint to fractions under the same criterion for each information pattern. For paired proximal data also compare against using the corresponding sums. Report log-ratio loss separately. A total gain need not improve the split.

Repeat with the printed U1 at 28, without 28 (exclude that test group too), reversed ratio trend m = log(0.5) + h, and ℓ = 1.5 and 6 km, one change at a time. Qualify reversals. Do not select a kernel on these results. Use 40 quadrature nodes through degree 20 and 80 through degree 40. Require maximum forecast difference under 0.001 log units and absolute group-mean loss change under 0.001 for any unqualified decision. Check threshold crossings, exact Gaussian limits, additive identities and independent bivariate integration. If a decision changes or precision fails, retain failures and refine affected comparisons once. Preserve opposing cases. Stop before any release change.
