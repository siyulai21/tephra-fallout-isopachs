# Does the event definition move predictions at the surveyed sites?

17 December 2026 UTC. Development extension after the section and directional results at `d1cdfdc87ec46ba255c325fbbad9b73759ac9725`. Freeze before running the comparisons. The director has seen those results, the 2020 and 2024 labels, the earlier published fit and its diagnostics. The original scope excludes a new principal fit, inferred map or integral. Here ask whether a conservative change at one section and a systematic change at many sections have materially different effects on the existing observation network.

## Six cases

Start with the 304 reported rows and paired fitting table in [inputs.sha256](inputs.sha256). Preserve every other row unchanged. Apply the same lower-only fitting policy in each case. Use one number per section, never append a new station.

1. **base** reproduces the current inputs, including 44 cm at B2020-046.
2. **cap** includes the 7.6 cm directly labelled above those 44 cm at that wall in Buckland et al. (2020) Fig. 3a, assuming all of this layer is in-place climactic ash. Use 51.6 cm once, excluding mixed soil above and lower pumice below. The identity and primary interpretation are being checked separately.
3. **omit** drops this one wall.
4. **half** uses 25.8 cm there, a deliberately weak bound if up to twofold thickening is possible. This factor is a stress assumption.
5. **plain** changes only the 78 directly retained Appendix pairs with plain measurements to minima of U + L, assuming these beds both count and neither is thickened.
6. **pairs** extends that change to the other 19 direct pairs using the preserved minima. No imputation of ashes.

The last two are perturbations of a subset, deliberately holding distal interpretations and other incomplete observations fixed. They cannot give a defensible wider-event reconstruction. No direction labels enter the likelihood. The purer inclusion decision at one wall and the more speculative change across many walls need separate answers.

## Comparisons and safeguards

Use the current wrapped angular field, default geometry check, all training rows, accelerated backend and unchanged integration budget within the regional fit. Require crosswind-polar as in the archived field. Model engine SHA-256 `b8386d0b16fff5a6691693b8c6bed21c1d54f09f32267de7d75e75a8035dc722`. Compare the fresh baseline to the signed reference posterior `4cb441f5ecd578d95d557d0ef683f4c8ef45e8fb33db0c68532d131e72a58723` at all 304 positions. A maximum relative median difference above 1% precludes identifying the fresh comparison with the release. Report the discrepancy. Require the usual screening, conditioning, effective sample size and evidence checks. Keep failures explicit. No retuning.

For each case query median primary thickness in cm at all 304 original positions including any omitted wall. Compare signed percent changes from the fresh baseline. Report Mount Bachelor, median change among the 20 ESE and 52 NNE plain interior sites, maximum absolute change and the counts moving at least 10% among both directly changed and untouched positions. Also inspect the unchanged positions apart from the 106 directly retained Appendix sections. Ten percent is a descriptive screen for effects beyond the input, unrelated to observational precision. If even the extensive change stays below it on all untouched sites, preserve that negative result. No held-out data, new contour, volume, likelihood ranking or claim of field validation.

Use one thread per fit and at most three concurrent fits. Keep intermediate files separate and record per-case fingerprints. Stop a case if it takes over 20 minutes, the edition fails or resource limits intervene. Preserve completed diagnostics separately from any later release work.
